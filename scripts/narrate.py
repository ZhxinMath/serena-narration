"""Generate or audit a sequence of Mandarin narration clips."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

REFERENCE = Path(__file__).resolve().parents[1] / "assets/serena.wav"
TRANSCRIPT = "沿着一条 DNA 往前走，亮起来的这一段就是一个基因。细胞可以把这个基因的信息抄成 RNA。"
TARGET = 217.4323351851839
SEEDS = (42, 187, 137, 71, 311, 503)
RATE = 24000


def verify(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")


def unit(vector):
    vector = vector.float().flatten()
    if not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError("Invalid speaker vector")
    return vector / vector.norm()


def measure(model, reference, path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != RATE or audio.ndim != 1 or len(audio) < RATE // 3:
        raise ValueError(f"Expected mono 24 kHz speech: {path}")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.005:
        raise ValueError(f"Silent or invalid clip: {path}")
    pitch = librosa.yin(audio, fmin=90, fmax=400, sr=rate)
    rms = librosa.feature.rms(y=audio)[0]
    active = pitch[rms > np.median(rms)]
    if len(active) < 5 or not np.isfinite(active).all():
        raise ValueError(f"Too few measurable frames: {path}")
    with torch.inference_mode():
        voice = unit(model.model.extract_speaker_embedding(audio=audio, sr=rate))
    return dict(file=path.name, seconds=len(audio)/rate, hz=float(np.median(active)),
                reference=float(voice @ reference)), voice


def evaluate(item, voice, previous):
    errors = []
    if abs(item["hz"] - TARGET) > 10:
        errors.append("pitch")
    if item["reference"] < 0.985:
        errors.append("speaker")
    if previous:
        last, last_voice = previous
        item["adjacent"] = float(voice @ last_voice)
        item["jump_hz"] = abs(item["hz"] - last["hz"])
        if item["adjacent"] < 0.985 or item["jump_hz"] > 18:
            errors.append("transition")
    item["errors"] = errors


def generate(model, prompt, reference, text, index, folder, previous, seeds):
    candidates = []
    for seed in seeds:
        torch.manual_seed(seed)
        waves, rate = model.generate_voice_clone(
            text=text, language="Chinese", voice_clone_prompt=prompt,
            non_streaming_mode=True, temperature=0.55, subtalker_temperature=0.65,
            top_k=30, max_new_tokens=550)
        path = folder / f"{index:03}-{seed}.wav"
        sf.write(path, waves[0], rate, subtype="PCM_16")
        item, voice = measure(model, reference, path)
        evaluate(item, voice, previous)
        if item["seconds"] >= 43:
            item["errors"].append("possible_truncation")
        item.update(seed=seed, text=text)
        candidates.append((item, voice))
        if not item["errors"] and abs(item["hz"] - TARGET) <= 4:
            break
    def rank(pair):
        item = pair[0]
        return (bool(item["errors"]), abs(item["hz"] - TARGET))
    best, voice = min(candidates, key=rank)
    return dict(best, attempts=[item for item, _ in candidates]), voice


def publish(out, items):
    staging = out / "selected.tmp"
    staging.mkdir()
    with sf.SoundFile(staging / "narration.wav", "w", RATE, 1, subtype="PCM_16") as track:
        for index, item in enumerate(items, 1):
            path = out / "takes" / item["file"]
            shutil.copyfile(path, staging / f"{index:03}.wav")
            if index > 1:
                track.write(np.zeros(round(RATE * 0.17)))
            track.write(sf.read(path)[0])
    staging.rename(out / "selected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="UTF-8, one narration segment per line")
    source.add_argument("--audit", type=Path, help="Directory of numbered mono 24 kHz WAVs")
    parser.add_argument("--attempts", type=int, choices=range(1, len(SEEDS)+1), default=4)
    parser.add_argument("--seed-offset", type=int, default=0, help="Shift the retry sequence for a retake")
    args = parser.parse_args()
    if args.audit:
        entries = sorted((p for p in args.audit.glob("*.wav") if p.stem.isdecimal()),
                         key=lambda p: int(p.stem))
        if [int(p.stem) for p in entries] != list(range(1, len(entries)+1)):
            parser.error("Expected consecutive clips numbered from 1")
    else:
        entries = [line.strip() for line in args.input.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()]
        if any(len(line) > 110 for line in entries):
            parser.error("Split segments longer than 110 characters at natural pauses")
    if not entries:
        parser.error("No input segments")
    model_dir = args.model.resolve()
    verify(REFERENCE, "9c45e0689d2f6a82c842c2c7c4a5efdd5cefe530c5077af981cb037f014c925e")
    manifest = REFERENCE.with_name("model.sha256")
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        verify(model_dir / name, expected)
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.audit:
        (args.out / "takes").mkdir()
    torch.set_num_threads(4)
    model = Qwen3TTSModel.from_pretrained(str(model_dir), device_map="cuda:0",
                                          dtype=torch.bfloat16, attn_implementation="sdpa")
    prompt = model.create_voice_clone_prompt(ref_audio=str(REFERENCE), ref_text=TRANSCRIPT,
                                             x_vector_only_mode=False)
    reference = unit(prompt[0].ref_spk_embedding)
    items = []
    seeds = [seed + args.seed_offset for seed in SEEDS[:args.attempts]]
    previous = None
    for index, entry in enumerate(entries, 1):
        if args.audit:
            item, voice = measure(model, reference, entry)
            evaluate(item, voice, previous)
        else:
            item, voice = generate(model, prompt, reference, entry, index, args.out / "takes",
                                   previous, seeds)
        items.append(item)
        previous = item, voice
        print(index, item["file"], round(item["hz"], 2), item["errors"], flush=True)
    pitches = [item["hz"] for item in items]
    median = float(np.median(pitches))
    spread = float(np.std(pitches))
    passed = (all(not item["errors"] for item in items)
              and abs(median - TARGET) <= 4 and spread <= 8.4)
    report = dict(acoustic_pass=passed, target_hz=TARGET, median_hz=median, std_hz=spread,
                  clips=items)
    if passed and not args.audit:
        publish(args.out, items)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print("PASS" if passed else "REVIEW", median, spread)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
