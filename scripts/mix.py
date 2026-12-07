"""Match loudness and optionally fit numbered clips to an existing storyboard."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import wave

RATE = 24000


def pcm(ffmpeg, path, filters):
    return subprocess.check_output([ffmpeg, "-v", "error", "-i", path, "-af", filters,
                                    "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"])


def render(ffmpeg, path, limit):
    result = subprocess.run([ffmpeg, "-hide_banner", "-i", path, "-af",
                             "loudnorm=print_format=json", "-f", "null", "-"],
                            check=True, capture_output=True, text=True)
    stats, _ = json.JSONDecoder().raw_decode(result.stderr[result.stderr.rindex("{"):])
    gain = -19 - float(stats["input_i"])
    if not math.isfinite(gain):
        raise ValueError(f"Unmeasurable loudness: {path}")
    speed = 1.0
    for _ in range(5):
        filters = [f"volume={gain}dB"]
        if speed > 1:
            filters.append(f"atempo={speed}")
        filters.append("alimiter=limit=0.86:level=false:latency=true")
        data = pcm(ffmpeg, path, ",".join(filters))
        if not data:
            raise ValueError(f"Empty audio: {path}")
        if limit is None or len(data) <= limit * 2:
            return data, speed
        speed *= len(data) / (limit * 2) * 1.01
        if speed > 1.20:
            raise ValueError(f"{path.name} needs over 1.20x. Extend the shot or regenerate.")
    raise ValueError(f"Clip exceeds its slot: {path}")


def sample_at(code, fps):
    minute, second, frame = map(int, code.split(":"))
    if minute < 0 or not 0 <= second < 60 or not 0 <= frame < fps:
        raise ValueError(code)
    return round(((minute * 60 + second) * fps + frame) * RATE / fps)


def write_wav(path, data):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shots", type=Path, help="JSON rows [in, out, ...], MM:SS:FF")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    clips = sorted((p for p in args.clips.glob("*.wav") if p.stem.isdecimal()),
                   key=lambda p: int(p.stem))
    if not clips or [int(p.stem) for p in clips] != list(range(1, len(clips)+1)):
        parser.error("Expected consecutive clips numbered from 1")
    shots = json.loads(args.shots.read_text()) if args.shots else None
    if shots is not None and (len(shots) != len(clips) or args.fps <= 0):
        parser.error("Check shot count and frame rate")
    args.out.mkdir(parents=True, exist_ok=False)
    timeline = bytearray()
    log = []
    for index, path in enumerate(clips):
        limit = None
        start = len(timeline)//2
        if shots is not None:
            a, b = shots[index][:2]
            start = sample_at(a, args.fps)
            end = sample_at(b, args.fps)
            if start < len(timeline)//2 or end <= start:
                raise ValueError(f"Invalid or overlapping shot {index+1}")
            limit = end - start
        elif index:
            start += round(RATE * 0.17)
        data, speed = render(args.ffmpeg, path, limit)
        write_wav(args.out / path.name, data)
        timeline.extend(bytes(2*start - len(timeline)))
        timeline.extend(data)
        if limit is not None:
            timeline.extend(bytes(2*limit - len(data)))
        log.append(dict(clip=path.name, start=start/RATE, seconds=len(data)/(2*RATE), speed=speed))
    write_wav(args.out / "mix.wav", timeline)
    (args.out / "timing.json").write_text(json.dumps(log, indent=2)+"\n")


if __name__ == "__main__":
    main()
