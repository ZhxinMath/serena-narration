"""Run the installed skill over SSH using a private local machine profile."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--audit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--socket", help="Existing OpenSSH ControlPath")
    parser.add_argument("--attempts", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((Path.home()/".config/serena-narration/remote.json").read_text())
    host = config["host"]
    root = PurePosixPath(config["root"])
    job = root / ("serena-job-" + uuid.uuid4().hex)
    opts = ["-o", "ControlPath="+args.socket] if args.socket else []
    ssh = ["ssh", *opts, host]
    scp = ["scp", *opts, "-r"]
    if args.out.exists():
        parser.error("Use a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(ssh + [shlex.join(["mkdir", "-m", "700", str(job)])], check=True)
    print("Remote job", job, flush=True)
    target = job / "input"
    if args.audit:
        files = [p for p in args.audit.glob("*.wav") if p.stem.isdecimal()]
        if not files:
            parser.error("No numbered WAV files")
        subprocess.run(ssh + [shlex.join(["mkdir", str(target)])], check=True)
        subprocess.run(scp + [str(p.resolve()) for p in files] + [f"{host}:{target}/"], check=True)
    else:
        subprocess.run(scp + [str(args.input.resolve()), f"{host}:{target}"], check=True)
    cmd = [config["runner"], str(root/config["skill"]/"scripts/narrate.py"),
           "--model", str(root/config["model"]), "--out", str(job/"result"),
           "--audit" if args.audit else "--input", str(target),
           "--attempts", str(args.attempts), "--seed-offset", str(args.seed_offset)]
    status = subprocess.run(ssh + ["cd " + shlex.quote(str(root)) + " && " + shlex.join(cmd)])
    if status.returncode not in (0, 2):
        return status.returncode
    subprocess.run(scp + [f"{host}:{job}/result", str(args.out)], check=True)
    report = json.loads((args.out/"report.json").read_text())
    return 0 if status.returncode == 0 and report["acoustic_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
