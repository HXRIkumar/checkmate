"""Ingest phone recordings into labelled-clip folders that `checkmate evaluate` reads.

    .venv/bin/python tools/ingest_footage.py SRC_DIR --split dev --session s1 --rotate 180 \
        --out private/dev

For every video in SRC_DIR: re-encode it with a fixed orientation (an iPhone pointing straight
down writes an unreliable rotation tag, so the tag is ignored and `--rotate` is applied
explicitly), run `checkmate prepare` on the result, and keep it as `<out>/<clip>/clip.mp4`.
`<out>/manifest.json` records the original file, both hashes and the transform, so every
normalized clip traces back to the untouched recording.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.prepare import prepare
from checkmate.run import digest

FILTERS = {0: None, 90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}


def encode(source, target, rotate):
    command = ["ffmpeg", "-v", "error", "-y", "-noautorotate", "-i", str(source)]
    if FILTERS[rotate]:
        command += ["-vf", FILTERS[rotate]]
    command += ["-c:v", "libx264", "-preset", "faster", "-crf", "16", "-pix_fmt", "yuv420p"]
    command += ["-an", "-map_metadata", "-1", "-movflags", "+faststart", str(target)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--rotate", type=int, choices=sorted(FILTERS), default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"clips": []}
    known = {c["clip"] for c in manifest["clips"]}
    videos = sorted(p for p in args.src.iterdir() if p.suffix.lower() in (".mov", ".mp4", ".m4v"))
    for video in videos:
        clip = video.stem.lower()
        if clip in known:
            print(f"skip {clip} (already ingested)")
            continue
        temp = args.out / f".{clip}.mp4"
        encode(video, temp, args.rotate)
        frames = prepare(temp, args.out / clip, args.session, clip, args.split)
        final = args.out / clip / "clip.mp4"
        temp.rename(final)
        manifest["clips"].append(
            {
                "clip": clip,
                "split": args.split,
                "session": args.session,
                "original": video.name,
                "original_sha256": digest(video),
                "sha256": digest(final),
                "transform": f"rotate {args.rotate} (rotation tag ignored), x264 crf 16, no audio",
                "frames": frames,
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{clip}: {frames} frames")


if __name__ == "__main__":
    main()
