"""One-command demonstration on a SIMULATED clip: render -> analyse -> audit -> evidence video.

    python -m checkmate demo --out private/demo-run
Uses the trained ONNX detector when models/ has it; otherwise falls back to the oracle (ground-truth
boxes) and says so on screen and in the report. Nothing here is real footage.
"""

from pathlib import Path

from .config import load


def demo(out, scenario="swap_fix", seed=7, config=None, gif=None):
    from .pipeline import analyse
    from .render import render
    from .run import audit
    from .synth import make_clip

    out = Path(out)
    cfg = load(config)
    if cfg.detector.kind == "onnx" and not cfg.model_path().is_file():
        print(f"No detector at {cfg.model_path()}; using the ORACLE (ground-truth boxes).")
        cfg = cfg.replace(detector={"kind": "oracle"})
    clip = out / "clip"
    info = make_clip(clip, scenario, seed)
    print(f"Rendered SIMULATED clip {info['clip']}: {info['frames']} frames, {info['scans']} scans")
    report, decided = analyse(
        clip / "plan.json", clip / "clip.mp4", out / "run", cfg, clip / "boxes.jsonl.gz"
    )
    audit(out / "run", clip / "clip.mp4")
    print("Audit: decisions replayed from stored evidence and matched.")
    video = out / "evidence.mp4"
    render(out / "run", clip / "clip.mp4", video)
    for d in decided["decisions"]:
        print(f"  {d['state']:<26} {d['sku']:<4} expected {d['expected']:<6} {d['reason']}")
    print(
        f"Final status: {report['final']['status'].upper()}   ({report['tracker']}, "
        f"{report['processing_fps']} FPS offline)"
    )
    print(f"Evidence video: {video}")
    if gif:
        make_gif(video, gif)
        print(f"GIF: {gif}")
    return report, decided


def make_gif(video, path, width=800, fps=8, start_ms=0, end_ms=None):
    """Small looping preview for the README (keeps every n-th frame)."""
    import av
    from PIL import Image

    frames, last = [], -1e9
    with av.open(str(video)) as movie:
        stream = movie.streams.video[0]
        for frame in movie.decode(stream):
            ms = float(frame.pts * frame.time_base * 1000)
            if ms < start_ms or (end_ms and ms > end_ms) or ms - last < 1000 / fps:
                continue
            last = ms
            image = frame.to_image()
            image = image.resize((width, round(image.height * width / image.width)))
            frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
