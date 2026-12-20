"""Model-assisted labelling of real footage: a zero-shot teacher proposes, the student checks.

    python training/autolabel.py private/inbox/s1-*.mov --out private/labels/s1 \
        --teacher gdino --student models/checkmate-yolo11n-v6.onnx --device cuda

1. Frames are sampled every `--every-ms` and near-duplicates are skipped (the hand-free table
   between actions repeats), so labelling effort goes to varied frames.
2. A zero-shot teacher (training/teachers.py) labels packages and hands from text prompts.
3. Our trained student labels the same frames. Where they disagree (a box one has and the other
   lacks at IoU 0.5) the frame goes to the front of the review queue: that is where a teacher
   error or a student blind spot is most likely. Agreeing frames need only a glance.

Output (YOLO format, ready for colab_train.py --extra-train):
    images/<clip>_<ms>.jpg   labels/<clip>_<ms>.txt   (teacher boxes, PROVISIONAL until reviewed)
    review/NNN_<clip>_<ms>.jpg  (teacher boxes solid, student-only boxes dashed; worst first)
    autolabel.json             (per frame: source, time, disagreements; thresholds and models)
Labels are machine-made: keep them out of any test set until a person has reviewed them.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from teachers import TEACHERS, Student

from checkmate.evaluate import _iou
from checkmate.media import decode

COLORS = {0: (0, 200, 0), 1: (0, 0, 255)}


def sample(video, every_ms, max_width, min_change):
    """(ms, frame) every `every_ms`, skipping frames nearly identical to the last kept one."""
    last, next_ms = None, 0
    for ms, frame in decode(video, max_width):
        if ms < next_ms:
            continue
        next_ms = ms + every_ms
        thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        if last is not None and np.abs(thumb - last).mean() < min_change:
            continue
        last = thumb
        yield ms, frame


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def disagreements(a, b, iou=0.5):
    """Boxes in `a` with no same-class box in `b` at IoU >= iou."""
    out = []
    for cls, score, box in a:
        same = [d[2] for d in b if d[0] == cls]
        if not same or _iou([box], same).max() < iou:
            out.append((cls, score, box))
    return out


def draw(frame, teacher, student_only):
    img = frame.copy()
    h, w = img.shape[:2]
    for cls, score, (x, y, r, b) in teacher:
        p0, p1 = (int(x * w), int(y * h)), (int(r * w), int(b * h))
        cv2.rectangle(img, p0, p1, COLORS[cls], 2)
        cv2.putText(img, f"{score:.2f}", (p0[0] + 3, p0[1] + 16), 0, 0.5, COLORS[cls], 2)
    for cls, _, (x, y, r, b) in student_only:  # dashed: only the student saw it
        for t in np.linspace(0, 1, 24)[::2]:
            for (ax, ay), (bx, by) in (
                ((x, y), (r, y)),
                ((r, y), (r, b)),
                ((r, b), (x, b)),
                ((x, b), (x, y)),
            ):
                p = (int((ax + (bx - ax) * t) * w), int((ay + (by - ay) * t) * h))
                q = (
                    int((ax + (bx - ax) * (t + 1 / 24)) * w),
                    int((ay + (by - ay) * (t + 1 / 24)) * h),
                )
                cv2.line(img, p, q, COLORS[cls], 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", choices=list(TEACHERS), default="gdino")
    ap.add_argument("--student", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--every-ms", type=int, default=400)
    ap.add_argument(
        "--min-change", type=float, default=2.0, help="mean grey change to keep a frame"
    )
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--conf", type=float, nargs=2, default=(0.3, 0.3), help="package, hand")
    ap.add_argument(
        "--max-area",
        type=float,
        default=0.25,
        help="drop teacher boxes covering more of the frame: the open containers also read as 'box'",
    )
    args = ap.parse_args()
    for sub in ("images", "labels", "review"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    teacher = TEACHERS[args.teacher](args.device)
    student = Student(args.student) if args.student else None
    frames = []
    for video in args.videos:
        for ms, frame in sample(video, args.every_ms, args.max_width, args.min_change):
            name = f"{video.stem}_{ms:07d}"
            t = [
                d
                for d in teacher([frame])[0]
                if d[1] >= args.conf[d[0]] and area(d[2]) <= args.max_area
            ]
            s = [d for d in student([frame])[0] if d[1] >= args.conf[d[0]]] if student else []
            teacher_only = disagreements(t, s) if student else []
            student_only = disagreements(s, t) if student else []
            cv2.imwrite(str(args.out / "images" / f"{name}.jpg"), frame)
            (args.out / "labels" / f"{name}.txt").write_text(
                "".join(
                    f"{c} {(x + r) / 2:.6f} {(y + b) / 2:.6f} {r - x:.6f} {b - y:.6f}\n"
                    for c, _, (x, y, r, b) in t
                )
            )
            frames.append(
                {
                    "name": name,
                    "video": video.name,
                    "ms": ms,
                    "teacher_boxes": len(t),
                    "teacher_only": len(teacher_only),
                    "student_only": len(student_only),
                    # [class, score, x0, y0, x1, y1]: scores for the review page, and the
                    # student's extra boxes as one-click suggestions there.
                    "teacher": [[c, round(s, 3), *map(float, b)] for c, s, b in t],
                    "suggestions": [[c, round(s, 3), *map(float, b)] for c, s, b in student_only],
                    "_draw": (frame, t, student_only),
                }
            )
        print(video.name, "frames kept", sum(f["video"] == video.name for f in frames), flush=True)
    frames.sort(key=lambda f: -(f["teacher_only"] + f["student_only"]))
    for rank, f in enumerate(frames):
        frame, t, student_only = f.pop("_draw")
        review = draw(frame, t, student_only)
        cv2.imwrite(str(args.out / "review" / f"{rank:03d}_{f['name']}.jpg"), review)
    meta = {
        "teacher": teacher.name,
        "student": str(args.student) if args.student else None,
        "conf": {"package": args.conf[0], "hand": args.conf[1]},
        "every_ms": args.every_ms,
        "status": "PROVISIONAL machine labels: review before training, never use as test truth",
        "frames": frames,
    }
    (args.out / "autolabel.json").write_text(json.dumps(meta, indent=2))
    flagged = sum(1 for f in frames if f["teacher_only"] + f["student_only"])
    print(
        f"{len(frames)} frames labelled, {flagged} with teacher/student disagreement (review first)"
    )


if __name__ == "__main__":
    main()
