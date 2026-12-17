"""Exploratory OCR comparison on unused training pictures, separate from the video path."""

import argparse
import base64
import hashlib
import json
import platform
import re
import subprocess
import time
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .recognition import (
    CLASSES,
    DATASET,
    HASHES,
    REVISION,
    ROOT,
    Encoder,
    _crops,
    decide,
    fit_gate,
    similarities,
)
from .run import SEED, digest, peak_mib, save_json


def _grams(lines):
    text = unicodedata.normalize("NFKD", " ".join(lines).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    words = ["^" + w + "$" for w in re.findall(r"[a-z0-9]{3,}", text)]
    return {w[i : i + 3] for w in words for i in range(len(w) - 2)}


def text_scores(references, labels, queries, classes):
    ref = [_grams(lines) for lines in references]
    vocabulary = sorted(set().union(*ref))
    if not vocabulary:
        return np.zeros((len(queries), len(classes)))
    vectors = np.array(
        [[g in entry for g in vocabulary] for entry in ref + [_grams(q) for q in queries]],
        dtype=float,
    )
    n = len(ref)
    vectors *= np.log((1 + n) / (1 + vectors[:n].sum(axis=0))) + 1
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10)
    similarity = vectors[n:] @ vectors[:n].T
    return np.stack([similarity[:, np.asarray(labels) == c].max(axis=1) for c in classes], axis=1)


def blend(visual, text):
    return np.where(text.max(axis=1, keepdims=True) > 0, 0.75 * visual + 0.25 * text, visual)


def partition(archive):
    by_class = defaultdict(list)
    for row in archive.read(ROOT + "train.txt").decode().splitlines():
        if "/Packages/" in row:
            path, category, _ = row.strip().rsplit(",", 2)
            by_class[int(category)].append(path)
    gallery, calibration, comparison = [], [], []
    for category, paths in sorted(by_class.items()):
        paths.sort()
        if category in CLASSES:
            refs = [paths[0], paths[len(paths) // 2], paths[-1]]
            gallery.extend((path, category) for path in refs)
            paths = [path for path in paths if path not in refs]
        paths.sort(key=lambda p: hashlib.sha256(f"{SEED}/{p}".encode()).digest())
        for i, path in enumerate(paths):
            (comparison if i % 3 else calibration).append((path, category))
    all_items = gallery + calibration + comparison
    hashes = {hashlib.sha256(archive.read(ROOT + p)).digest() for p, _ in all_items}
    if len(hashes) != len(all_items):
        raise ValueError("duplicate image in training pool")
    return gallery, calibration, comparison


def _read(archive, samples, reader, encoder, out, name):
    texts = []
    start = time.perf_counter()
    with (out / f"{name}-text.jsonl").open("x") as trace:
        for i, (path, _) in enumerate(samples):
            reader.stdin.write(base64.b64encode(archive.read(ROOT + path)) + b"\n")
            reader.stdin.flush()
            line = reader.stdout.readline()
            if not line:
                raise RuntimeError("Apple Vision terminated before finishing")
            record = json.loads(line)
            texts.append(record["text"])
            trace.write(json.dumps({**record, "path": path}) + "\n")
            if (i + 1) % 100 == 0:
                print(name, "OCR", i + 1, flush=True)
    ocr = time.perf_counter() - start
    start = time.perf_counter()
    features = np.concatenate(
        [encoder(list(_crops(archive, samples[i : i + 16]))) for i in range(0, len(samples), 16)]
    )
    np.save(out / f"{name}-features.npy", features, allow_pickle=False)
    timings = {"image_seconds": round(time.perf_counter() - start, 4), "ocr_seconds": round(ocr, 4)}
    return features, texts, np.array([c for _, c in samples]), timings


def evaluate(root, out, executable):
    import torch
    import transformers

    for path, sha in HASHES.items():
        if digest(root / path) != sha:
            raise ValueError(f"file checksum mismatch: {path}")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (
        zipfile.ZipFile(root / "grocery.zip") as archive,
        subprocess.Popen(
            [str(executable.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as reader,
    ):
        gallery, calibration, comparison = partition(archive)
        config = {
            "dataset": DATASET,
            "model_revision": REVISION,
            "device": "mps",
            "precision": "FP32",
            "batch": 16,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "reader_sha256": digest(executable),
            "script_sha256": digest(Path(__file__)),
            "reference_script": digest(Path(__file__).with_name("recognition.py")),
            "classes": CLASSES,
            "seed": SEED,
            "references": gallery,
            "calibration": calibration,
            "comparison": comparison,
        }
        save_json(out / "protocol.json", config)
        encoder = Encoder(root / "dinov2-small", "mps")
        vectors, text, labels, _ = _read(archive, gallery, reader, encoder, out, "gallery")
        gates = {}
        for split, samples in (("calibration", calibration), ("comparison", comparison)):
            features, lines, actual, timings = _read(archive, samples, reader, encoder, out, split)
            visual = similarities(vectors, labels, features, CLASSES)
            printed = text_scores(text, labels, lines, CLASSES)
            results = {
                **timings,
                "with_shared_text": int((printed.max(axis=1) > 0).sum()),
                "peak_parent_process_mib": peak_mib(),
            }
            predictions = {}
            for method, scores in (("image", visual), ("image_and_text", blend(visual, printed))):
                if split == "calibration":
                    gates[method] = fit_gate(scores, actual, CLASSES)
                counts, rows = decide(scores, actual, CLASSES, gates[method])
                predictions[method] = rows
                results[method] = counts
                for row, (path, _) in zip(rows, samples, strict=True):
                    row["path"] = path
                save_json(out / f"{split}-{method}.json", rows)
            if split == "calibration":
                save_json(out / "frozen-gates.json", gates)
                gates = json.loads((out / "frozen-gates.json").read_text())
            image = predictions["image"]
            both = predictions["image_and_text"]
            for decision in ("nearest", "accepted"):
                pairs = [
                    (a[decision] == a["actual"], b[decision] == b["actual"])
                    for a, b in zip(image, both, strict=True)
                    if a["actual"] in CLASSES
                ]
                results[f"known_{decision}_gains"] = pairs.count((False, True))
                results[f"known_{decision}_losses"] = pairs.count((True, False))
            save_json(out / f"{split}.json", results)
            print(split, json.dumps(results), flush=True)
        reader.stdin.close()
        if reader.wait(timeout=15):
            raise RuntimeError("Apple Vision reader did not shut down cleanly")


def main():
    parser = argparse.ArgumentParser(description="Run the local OCR development comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(Path("private/research"), args.out, Path("private/read-print"))


if __name__ == "__main__":
    main()
