"""Independent product-photo experiment. Does not provide ground truth to the tracker."""

import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np

from .run import SEED, digest, peak_mib, save_json

CLASSES = (28, 29, 40, 41, 57, 58)
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DATASET = "fc80ba90f803d79d0383df52c5a4ac5de99ff6fc"
ROOT = f"GroceryStoreDataset-{DATASET}/dataset/"
HASHES = {
    "grocery.zip": "f2434611ed5dd472dae830d6c7fbdf4b75dfd1697ba25f1280f0a1d0ce9170b0",
    "dinov2-small/model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    "dinov2-small/config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "dinov2-small/preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
}


def _rank(scores, classes):
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    first, second = np.take_along_axis(scores, indices, axis=1).T
    return np.asarray(classes)[indices[:, 0]], first, first - second


def fit_gate(scores, labels, classes):
    predicted, confidence, gap = _rank(scores, classes)
    known = np.isin(labels, classes)
    if not known.any() or known.all():
        raise ValueError("validation requires known and unknown products")
    best = None
    for margin in (0, 0.02, 0.05, 0.10, 0.15):
        for threshold in sorted({-1.0, *confidence, 1.00001}):
            accepted = (confidence >= threshold) & (gap >= margin)
            hits = int(np.sum(accepted & (labels == predicted)))
            rejects = int(np.sum(~known & ~accepted))
            # Integer objective equivalent to balanced accuracy for constant denominators.
            key = (
                hits * int((~known).sum()) + rejects * int(known.sum()),
                rejects,
                -margin,
                -threshold,
            )
            if best is None or key > best:
                best = key
                gate = {"cosine": float(threshold), "margin": margin}
    return gate


def decide(scores, labels, classes, gate):
    predicted, confidence, gap = _rank(scores, classes)
    known = np.isin(labels, classes)
    accepted = (confidence >= gate["cosine"]) & (gap >= gate["margin"])
    rows = [
        {
            "actual": int(y),
            "nearest": int(n),
            "cosine": float(c),
            "gap": float(g),
            "accepted": int(n) if ok else None,
        }
        for y, n, c, g, ok in zip(labels, predicted, confidence, gap, accepted, strict=True)
    ]
    counts = {
        "known": int(known.sum()),
        "unknown": int((~known).sum()),
        "forced_correct": int((predicted == labels).sum()),
        "correct_accepts": int(((predicted == labels) & accepted).sum()),
        "wrong_accepts": int(((predicted != labels) & known & accepted).sum()),
        "known_rejected": int((known & ~accepted).sum()),
        "unknown_accepted": int((~known & accepted).sum()),
        "unknown_rejected": int((~known & ~accepted).sum()),
    }
    return counts, rows


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("invalid reference or query embedding")
    return x / norms


def similarities(train, labels, queries, classes):
    labels = np.asarray(labels)
    if set(labels) != set(classes):
        raise ValueError("gallery does not cover catalogue")
    train = normalize(train)
    centers = normalize(np.stack([train[labels == key].mean(axis=0) for key in classes]))
    return normalize(queries) @ centers.T


def _splits(archive):
    seen = set()
    result = {}
    for name in ("train", "val", "test"):
        entries = []
        for line in archive.read(ROOT + name + ".txt").decode().splitlines():
            if "/Packages/" not in line:
                continue
            path, code, _ = line.strip().rsplit(",", 2)
            fingerprint = hashlib.sha256(archive.read(ROOT + path)).digest()
            if fingerprint in seen:
                raise ValueError("duplicate image across gallery or query pools")
            seen.add(fingerprint)
            entries.append((path, int(code)))
        result[name] = sorted(entries)
    gallery = []
    for code in CLASSES:
        paths = [e for e in result["train"] if e[1] == code]
        gallery.extend([paths[0], paths[len(paths) // 2], paths[-1]])
    return gallery, result["val"], result["test"]


def _crops(archive, samples):
    from PIL import Image

    for path, _ in samples:
        with Image.open(io.BytesIO(archive.read(ROOT + path))) as raw:
            w, h = raw.size
            scale = 256 / min(w, h)
            resized = raw.convert("RGB").resize(
                (int(w * scale), int(h * scale)), Image.Resampling.BICUBIC
            )
            x, y = (resized.width - 224) // 2, (resized.height - 224) // 2
            yield resized.crop((x, y, x + 224, y + 224))


def histogram(image):
    hsv = np.asarray(image.convert("HSV"), dtype=np.int32)
    bins = (hsv[:, :, 0] * 12 // 256) * 16 + (hsv[:, :, 1] // 64) * 4 + hsv[:, :, 2] // 64
    counts = [
        np.bincount(bins[y : y + 112, x : x + 112].ravel(), minlength=192)
        for y in (0, 112)
        for x in (0, 112)
    ]
    return np.sqrt(np.concatenate(counts).astype(np.float32))


class Encoder:
    def __init__(self, path, device):
        import torch
        from transformers import AutoModel

        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        self.device = device
        self.model = (
            AutoModel.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, use_safetensors=True
            )
            .eval()
            .to(device)
        )
        config = json.loads((path / "preprocessor_config.json").read_text())
        self.mean = np.array(config["image_mean"], dtype=np.float32)
        self.std = np.array(config["image_std"], dtype=np.float32)

    def __call__(self, crops):
        import torch

        pixels = np.stack([np.asarray(img, dtype=np.float32) for img in crops])
        pixels = ((pixels / 255.0 - self.mean) / self.std).transpose(0, 3, 1, 2).copy()
        with torch.inference_mode():
            batch = torch.from_numpy(pixels).to(self.device)
            return self.model(pixel_values=batch).last_hidden_state[:, 0, :].cpu().numpy()


def _features(archive, samples, encoder, batch_size):
    collected = {"hsv": [], "dinov2": []}
    for start in range(0, len(samples), batch_size):
        crops = list(_crops(archive, samples[start : start + batch_size]))
        collected["hsv"].extend(histogram(c) for c in crops)
        collected["dinov2"].extend(encoder(crops))
    return {k: np.stack(v) for k, v in collected.items()}


def evaluate(root, out, device):
    import PIL
    import torch
    import transformers

    for path, sha in HASHES.items():
        if digest(root / path) != sha:
            raise ValueError(f"file checksum mismatch for {path}")
    with zipfile.ZipFile(root / "grocery.zip") as archive:
        gallery, val, test = _splits(archive)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        metadata = {
            "task": "product photos only",
            "dataset_commit": DATASET,
            "model_revision": REVISION,
            "sha256": HASHES,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "transformers": transformers.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "seed": SEED,
            "device": device,
            "precision": "FP32",
            "batch": 16,
            "classes": CLASSES,
            "references": gallery,
            "code_sha256": digest(Path(__file__)),
        }
        save_json(out / "protocol.json", metadata)
        encoder = Encoder(root / "dinov2-small", device)
        gallery_features = _features(archive, gallery, encoder, metadata["batch"])
        catalog = [c for _, c in gallery]
        gates = {}
        for split, samples in (("validation", val), ("test", test)):
            start = time.perf_counter()
            labels = np.array([c for _, c in samples])
            vectors = _features(archive, samples, encoder, metadata["batch"])
            results = {}
            for method, queries in vectors.items():
                scores = similarities(gallery_features[method], catalog, queries, CLASSES)
                if split == "validation":
                    gates[method] = fit_gate(scores, labels, CLASSES)
                counts, rows = decide(scores, labels, CLASSES, gates[method])
                for row, (path, _) in zip(rows, samples, strict=True):
                    row["path"] = path
                save_json(out / f"{split}-{method}.json", rows)
                results[method] = counts
            if split == "validation":
                save_json(out / "frozen-gates.json", gates)
                gates = json.loads((out / "frozen-gates.json").read_text())
            results["elapsed_both_methods_seconds"] = round(time.perf_counter() - start, 3)
            results["peak_process_mib"] = peak_mib()
            save_json(out / f"{split}.json", results)
            print(split, json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Offline packaged-product photo pilot")
    parser.add_argument("--data", type=Path, default=Path("private/research"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    evaluate(args.data, args.out, args.device)


if __name__ == "__main__":
    main()
