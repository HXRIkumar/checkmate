# Architecture

CHECKMATE answers one question per scanned unit: **did the packet that was scanned visibly end up
in the bag its order expects — and if not, was the mistake visibly corrected?**

```mermaid
flowchart LR
    subgraph Inputs
        V[Video file / camera<br/>presentation timestamps]
        S[Scan feed<br/>unit · SKU · order · ms]
        P[Plan<br/>orders · bag interiors · scan pad]
    end
    subgraph Perception["Perception (replaceable)"]
        D[Detector<br/>YOLO11n → ONNX Runtime<br/>package + hand]
        T[ByteTrack<br/>Kalman on ms clock<br/>two-stage association]
    end
    subgraph Identity["Identity association"]
        B[Binder<br/>scan → one isolated packet<br/>hand clearance · occlusion<br/>appearance verify + swap repair]
    end
    subgraph Decision["Decision (audited, unchanged core)"]
        L[Ledger<br/>causal state machine<br/>place · remove · wrong bag · fix]
        R[Verdicts<br/>6 decision states + evidence]
        A[Alerts<br/>RAISED → CLEARED]
    end
    V --> D --> T --> B --> L --> R --> A
    S --> B
    S --> L
    P --> B
    P --> L
    L -.-> X[(Run folder<br/>trace · report · checksums<br/>code snapshot)]
    X -.-> AU[audit: replay decisions<br/>from stored evidence]
    X -.-> SC[score / evaluate]
    X -.-> RE[render evidence video]
```

The classical tracker (`camera.py`: background subtraction + SIFT) produces the **same**
`Observation` stream, so both perception paths share one decision core, one run format and one
scorer. Comparisons between them are therefore like for like.

## Modules

| Module | Role |
| --- | --- |
| `media.py` | Decode with PyAV on the presentation clock; integer ms; rejects non-increasing times |
| `detectors.py` | `OnnxDetector` (letterbox, batch, per-class NMS) · `OracleDetector` (simulated ground truth, ablation only) |
| `tracking.py` | ByteTrack from scratch, time-aware Kalman filter, class-separated association |
| `binding.py` | Scan-to-packet binding, hand clearance, crossing/occlusion handling, appearance verification and repair, unscanned-item checks |
| `ledger.py` | Original causal ledger (decision authority). One opt-in addition: `bridge_ms` |
| `verdict.py` | Per-unit states: VERIFIED_CORRECT · CONFIRMED_WRONG_PLACEMENT · WRONG_THEN_CORRECTED · UNSCANNED_ITEM · SCAN_NOT_ASSOCIATED · UNCERTAIN |
| `alerts.py` | Alert lifecycle and seal check |
| `pipeline.py` | Orchestration, batching, per-stage timing, writes the audited run folder via `run.py` |
| `evaluate.py` | All methods × all clips, five metric levels, Wilson intervals, report |
| `synth.py` | SIMULATED scenes: training stills and scripted clips with exact truth |
| `bench.py` | Backend benchmarks and INT8 quantization |
| `config.py` | Typed TOML settings, digest stored in every report |

## Why each component exists

| Component | Problem it solves | Evidence the problem exists | Alternatives considered | Cost |
| --- | --- | --- | --- | --- |
| Learned detector (YOLO11n) | Foreground differencing merges hands and packets and needs a static empty table | Classical "spatial" missed swaps when packets touched a hand-shaped region (docs/RESULTS.md) | Keep classical only; DETR-family (slower to fine-tune); open-vocabulary detectors (heavy, unnecessary for 2 classes) | 2.6 M params; ~5–25 ms/frame on M4 CPU depending on backend (see BENCHMARKS) |
| Hand class | Release must not be inferred while a hand touches the packet | The classical clearance proxy is foreground geometry, documented as fooled by held packets | Pose model (MediaPipe) — extra dependency, wrist ≠ grip; depth sensor (hardware) | None beyond the detector |
| ByteTrack | Keep identity through partial hand occlusion | Packets under fingers get low detector scores; one-stage trackers drop them | SORT (drops low-score boxes), DeepSORT/BoT-SORT (ReID network, overkill for ≤10 packets) | ~0.1–0.3 ms/frame |
| ms-clock Kalman | Phone video has variable frame rate | Existing media.py rejects fabricated constant frame rates | Frame-index tracking (wrong under VFR) | none |
| Appearance verify + repair | Tracker swaps identities when packets overlap | Measured: oracle boxes still produced swaps in 6 of 10 dev clips | Appearance in the tracker cost (always-on, slower); ReID CNN (needs training data) | One HSV histogram per crossed unit per frame |
| Ledger `ambiguous_overlap` (0.80 learned, 0.30 classical) | Correctly packed clips held because packets resting close together were "ambiguous" | The 0.30 rule exists because the classical tracker merges touching packets; with per-packet detections, all 118 ambiguous dev frames still had two separate boxes (true overlap, visibility ~0.5) | Box-corner explanation (measured and refuted); masks/segmentation (heavier) | none; recorded in the report, replayed by audit |
| Inferred hand carry (`carry_ms` 2500, binder `carry_coverage` 0.3) | Small packets engulfed by the carrying hand dropped out for ~1 s and broke their path | 13 of 18 failures in one development session | Longer `bridge_ms` (would bridge any gap, not only a hand-carry); hand pose model | Inferred frames never place or remove; decisions marked `inferred_carry_ms`; 0 disables |
| Ledger `bridge_ms` | One missing detection permanently broke a path | Measured dropouts of 1–4 frames under hands; ledger's documented limit is 220 ms | Interpolating boxes (creates evidence that was not seen) | none; the Ledger default is 0 (classical runs unchanged), the learned config sets 220 ms |
| Oracle detector | Separate perception errors from association/decision errors | Needed to attribute failures correctly | — | Simulated clips only (refused for recordings) |

## Timestamps

Every component uses integer milliseconds from the first presentation timestamp. Scans are
attached to the first frame at or after their time. Kalman prediction uses the real elapsed
time. Latency in reports is labelled with its basis (video clock vs. processing clock).

## Run folder (unchanged format)

`plan.json` · `trace.jsonl.gz` (per-frame observations, issues, state) · `report.json` (events,
settings incl. config digest and model SHA-256, timing) · `code/` snapshot · `checksums.json`,
plus for learned runs `tracks.jsonl.gz`, `binding.json`, `verdicts.json`, `alerts.jsonl`.
`python -m checkmate audit RUN` re-runs the ledger from stored observations and must reproduce
every state.
