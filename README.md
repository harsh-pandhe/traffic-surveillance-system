<div align="center">
  <img src="docs/assets/hero_bento.png" alt="Traffic Surveillance System — YOLOv8 + DeepSORT Risk Analytics" width="100%" />
</div>

# Adaptive Spatio-Temporal Traffic Surveillance

Scene-Adaptive Vehicle Classification · Two-Wheeler-Gated Driver & Passenger Helmet Compliance (`Helmet: YES / NO`) · Commodity CPU Execution (< 2 min per 30s video).

CPU-optimized, modular Python pipeline. All results below are measured on real
data and tracked in `results/`, not hand-entered — the papers, report PDFs, and
this README are generated from the same JSON files, so numbers cannot drift.

## Results at a glance

| Phase | Headline result | Report |
|---|---|---|
| 1 — Scene &amp; preprocessing | Learned scene classifier: **0.79** 4-class accuracy (rules: 0.49) | [Phase1_Report.pdf](docs/Phase1_Report.pdf) |
| 2 — Detection models | Wheel-count: SmallCNN 0.787 / RTMDet-CSPNeXt 0.695 / **YOLOv8-cls 0.861** (leak-free split). Helmet: **mAP@50 0.764** (held-out test) | [Phase2_Report.pdf](docs/Phase2_Report.pdf) |
| 3 — Tracking &amp; gating | Multi-frame voting: **91.4% fewer prediction flips** across 22,480 crops. Strict 2-wheeler gating eliminates pedestrian false positives | [Phase3_Report.pdf](docs/Phase3_Report.pdf) |
| 4 — Optimization | Pruning collapses accuracy without fine-tuning (0.31 retention) — fine-tuned recovery restores it (0.98) — then ONNX INT8 shrinks models **3.8–3.9×**; strided batched inference runs 30s video in **106.4s (8.46 FPS)** on CPU | [Phase4_Report.pdf](docs/Phase4_Report.pdf) |

Full step-by-step reproduction: **[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)**.

## IEEE Papers

- **[docs/paper/paper1_proposed_system.pdf](docs/paper/paper1_proposed_system.pdf)** — *Survey & Proposed Architecture* (7 pages, IEEE two-column: 15-paper literature survey, comparison tables, flowcharts, DFD/UML diagrams, existing vs. proposed algorithms)
- **[docs/paper/paper2_results_conclusion.pdf](docs/paper/paper2_results_conclusion.pdf)** — *Implementation & Empirical Evaluation* (7 pages, IEEE two-column: dataset splits, scene/wheel/helmet benchmarks, occlusion ablation, INT8 quantization, 30s CPU runtime, comparative analysis, conclusion)

## Pipeline (per frame)

| # | Stage | Module | Output |
|---|-------|--------|--------|
| 1 | Scene classify | `src/preprocessing/scene_classifier_ml.py` | DAY / NIGHT / FOG / RAIN (every `scene_stride` frames) |
| 2 | Adaptive enhance | `src/preprocessing/enhancements.py` | Pass-through / CLAHE / DCP dehaze / NLM denoise |
| 3 | Vehicle detect | `src/models/vehicle_detector.py` | All road vehicles (2W, 3W, 4W, 6+W) + bike fusion |
| 4 | Wheel classify | `src/models/benchmark_classifier.py` | Batched 2/3/4/6+ wheeler classification (YOLOv8-cls) |
| 5 | Track + vote | `src/tracking/deepsort_tracker.py` | Vehicle IDs + 15-frame temporal wheel majority vote |
| 6 | 2W-gated helmet check | `src/models/helmet_detector.py` | Driver & passenger `Helmet: YES / NO` (2-wheelers only; pedestrians excluded) |
| 7 | Optimize (offline) | `src/optimization/model_quantizer.py` | 30% structured pruning + fine-tune + INT8 ONNX |

## Install

```bash
git clone https://github.com/harsh-pandhe/traffic-surveillance-system.git
cd traffic-surveillance-system
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip setuptools    # see docs/HOW_TO_RUN.md - do not skip
pip install -r requirements.txt
```

Heavy backends (Ultralytics, deep-sort-realtime, torchreid, DeepFace) have
fallbacks so the pipeline never crashes on a missing dependency — but a
missing backend is easy not to notice. **Always verify explicitly:**

```bash
python -c "
from src.tracking.deepsort_tracker import VehicleTracker
from src.tracking.multi_camera_reid import VehicleReID
print('tracker:', VehicleTracker()._backend)   # want: deepsort
print('reid   :', VehicleReID()._backend)      # want: osnet
"
```

## Datasets

Every dataset used is listed with placement in **[DATASETS.md](DATASETS.md)**:
DAWN, ExDark, COCO (Phase 1), a 7-class helmet set + auto-rickshaw crops
(Phase 2), UA-DETRAC + VeRi-776 + HELMET (Phase 3).

## Weights

Trained weights load from `weights/` (paths in `config/settings.yaml`):

- `helmet_yolov8.pt` — 7-class helmet compliance detector (mAP@50 0.764; ONNX FP32/INT8 export retains 99%, see `docs/PHASE4.md`)
- `wheel_yolov8_cls.pt` / `wheel_cnn.pt` / `wheel_cspnext.pt` — wheel-count models
- `scene_classifier.joblib` — learned scene classifier
- `osnet_x0_25.pth` — OSNet ReID backbone (off-the-shelf; not fine-tuned — see [issue #14](https://github.com/harsh-pandhe/traffic-surveillance-system/issues/14))

Retrain any of these with the scripts in `scripts/` — see
[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) for exact commands and expected output.

## Run

```bash
python main.py --source data/raw/clip.mp4                    # process a clip (< 2 min per 30s on CPU)
python main.py --source 0 --show                           # live webcam
python main.py --optimize                                  # Phase 4 prune+quantize+export
```

Annotated video → `outputs/annotated.mp4` (shows vehicle wheel class + `Helmet: YES / NO` on 2-wheelers, with standalone pedestrians excluded).

## Tests

```bash
pip install pytest && pytest tests/ -v
```

Regression tests for defects that actually shipped here: inverted helmet
compliance, config/weights mismatch, train/val leakage, and silent
DeepSORT/OSNet fallbacks. Runs in CI on every push (`.github/workflows/tests.yml`).

## Config

Everything (paths, thresholds, weights, stride settings) lives in
`config/settings.yaml`. No hard-coded constants in code.

## Metrics

`utils/metrics.py` — mAP@50, precision, recall, latency (ms), FPS, RAM, CPU%.
`utils.BenchmarkReport` tabulates before/after optimization.

## Documentation

- [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) — step-by-step execution guide
- [docs/PHASE1.md](docs/PHASE1.md) · [PHASE2.md](docs/PHASE2.md) · [PHASE3.md](docs/PHASE3.md) · [PHASE4.md](docs/PHASE4.md) — per-phase technical notes
- [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — full completion plan and status
- [DATASETS.md](DATASETS.md) — dataset sources and placement
