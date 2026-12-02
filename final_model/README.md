# Thermal Person-Detection Models

Fine-tuned from `pitangent-ds/YOLOv8-human-detection-thermal` on the LLVIP
thermal dataset in `Data/` (12,023 train images, 1 class: `person`).

Trained 2026-12-02 on an RTX 4060 Laptop GPU (CUDA 12.8, AMP enabled).

---

## Which model to use

> **For real-world thermal footage, use `original_base_for_reference.pt`
> (the stock model), not the fine-tune.**

This is counter-intuitive, so the evidence is below. The fine-tune scores far
higher on the LLVIP benchmark but performs **much worse** on actual thermal
scope/camera footage. It overfit to LLVIP's domain.

| Use case | Model |
|---|---|
| Real thermal camera / scope footage | **`original_base_for_reference.pt`** |
| LLVIP-like benchmarks only | `thermal_person_best.pt` |

---

## Benchmark results (LLVIP test split)

3,463 held-out images, 7,357 person instances — same split for all three:

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| `original_base_for_reference.pt` | 0.7545 | 0.4331 | 0.8046 | 0.6985 |
| `thermal_person_best.pt` (10 ep) | **0.9511** | 0.6436 | 0.9227 | **0.9024** |
| `thermal_person_50ep_alt.pt` | 0.9484 | **0.6533** | **0.9244** | 0.8828 |

On this benchmark the fine-tune looks like a +19.7 point win.

## Real-world results (handheld thermal scope video)

The same models on frames from 640x480 handheld thermal scope footage
(outdoor, long range, HUD overlay), `imgsz=1280`, `conf=0.30`:

| Frame | Fine-tuned (10 ep) | 50 ep | **Stock base** |
|---|---|---|---|
| 13400 (crowd of ~10) | 1 det (max 0.37) | 1 (0.47) | **23 (0.92)** |
| 13500 | 1 (0.65) | 4 (0.70) | **40 (0.93)** |
| 16800 | 2 (0.56) | 2 (0.41) | **38 (0.95)** |
| 16200 | 3 (0.78) | 5 (0.78) | **31 (0.95)** |
| 11400 | 3 (0.60) | 4 (0.68) | **30 (0.95)** |
| 6267 | 1 (0.72) | 2 (0.69) | **33 (0.84)** |

Rendered side by side on the crowd frame, the fine-tuned model boxes **only the
HUD's drawn human icon** and misses every real person; the stock model boxes the
actual people.

### Why

Catastrophic forgetting / domain overfit. LLVIP is fixed-mount urban street
scenes with close, large, well-separated pedestrians. Ten epochs of single-class
fine-tuning on it specialised the model to that distribution and destroyed its
generalisation to other thermal imagery. The LLVIP score is real; it simply does
not predict performance anywhere else.

**Lesson: a benchmark drawn from the same cameras and scenes as the training set
cannot validate a fine-tune. Hold out real target-domain footage.**

### What a useful retrain would need

- Target-domain footage in the training set (scope/long-range/panning).
- Mixed data so LLVIP cannot dominate, or freeze the backbone and train only
  the head.
- Fewer epochs, lower LR, and early stopping against a **target-domain** val set.
- Heavy small-object augmentation — the fine-tune never saw a person under
  ~40 px tall. Figures 13x34 px are undetectable by all models here.

---

## Files

| File | What it is |
|---|---|
| `original_base_for_reference.pt` | Stock HuggingFace weights. **Best real-world performance.** |
| `thermal_person_best.pt` | 10-epoch LLVIP fine-tune. Benchmark-best, real-world-poor. |
| `thermal_person_50ep_alt.pt` | 50-epoch fine-tune. No better than 10 epochs. |
| `training_metrics_10ep.csv` | Per-epoch metrics. |
| `training_metrics_50ep.csv` | Per-epoch metrics; plateaued at ~epoch 15. |
| `training_curves_10ep.png` | Loss and metric curves. |
| `dataset.yaml` | Dataset config used for training and validation. |

Architecture note: despite the `yolov8s` name, these checkpoints are
architecturally **yolov8n** (3.0M params, 8.2 GFLOPs). Inference ~2.0 ms/image
on an RTX 4060.

## Usage

```bash
# Retrain (see the caveats above first)
python scripts/train_thermal.py --epochs 10 --batch 12

# Run detection + tracking on scope footage (uses the stock base model)
python scripts/detect_scope_video.py input.mp4 -o out.mp4
```

The add-on loads `data/models/yolov8s-thermal.pt`. To use the stock model there,
copy `original_base_for_reference.pt` over it and **restart the add-on**
(`InferenceService` caches the model at load). Any `.onnx` / `.engine` /
OpenVINO export in `data/models/` takes priority over the `.pt` and must be
removed first, or the stale export will be served instead.

Dataset licence: LLVIP via Roboflow, CC BY 4.0 — see `Data/README.roboflow.txt`.
