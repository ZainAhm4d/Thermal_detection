# Final Thermal Person-Detection Model

Fine-tuned from `pitangent-ds/YOLOv8-human-detection-thermal` on the LLVIP
thermal dataset in `Data/` (12,023 train images, 1 class: `person`).

Trained 2026-12-02 on an RTX 4060 Laptop GPU (CUDA 12.8, AMP enabled).

## Which file to use

**`thermal_person_best.pt`** — this is the model to use. It is byte-identical
to the weights currently deployed at `data/models/yolov8s-thermal.pt`, which is
the path the add-on's `InferenceService` loads.

## Results

All three models evaluated on the **same** held-out split (`Data/test`,
3,463 images, 7,357 person instances):

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| `original_base_for_reference.pt` | 0.7545 | 0.4331 | 0.8046 | 0.6985 |
| **`thermal_person_best.pt`** | **0.9511** | 0.6436 | 0.9227 | **0.9024** |
| `thermal_person_50ep_alt.pt` | 0.9484 | **0.6533** | **0.9244** | 0.8828 |

Headline gain over the stock model: **+19.7 points mAP50**, and recall rose
from 0.6985 to 0.9024 — the base model missed ~30% of people, this one misses
under 10%.

Inference cost is unchanged (~2.0 ms/image on the 4060); the architecture was
not modified.

## Why the 10-epoch model beat the 50-epoch one

`thermal_person_best.pt` came from a 10-epoch run. A longer 50-epoch run was
also trained and scored *slightly worse* on mAP50 (-0.0027). Its mAP50 curve
plateaued around epoch 15 and then oscillated between 0.940 and 0.952 for the
remaining 35 epochs.

The longer run traded recall for precision: tighter boxes (+0.0097 mAP50-95)
but 2 points less recall. For person detection on a thermal security feed,
missing fewer people matters more than tighter boxes, so the 10-epoch model is
the better choice on its merits.

`thermal_person_50ep_alt.pt` is kept only in case box-localisation precision
ever matters more than catching everyone.

The limiting factor is model capacity, not training length: despite the
`yolov8s` name, this checkpoint is architecturally a **yolov8n**
(3.0M parameters, 8.2 GFLOPs). Training a true `yolov8s` backbone is the next
meaningful experiment, not more epochs.

## Caveat on these numbers

The validation split is LLVIP's own test split — same cameras and scenes as the
training images. Expect lower numbers on a different thermal camera. For a
trustworthy estimate, evaluate on footage from the actual deployment camera.

## Files

| File | What it is |
|---|---|
| `thermal_person_best.pt` | **Use this.** Best model, 10-epoch fine-tune. |
| `thermal_person_50ep_alt.pt` | 50-epoch alternate; higher mAP50-95, lower recall. |
| `original_base_for_reference.pt` | Stock HuggingFace weights. Revert target. |
| `training_metrics_10ep.csv` | Per-epoch metrics for the deployed model. |
| `training_metrics_50ep.csv` | Per-epoch metrics for the 50-epoch run. |
| `training_curves_10ep.png` | Loss and metric curves. |
| `dataset.yaml` | Dataset config used for training and validation. |

## Reproducing / usage

```bash
# Retrain
python scripts/train_thermal.py --epochs 10 --batch 12 --deploy

# Use directly
python -c "from ultralytics import YOLO; \
  print(YOLO('final_model/thermal_person_best.pt').predict('image.jpg'))"
```

To revert the add-on to stock weights, copy
`original_base_for_reference.pt` over `data/models/yolov8s-thermal.pt`.

Note: the add-on caches the loaded model, so **restart it** after swapping
weights. If ONNX / OpenVINO / TensorRT exports exist in `data/models/`, they
take priority over the `.pt` and must be regenerated or removed.

Dataset licence: LLVIP via Roboflow, CC BY 4.0 — see `Data/README.roboflow.txt`.
