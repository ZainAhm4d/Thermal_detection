"""Fine-tune the thermal person-detection model on the LLVIP dataset in Data/.

Starts from the HuggingFace thermal model the add-on ships with
(pitangent-ds/YOLOv8-human-detection-thermal) and continues training on the
local dataset, then evaluates base vs. fine-tuned on the same val split.

Usage:
    python scripts/train_thermal.py --epochs 10
"""
import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_YAML = REPO / "Data" / "dataset.yaml"
MODELS_DIR = REPO / "data" / "models"
BASE_MODEL = MODELS_DIR / "yolov8s-thermal-base.pt"
# Path the add-on's InferenceService actually loads:
DEPLOY_PATH = MODELS_DIR / "yolov8s-thermal.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="thermal_finetune")
    ap.add_argument("--deploy", action="store_true",
                    help="copy best.pt over data/models/yolov8s-thermal.pt")
    ap.add_argument("--compare-with", default=None,
                    help="extra checkpoint to benchmark against (e.g. a previous "
                         "fine-tune); deploy requires beating it too")
    args = ap.parse_args()

    from ultralytics import YOLO

    print(f"[train] base model : {BASE_MODEL}")
    print(f"[train] dataset    : {DATA_YAML}")

    model = YOLO(str(BASE_MODEL))
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(REPO / "runs" / "thermal"),
        name=args.name,
        exist_ok=True,
        # Fine-tuning schedule: low LR so we adapt rather than forget.
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=1.0,
        patience=max(5, args.epochs // 2),
        # Thermal imagery is near-grayscale: colour jitter is mostly noise,
        # and people are never upside-down, so no vertical flip.
        hsv_h=0.0,
        hsv_s=0.2,
        hsv_v=0.4,
        degrees=2.0,
        translate=0.1,
        scale=0.4,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=3,
        erasing=0.2,
        plots=True,
        val=True,
        seed=0,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\n[train] done. best weights: {best}")


    # --- Compare every candidate on the exact same validation split ---
    def evaluate(label, weights, tag):
        print("\n[eval] validating " + label + " ...")
        return YOLO(str(weights)).val(
            data=str(DATA_YAML), imgsz=args.imgsz, device=args.device,
            project=str(REPO / "runs" / "thermal"), name=f"{args.name}_val_{tag}",
            exist_ok=True, plots=False,
        )

    refs = [("base", BASE_MODEL, "base")]
    if args.compare_with:
        refs.append(("previous", Path(args.compare_with), "prev"))

    scored = [(label, evaluate(label, w, tag)) for label, w, tag in refs]
    new_m = evaluate("fine-tuned", best, "new")

    print("\n" + "=" * 70)
    print("RESULTS (validation split: Data/test, 3463 images)")
    print("=" * 70)
    print(f"  {'model':<12} {'mAP50':>8} {'mAP50-95':>9} {'P':>8} {'R':>8}")
    for label, m in scored + [("fine-tuned", new_m)]:
        b = m.box
        print(f"  {label:<12} {b.map50:>8.4f} {b.map:>9.4f} {b.mp:>8.4f} {b.mr:>8.4f}")

    print("")
    for label, m in scored:
        d = new_m.box.map50 - m.box.map50
        verdict = "better" if d > 0 else "not better"
        print(f"  mAP50 vs {label:<10} {d:+.4f}  ({verdict})")

    # Must beat every reference, not just the original base model.
    improved = all(new_m.box.map50 > m.box.map50 for _, m in scored)
    print("\nverdict: " + ("DEPLOY" if improved else "KEEP EXISTING"))

    if args.deploy:
        if not improved:
            print("\n[deploy] skipped: new model did not beat every reference.")
        else:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            if DEPLOY_PATH.exists():
                backup = MODELS_DIR / "yolov8s-thermal.prev.pt"
                shutil.copy(DEPLOY_PATH, backup)
                print(f"[deploy] previous weights backed up -> {backup}")
            shutil.copy(best, DEPLOY_PATH)
            print(f"[deploy] active model updated -> {DEPLOY_PATH}")
            # Stale exported engines would otherwise shadow the new .pt
            for stale in ("yolov8s-thermal.onnx", "yolov8s-thermal.engine"):
                sp = MODELS_DIR / stale
                if sp.exists():
                    sp.rename(sp.with_suffix(sp.suffix + ".stale"))
                    print(f"[deploy] retired stale export: {sp.name}")
            ov = MODELS_DIR / "yolov8s-thermal_openvino_model"
            if ov.exists():
                ov.rename(ov.with_name(ov.name + "_stale"))
                print(f"[deploy] retired stale export: {ov.name}")


if __name__ == "__main__":
    main()
