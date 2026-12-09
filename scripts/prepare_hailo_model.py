"""Prepare the thermal YOLO model for the Hailo compiler (run on a PC).

Produces, in --out:
  <name>.onnx          the model exported at --imgsz (opset 11, static shape)
  <name>.names.json    class names, copied beside the .hef on the Pi
  calib/*.jpg          calibration frames for INT8 quantisation, prepared
                       exactly like the app prepares frames for inference
                       (full frame or motion-sized crop, stretched to
                       imgsz x imgsz, grayscale shown as 3 channels)
  COMPILE.txt          the Hailo Model Zoo command to run next

The compiler itself (Hailo Dataflow Compiler / Model Zoo) needs an x86-64
Ubuntu PC and a free Hailo developer account; it is not run here.

Calibration frames should come from the REAL camera footage the system will
watch (day and night, near and far people, empty scenes, the HUD if it is
in the picture): quantisation is tuned to whatever they contain.

Example:
  python scripts/prepare_hailo_model.py --weights data/models/yolov8s-thermal.pt \
      --video "footage1.mp4" --video "footage2.mp4" --imgsz 1280 --out hailo_build
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2


def app_style_input(frame, imgsz: int, rng: random.Random, crop_share: float):
    """Same geometry as DetectorWorker._motion_crop_thermal_frame."""
    h, w = frame.shape[:2]
    if rng.random() < crop_share and w > 200 and h > 200:
        bw, bh = rng.randint(10, max(11, w // 6)), rng.randint(20, max(21, h // 4))
        bx, by = rng.randint(0, w - bw), rng.randint(0, h - bh)
        pad_x, pad_y = max(bw, 80), max(bh, 80)
        x1, y1 = max(0, bx - pad_x), max(0, by - pad_y)
        x2, y2 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
        if x2 - x1 >= 64 and y2 - y1 >= 64:
            frame = frame[y1:y2, x1:x2]
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(cv2.resize(gray, (imgsz, imgsz)), cv2.COLOR_GRAY2BGR)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", action="append", required=True,
                    help="footage for calibration (repeatable)")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="network input; must equal detection.inference_resolution")
    ap.add_argument("--n-calib", type=int, default=1024)
    ap.add_argument("--crop-share", type=float, default=0.5,
                    help="share of calibration images that are motion-style crops")
    ap.add_argument("--out", default="hailo_build")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    calib = out / "calib"
    if calib.exists():
        shutil.rmtree(calib)
    calib.mkdir(parents=True)
    name = Path(args.weights).stem

    model = YOLO(args.weights)
    names = {int(k): str(v) for k, v in model.names.items()}
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=11,
                                 simplify=True, dynamic=False))
    shutil.copy(exported, out / f"{name}.onnx")
    (out / f"{name}.names.json").write_text(json.dumps(names))

    rng = random.Random(args.seed)
    picks = []
    for v in args.video:
        cap = cv2.VideoCapture(v)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        picks += [(v, i) for i in range(0, max(n, 1), 3)]
    rng.shuffle(picks)
    picks = sorted(picks[:args.n_calib])
    written = 0
    cap, cur = None, None
    for v, i in picks:
        if cur != v:
            if cap is not None:
                cap.release()
            cap, cur = cv2.VideoCapture(v), v
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        img = app_style_input(frame, args.imgsz, rng, args.crop_share)
        cv2.imwrite(str(calib / f"{written:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        written += 1
    if cap is not None:
        cap.release()

    n_cls = len(names)
    cmd = (f"hailomz compile yolov8s --ckpt {name}.onnx --hw-arch hailo8 "
           f"--calib-path calib/ --classes {n_cls} --performance\n")
    (out / "COMPILE.txt").write_text(
        "On an x86-64 Ubuntu PC with the Hailo Dataflow Compiler and Model Zoo installed,\n"
        f"from inside {out}/ run:\n\n  {cmd}\n"
        f"The network input is {args.imgsz}x{args.imgsz}: edit the model-zoo yaml's input\n"
        "shape if it differs from the default 640, and keep its NMS post-process.\n"
        "Use --hw-arch hailo8 for the AI HAT+ 26 TOPS (hailo8l for the 13 TOPS board).\n\n"
        f"Copy the resulting {name}.hef and {name}.names.json to the Pi:\n"
        f"  /opt/thermal-vision/data/models/\n"
        f"and set detection.inference_resolution to [{args.imgsz}, {args.imgsz}].\n"
        "Then re-check detection on real footage: INT8 quantisation shifts scores.\n")
    print(f"exported {out / (name + '.onnx')} ({n_cls} classes: {names})")
    print(f"calibration images: {written} in {calib}")
    print(f"next: see {out / 'COMPILE.txt'}")


if __name__ == "__main__":
    main()
