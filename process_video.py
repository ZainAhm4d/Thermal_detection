"""
Offline test: run person detection + ByteTrack tracking on a video file and write an annotated MP4.

Each person gets an ID (#1, #2, ...) with their time in view; the number of unique people
seen is shown on the video and printed at the end.

Usage:
    python process_video.py input.mp4 [-o output.mp4] [--thermal] [--conf 0.6]
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

import cv2

from person_tracker import PersonTracker, draw_plain, draw_tracks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--model", default="yolov8s-thermal", help="default yolov8s-thermal")
    ap.add_argument("--conf", type=float, default=0.6, help="minimum confidence to count as a person (default 0.6)")
    ap.add_argument("--thermal", action="store_true", help="apply thermal CLAHE preprocessing")
    ap.add_argument("--backend", default="cpu", help="cpu (PyTorch, uses the NVIDIA GPU if present) | onnx | openvino")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="model resolution: 1280 finds small/distant people better, 640 is faster")
    ap.add_argument("--plain", action="store_true",
                    help="draw only boxes around people (no IDs, times, scores or counters)")
    ap.add_argument("--confirm", type=float, default=0.88,
                    help="peak confidence a person must reach once before being shown (default 0.88; "
                         "lower = more people found but more trees/objects)")
    ap.add_argument("--small-confirm", type=float, default=0.7,
                    help="peak confidence needed for SMALL/distant boxes (default 0.7)")
    ap.add_argument("--small-height", type=float, default=12,
                    help="boxes shorter than this %% of the frame height count as small (default 12)")
    ap.add_argument("--min-height", type=float, default=5,
                    help="ignore boxes shorter than this %% of the frame height (default 5)")
    ap.add_argument("--min-ratio", type=float, default=0.2)
    ap.add_argument("--max-ratio", type=float, default=0.8,
                    help="max box width/height; 0.8 drops side-on animals (people are ~0.3-0.5)")
    args = ap.parse_args()

    out_path = args.output or str(Path(args.input).with_name(Path(args.input).stem + "_processed.mp4"))

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = PersonTracker(args.model, args.thermal, args.conf, args.backend, frame_rate=fps,
                            min_ratio=args.min_ratio, max_ratio=args.max_ratio, imgsz=args.imgsz,
                            min_height=args.min_height / 100, confirm=args.confirm,
                            small_confirm=args.small_confirm, small_height=args.small_height / 100)

    raw_path = out_path + ".raw.mp4"
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    idx = frames_with_person = 0
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracks = tracker.update(frame, idx / fps)  # video time, not wall-clock time
            if tracks:
                frames_with_person += 1
            if args.plain:
                draw_plain(frame, tracks)
            else:
                draw_tracks(frame, tracks, tracker.unique_count, y=46)
                secs = int(idx / fps)
                cv2.putText(frame, f"{secs // 60:02d}:{secs % 60:02d}  frame {idx}", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            writer.write(frame)
            idx += 1
            if idx % 25 == 0:
                print(f"  {idx}/{total} frames ({idx / (time.time() - t0):.1f} fps)", end="\r")
    finally:
        cap.release()
        writer.release()

    _to_h264(raw_path, args.input, out_path)
    print(f"\nDone: {idx} frames, person in view in {frames_with_person}. Output: {out_path}")
    tracker.print_summary()


def _to_h264(raw_path: str, source_path: str, out_path: str) -> None:
    """Re-encode OpenCV's mp4v output to H.264/AAC (WhatsApp/browser compatible), keeping source audio."""
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", raw_path, "-i", source_path,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-pix_fmt", "yuv420p", "-profile:v", "main",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        "-movflags", "+faststart",
        out_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        os.remove(raw_path)
    except Exception as exc:
        print(f"\nH.264 conversion failed ({exc}); raw mp4v file kept at {raw_path}")


if __name__ == "__main__":
    main()
