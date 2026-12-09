"""Evaluate camera motion compensation on real thermal footage.

Two measurements, reported separately because they answer different questions:

A. REAL FOOTAGE (as recorded). How well consecutive frames line up after
   compensation, versus no compensation and versus the older translation-only
   phase correlation. Reported as mean absolute grey-level difference and as
   the share of pixels that a plain differencing detector would flag as motion
   (|diff| > --diff-thresh). People and the dog in the clip genuinely move, so
   neither number reaches zero; what matters is the comparison.

B. REAL FRAMES + KNOWN SYNTHETIC CAMERA MOTION. A real frame is warped by a
   known pan / tilt / zoom / roll, so the true camera motion is known exactly
   and the estimate's error can be measured in pixels. Speeds are expressed in
   degrees per second for the SKUA-LR (6.2 deg across 640 px, ~103 px/deg) at
   both the 30 fps sensor rate and the add-on's 5 fps analysis rate.
   LIMITATION: a warped still frame has no parallax, no motion blur (unless
   --smear), no AGC/NUC changes and no rolling readout. It measures the
   estimator, not a real PTZ head; real footage is still required.

Usage:
    python scripts/eval_camera_motion.py VIDEO [--step 1] [--synthetic-frames 40]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.services.camera_motion_compensation import (  # noqa: E402
    SKUA_LR_OVERLAY,
    CameraMotionCompensator,
    CompensationConfig,
    align_previous,
)
from app.services.tracking import estimate_camera_shift  # noqa: E402

PX_PER_DEG = 640 / 6.2


def overlay_mask(h, w, regions):
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in regions:
        m[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 0
    return m


def translation_matrix(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


def diff_stats(prev, cur, m, scene_mask, thresh):
    """Mean |diff| and flagged share after aligning prev onto cur with m."""
    class _M:  # minimal stand-in for CameraMotion
        matrix = m
    aligned, valid = align_previous(prev, _M)
    v = (valid > 0) & (scene_mask > 0)
    if not v.any():
        return float("nan"), float("nan")
    d = cv2.absdiff(aligned, cur)[v]
    return float(d.mean()), float((d > thresh).mean())


# --------------------------------------------------------------------------
# A. real footage
# --------------------------------------------------------------------------
def eval_real(path, step, thresh, limit):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    comp = CameraMotionCompensator(CompensationConfig(ignore_regions=SKUA_LR_OVERLAY))
    prev = None
    acc = {k: [] for k in ("none", "shift", "new")}
    methods, states, times = Counter(), Counter(), []
    idx = n = 0
    while True:
        ok, frame = cap.read()
        if not ok or (limit and n >= limit):
            break
        if idx % step:
            idx += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        m = comp.update(gray, idx / fps)
        if prev is not None:
            h, w = gray.shape
            scene = overlay_mask(h, w, SKUA_LR_OVERLAY)
            methods[m.method] += 1
            states[m.state.value] += 1
            times.append(m.elapsed_ms)
            sx, sy = estimate_camera_shift(prev.astype(np.float32), gray.astype(np.float32))
            acc["none"].append(diff_stats(prev, gray, np.eye(3), scene, thresh))
            acc["shift"].append(diff_stats(prev, gray, translation_matrix(-sx, -sy), scene, thresh))
            acc["new"].append(diff_stats(prev, gray, m.matrix if m.reliable else np.eye(3),
                                         scene, thresh))
            n += 1
        prev = gray
        idx += 1
        if n and n % 2000 == 0:
            print(f"  real: {n} pairs", flush=True)
    cap.release()
    out = {"pairs": n, "fps_source": fps, "frame_step": step, "diff_thresh": thresh}
    for k, v in acc.items():
        a = np.array(v)
        out[k] = {"mean_abs_diff": float(np.nanmean(a[:, 0])),
                  "flagged_share": float(np.nanmean(a[:, 1])),
                  "flagged_share_p95": float(np.nanpercentile(a[:, 1], 95))}
    t = np.array(times)
    out["methods"] = dict(methods)
    out["states"] = dict(states)
    out["ms_median"] = float(np.median(t))
    out["ms_p95"] = float(np.percentile(t, 95))
    return out


# --------------------------------------------------------------------------
# B. real frames + known synthetic camera motion
# --------------------------------------------------------------------------
def clean_frame(frame):
    """Inpaint the burned-in overlay so it moves with the scene when warped."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = 255 - overlay_mask(h, w, SKUA_LR_OVERLAY)
    return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA)


def similarity(w, h, dx, dy, scale, rot):
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale)
    m[0, 2] += dx
    m[1, 2] += dy
    return np.vstack([m, [0, 0, 1]])


def grid_error(m_est, m_true, w, h):
    xs, ys = np.meshgrid(np.linspace(w * 0.1, w * 0.9, 9), np.linspace(h * 0.1, h * 0.9, 7))
    p = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    a, b = m_est @ p, m_true @ p
    a, b = a[:2] / a[2], b[:2] / b[2]
    return float(np.linalg.norm(a - b, axis=0).mean())


def smear(img, dx, dy, frac):
    """Approximate motion blur: a line kernel along the motion, frac of the step."""
    length = int(round(math.hypot(dx, dy) * frac))   # px/s x seconds
    if length < 2:
        return img
    k = np.zeros((length * 2 + 1, length * 2 + 1), np.float32)
    ang = math.atan2(dy, dx)
    c = length
    cv2.line(k, (int(c - math.cos(ang) * length / 2), int(c - math.sin(ang) * length / 2)),
             (int(c + math.cos(ang) * length / 2), int(c + math.sin(ang) * length / 2)), 1.0, 1)
    k /= k.sum()
    return cv2.filter2D(img, -1, k)


def eval_synthetic(path, n_frames, thresh, smear_frac):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n_frames))
        ok, f = cap.read()
        if ok:
            frames.append(clean_frame(f))
    cap.release()
    h, w = frames[0].shape

    cases = []
    for deg_s in (2, 5, 10, 20):
        for fps in (30, 5):
            px = deg_s * PX_PER_DEG / fps
            if px > w * 0.8:
                continue
            cases.append((f"pan {deg_s} deg/s @ {fps} fps ({px:.0f} px/frame)", (-px, 0, 1.0, 0.0),
                          (-deg_s * PX_PER_DEG, 0.0)))
    for deg_s, fps in ((2, 30), (5, 5)):
        px = deg_s * PX_PER_DEG / fps
        cases.append((f"tilt {deg_s} deg/s @ {fps} fps ({px:.0f} px/frame)", (0, px, 1.0, 0.0),
                      (0.0, deg_s * PX_PER_DEG)))
    cases.append(("diagonal pan+tilt 5 deg/s @ 30 fps", (-12, 12, 1.0, 0.0), (-360.0, 360.0)))
    cases.append(("smooth zoom 1%/frame", (0, 0, 1.01, 0.0), (0.0, 0.0)))
    cases.append(("smooth zoom 3%/frame", (0, 0, 1.03, 0.0), (0.0, 0.0)))
    cases.append(("roll 0.5 deg/frame", (0, 0, 1.0, 0.5), (0.0, 0.0)))
    cases.append(("digital zoom step 2x (must be flagged)", (0, 0, 2.0, 0.0), (0.0, 0.0)))

    cfg = CompensationConfig(ignore_regions=SKUA_LR_OVERLAY)
    scene = np.full((h, w), 255, np.uint8)
    results = []
    for name, (dx, dy, s, r), (vx, vy) in cases:
        m_true = similarity(w, h, dx, dy, s, r)
        errs, shift_errs, reliable, flagged_raw, flagged_new, ms = [], [], 0, [], [], []
        for f0 in frames:
            # Steady pan: both frames carry the same smear, of length
            # speed x sensor time constant (independent of analysis rate).
            f = smear(f0, vx, vy, smear_frac) if smear_frac > 0 else f0
            nxt = cv2.warpAffine(f, m_true[:2], (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
            comp = CameraMotionCompensator(cfg)
            comp.update(f, 0.0)
            m = comp.update(nxt, 1 / 30)
            ms.append(m.elapsed_ms)
            sx, sy = estimate_camera_shift(f.astype(np.float32), nxt.astype(np.float32))
            shift_errs.append(grid_error(translation_matrix(-sx, -sy), m_true, w, h))
            flagged_raw.append(diff_stats(f, nxt, np.eye(3), scene, thresh)[1])
            if m.reliable:
                reliable += 1
                errs.append(grid_error(m.matrix, m_true, w, h))
                flagged_new.append(diff_stats(f, nxt, m.matrix, scene, thresh)[1])
        e = np.array(errs) if errs else np.array([np.nan])
        results.append({
            "case": name,
            "reliable_share": reliable / len(frames),
            "err_px_median": float(np.nanmedian(e)),
            "err_px_p95": float(np.nanpercentile(e, 95)),
            "wrong_but_trusted": int(np.sum(e > 3.0)),
            "shift_only_err_px_median": float(np.median(shift_errs)),
            "false_motion_share_uncompensated": float(np.mean(flagged_raw)),
            "false_motion_share_compensated": float(np.mean(flagged_new)) if flagged_new else None,
            "ms_median": float(np.median(ms)),
        })
        print(f"  synthetic: {name}", flush=True)
    return {"frames": len(frames), "smear_frac": smear_frac, "cases": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--step", type=int, default=1, help="use every Nth frame for part A")
    ap.add_argument("--limit", type=int, default=0, help="max frame pairs for part A (0 = all)")
    ap.add_argument("--diff-thresh", type=int, default=15)
    ap.add_argument("--synthetic-frames", type=int, default=40)
    ap.add_argument("--smear", type=float, default=0.0,
                    help="approximate motion blur: sensor time constant in seconds "
                         "(uncooled microbolometers: ~0.008-0.015)")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    t0 = time.time()
    report = {}
    if not args.skip_real:
        print("A. real footage ...", flush=True)
        report["real"] = eval_real(args.video, args.step, args.diff_thresh, args.limit)
    print("B. real frames + known synthetic camera motion ...", flush=True)
    report["synthetic"] = eval_synthetic(args.video, args.synthetic_frames,
                                         args.diff_thresh, args.smear)
    report["seconds"] = time.time() - t0

    if "real" in report:
        r = report["real"]
        print(f"\nA. REAL FOOTAGE  ({r['pairs']} consecutive pairs, |diff|>{r['diff_thresh']})")
        print(f"   {'':26s} {'mean|diff|':>10s} {'flagged px':>11s} {'p95 flagged':>12s}")
        for k, label in (("none", "no compensation"), ("shift", "old: translation only"),
                         ("new", "new: compensated")):
            print(f"   {label:26s} {r[k]['mean_abs_diff']:10.2f} "
                  f"{100 * r[k]['flagged_share']:10.2f}% {100 * r[k]['flagged_share_p95']:11.2f}%")
        print(f"   methods {r['methods']}")
        print(f"   camera states {r['states']}")
        print(f"   time per frame: median {r['ms_median']:.1f} ms, p95 {r['ms_p95']:.1f} ms")
    s = report["synthetic"]
    print(f"\nB. SYNTHETIC CAMERA MOTION ON {s['frames']} REAL FRAMES  (smear={s['smear_frac']})")
    print(f"   {'case':46s} {'trusted':>7s} {'err med':>7s} {'err p95':>7s} {'bad':>4s} "
          f"{'old err':>7s} {'false px raw':>12s} {'false px new':>12s}")
    for c in s["cases"]:
        fn = c["false_motion_share_compensated"]
        print(f"   {c['case']:46s} {100 * c['reliable_share']:6.0f}% {c['err_px_median']:7.2f} "
              f"{c['err_px_p95']:7.2f} {c['wrong_but_trusted']:4d} "
              f"{c['shift_only_err_px_median']:7.2f} "
              f"{100 * c['false_motion_share_uncompensated']:11.2f}% "
              f"{(f'{100 * fn:11.2f}%' if fn is not None else '          -')}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nJSON: {args.json}")


if __name__ == "__main__":
    main()
