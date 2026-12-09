"""YOLO inference on a Hailo-8 / Hailo-8L / Hailo-10H accelerator (Raspberry Pi AI HAT+).

The model must first be compiled to a ``.hef`` file with Hailo's Dataflow
Compiler, on an x86 Linux PC, WITH the NMS post-process included (the Hailo
Model Zoo ``hailomz compile yolov8s ...`` flow does that). See
``docs/RASPBERRY_PI.md``. INT8 quantisation changes scores slightly, so
detection thresholds must be re-checked on real footage after compiling.

``HailoYOLO`` mimics the small part of the Ultralytics ``YOLO`` interface that
``InferenceService`` uses -- ``model(frame, conf=..., ...)`` returning results
with ``.boxes`` (``cls``, ``conf``, ``xyxy``) and ``.names`` -- so the rest of
the pipeline is unchanged and PyTorch is not needed on the Pi.

Only ``_HailoRunner`` touches the hardware (``hailo_platform``, from the
HailoRT package). It is NOT tested on hardware here; everything around it
(letterbox, output parsing, box mapping) is unit-tested with a fake runner.
"""
from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def hailo_available() -> bool:
    try:
        import hailo_platform  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def letterbox(img: np.ndarray, size: Tuple[int, int], pad_value: int = 114
              ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize keeping aspect ratio into ``size`` (h, w), centred, padded.
    Returns (image, scale, (pad_x, pad_y)) -- the same geometry as Ultralytics."""
    th, tw = size
    h, w = img.shape[:2]
    r = min(th / h, tw / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) \
        else img
    px, py = (tw - nw) // 2, (th - nh) // 2
    out = np.full((th, tw, 3), pad_value, np.uint8)
    out[py:py + nh, px:px + nw] = resized
    return out, r, (px, py)


def parse_nms_by_class(raw: Any, conf: float) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
    """Hailo NMS output (FLOAT32, by class) for one image:
    a sequence per class of arrays ``[y_min, x_min, y_max, x_max, score]``,
    normalised to the network input. Returns (class_id, score, xyxy_norm)."""
    out = []
    for cls_id, dets in enumerate(raw):
        arr = np.asarray(dets, np.float32).reshape(-1, 5) if len(dets) else np.zeros((0, 5))
        for y1, x1, y2, x2, s in arr:
            if s >= conf:
                out.append((cls_id, float(s), (float(x1), float(y1), float(x2), float(y2))))
    return out


class _Tensor:
    """Just enough of a torch tensor for ``box.xyxy[0].cpu().numpy()``."""

    def __init__(self, a: np.ndarray):
        self._a = a

    def __getitem__(self, i):
        v = self._a[i]
        return _Tensor(v) if isinstance(v, np.ndarray) else v

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def __len__(self):
        return len(self._a)


class _Box:
    def __init__(self, cls_id: int, score: float, xyxy: Sequence[float]):
        self.cls = _Tensor(np.array([cls_id], np.float32))
        self.conf = _Tensor(np.array([score], np.float32))
        self.xyxy = _Tensor(np.array([list(xyxy)], np.float32))


class _Result:
    def __init__(self, boxes: List[_Box], names: Dict[int, str]):
        self.boxes = boxes
        self.names = names


class _HailoRunner:   # pragma: no cover - needs the accelerator
    """Keeps one configured network open; ``run(nhwc_uint8) -> raw output``."""

    def __init__(self, hef_path: Union[str, Path]):
        from hailo_platform import (  # type: ignore
            HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams,
            InputVStreamParams, OutputVStreamParams, VDevice,
        )
        self._stack = contextlib.ExitStack()
        hef = HEF(str(hef_path))
        self._device = VDevice()
        params = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
        group = self._device.configure(hef, params)[0]
        in_params = InputVStreamParams.make(group, format_type=FormatType.UINT8)
        out_params = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
        info = hef.get_input_vstream_infos()[0]
        self.input_name = info.name
        self.input_hw = (int(info.shape[0]), int(info.shape[1]))
        self.output_name = hef.get_output_vstream_infos()[0].name
        self._pipeline = self._stack.enter_context(InferVStreams(group, in_params, out_params))
        self._stack.enter_context(group.activate(group.create_params()))

    def run(self, batch: np.ndarray) -> Any:
        res = self._pipeline.infer({self.input_name: batch})
        return res[self.output_name][0]

    def close(self) -> None:
        self._stack.close()


class HailoYOLO:
    """Drop-in for ``ultralytics.YOLO`` in ``InferenceService`` (detect only)."""

    def __init__(self, hef_path: Union[str, Path], names: Optional[Dict[int, str]] = None,
                 runner: Any = None, input_hw: Optional[Tuple[int, int]] = None):
        self.runner = runner if runner is not None else _HailoRunner(hef_path)
        self.input_hw = input_hw or getattr(self.runner, "input_hw", (640, 640))
        self.hef_path = str(hef_path)
        # Class names: given, else ``<model>.names.json`` beside the HEF
        # ({"0": "HUMAN"}), else learnt from the number of output classes.
        self.names: Optional[Dict[int, str]] = names or self._names_file(hef_path)

    @staticmethod
    def _names_file(hef_path: Union[str, Path]) -> Optional[Dict[int, str]]:
        p = Path(hef_path).with_suffix(".names.json")
        if not p.exists():
            return None
        import json
        try:
            return {int(k): str(v) for k, v in json.loads(p.read_text()).items()}
        except Exception:
            logger.warning("could not read class names from %s", p)
            return None

    def __call__(self, frame: np.ndarray, conf: float = 0.25, verbose: bool = False,
                 imgsz: Any = None, device: Any = None, **_: Any) -> List[_Result]:
        # imgsz is fixed when the HEF is compiled; a different request is ignored.
        img = frame
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        boxed, r, (px, py) = letterbox(img, self.input_hw)
        rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)     # Ultralytics models expect RGB
        raw = self.runner.run(np.ascontiguousarray(rgb[None]))
        if self.names is None:
            # Unknown names: COCO order puts person at 0; never call a
            # multi-class model "single class" (that would accept every class).
            self.names = {i: ("person" if i == 0 else f"class{i}") for i in range(len(raw))}
        th, tw = self.input_hw
        boxes = []
        for cls_id, score, (x1, y1, x2, y2) in parse_nms_by_class(raw, conf):
            bx1 = min(max((x1 * tw - px) / r, 0.0), w - 1.0)
            by1 = min(max((y1 * th - py) / r, 0.0), h - 1.0)
            bx2 = min(max((x2 * tw - px) / r, 0.0), w - 1.0)
            by2 = min(max((y2 * th - py) / r, 0.0), h - 1.0)
            if bx2 > bx1 and by2 > by1:
                boxes.append(_Box(cls_id, score, (bx1, by1, bx2, by2)))
        return [_Result(boxes, self.names)]

    def close(self) -> None:
        close: Optional[Callable[[], None]] = getattr(self.runner, "close", None)
        if close:
            close()
