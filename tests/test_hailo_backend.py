"""Hailo backend without hardware: a fake runner returns Hailo-format NMS
output; check letterbox geometry, box mapping, filtering and that the
existing InferenceService.infer works on top unchanged."""
import json

import numpy as np
import pytest

from app.services.hailo_backend import HailoYOLO, letterbox, parse_nms_by_class


class FakeRunner:
    """Returns fixed detections given in ORIGINAL frame pixels, converted to
    what the HEF would output: per class [ymin, xmin, ymax, xmax, score],
    normalised to the letterboxed network input."""

    def __init__(self, frame_hw, input_hw, dets_by_class):
        self.input_hw = input_hw
        h, w = frame_hw
        th, tw = input_hw
        r = min(th / h, tw / w)
        px, py = (tw - round(w * r)) // 2, (th - round(h * r)) // 2
        self.raw = []
        for dets in dets_by_class:
            rows = [[(y1 * r + py) / th, (x1 * r + px) / tw, (y2 * r + py) / th,
                     (x2 * r + px) / tw, s] for x1, y1, x2, y2, s in dets]
            self.raw.append(np.array(rows, np.float32).reshape(-1, 5))
        self.seen = None

    def run(self, batch):
        self.seen = batch
        return self.raw


def test_letterbox_matches_ultralytics_geometry():
    img = np.zeros((480, 640, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    assert r == pytest.approx(1.0) and (px, py) == (0, 80)
    out, r, (px, py) = letterbox(np.zeros((576, 720, 3), np.uint8), (1280, 1280))
    assert r == pytest.approx(1280 / 720) and px == 0 and py == (1280 - 1024) // 2


def test_parse_filters_by_confidence_and_keeps_class():
    raw = [np.array([[0.1, 0.2, 0.3, 0.4, 0.9], [0.1, 0.2, 0.3, 0.4, 0.1]], np.float32),
           np.zeros((0, 5), np.float32),
           np.array([[0.5, 0.5, 0.6, 0.6, 0.7]], np.float32)]
    out = parse_nms_by_class(raw, 0.25)
    assert [(c, round(s, 2)) for c, s, _ in out] == [(0, 0.9), (2, 0.7)]
    assert out[0][2] == pytest.approx((0.2, 0.1, 0.4, 0.3))     # back to x1,y1,x2,y2


@pytest.mark.parametrize("frame_hw,input_hw", [((480, 640), (640, 640)),
                                               ((576, 720), (1280, 1280)),
                                               ((480, 640), (640, 480))])
def test_boxes_map_back_to_frame_pixels(frame_hw, input_hw):
    dets = [(100, 200, 130, 280, 0.8), (500, 50, 540, 120, 0.6)]
    runner = FakeRunner(frame_hw, input_hw, [dets])
    model = HailoYOLO("x.hef", names={0: "HUMAN"}, runner=runner)
    res = model(np.zeros(frame_hw + (3,), np.uint8), conf=0.25)[0]
    got = sorted(tuple(np.round(b.xyxy[0].cpu().numpy(), 1)) for b in res.boxes)
    assert got == pytest.approx(sorted(tuple(map(float, d[:4])) for d in dets), abs=0.6)
    assert runner.seen.shape == (1,) + input_hw + (3,) and runner.seen.dtype == np.uint8


def test_grayscale_frames_are_accepted():
    runner = FakeRunner((480, 640), (640, 640), [[(10, 10, 20, 40, 0.9)]])
    res = HailoYOLO("x.hef", names={0: "HUMAN"}, runner=runner)(np.zeros((480, 640), np.uint8))
    assert len(res[0].boxes) == 1


def test_inference_service_infer_runs_on_hailo_model():
    from app.services.inference import InferenceService

    svc = InferenceService()
    runner = FakeRunner((480, 640), (640, 640), [[(100, 200, 130, 280, 0.8),
                                                   (300, 200, 330, 280, 0.2)]])
    svc.model = HailoYOLO("x.hef", names={0: "HUMAN"}, runner=runner)
    dets = svc.infer(np.zeros((480, 640, 3), np.uint8), confidence_threshold=0.4,
                     inference_resolution=(1280, 1280))
    assert len(dets) == 1
    assert dets[0]["bbox"] == pytest.approx([100, 200, 130, 280], abs=1)
    assert dets[0]["confidence"] == pytest.approx(0.8, abs=1e-4)


def test_multiclass_hef_without_names_only_counts_class_zero_as_person():
    from app.services.inference import InferenceService

    svc = InferenceService()
    runner = FakeRunner((480, 640), (640, 640), [[(100, 200, 130, 280, 0.8)],
                                                  [(300, 200, 360, 240, 0.9)]])   # class 1: car
    svc.model = HailoYOLO("missing.hef", runner=runner)
    dets = svc.infer(np.zeros((480, 640, 3), np.uint8), confidence_threshold=0.4)
    assert len(dets) == 1 and dets[0]["class_id"] == 0


def test_names_are_read_from_a_file_beside_the_hef(tmp_path):
    hef = tmp_path / "yolov8s-thermal.hef"
    (tmp_path / "yolov8s-thermal.names.json").write_text(json.dumps({"0": "HUMAN"}))
    runner = FakeRunner((480, 640), (640, 640), [[]])
    assert HailoYOLO(hef, runner=runner).names == {0: "HUMAN"}


def test_auto_backend_prefers_hailo_only_when_hef_and_runtime_exist(tmp_path, monkeypatch):
    import app.services.inference as inf

    svc = inf.InferenceService()
    hef = tmp_path / "m.hef"
    monkeypatch.setattr(svc, "_get_openvino_devices", lambda: [])
    monkeypatch.setattr(inf, "hailo_available", lambda: True)
    assert svc._resolve_auto_backend(tmp_path / "m.engine", tmp_path / "m.onnx", hef) == "cpu"
    hef.write_bytes(b"x")
    assert svc._resolve_auto_backend(tmp_path / "m.engine", tmp_path / "m.onnx", hef) == "hailo"
    monkeypatch.setattr(inf, "hailo_available", lambda: False)
    assert svc._resolve_auto_backend(tmp_path / "m.engine", tmp_path / "m.onnx", hef) == "cpu"
