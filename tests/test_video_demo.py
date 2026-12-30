import json
import os
import sys
import types
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))

from camera_monitor import CameraMonitor, is_blocked, smoke_area  # noqa: E402
from detector import (  # noqa: E402
    DeepxDetector, Detection, Detector, Frame, OnnxDetector, ScriptedDetector, decode_rows, letterbox)
from ship_layout import ShipGraph  # noqa: E402
from video_demo import run  # noqa: E402
from video_source import simulated_frames, video_frames  # noqa: E402

NOISE = np.random.default_rng(1).integers(0, 256, (36, 64, 3), dtype=np.uint8)
FIRE_BOX = Detection("fire", 0.9, (0.4, 0.4, 0.6, 0.6))


class FakeCapture:
    """cv2.VideoCapture 대역. i번째 프레임의 모든 픽셀을 BGR (i, 0, 255)로 둔다."""

    def __init__(self, fps, count, opened=True):
        self.fps, self.count, self.opened, self.i, self.released = fps, count, opened, -1, False

    def isOpened(self): return self.opened
    def get(self, prop): return self.fps
    def release(self): self.released = True

    def grab(self):
        self.i += 1
        return self.i < self.count

    def retrieve(self):
        img = np.zeros((4, 6, 3), dtype=np.uint8)
        img[..., 0], img[..., 2] = self.i, 255
        return True, img


class FakeOnnxSession:
    """onnxruntime.InferenceSession 대역."""

    def __init__(self, rows, names="{0: 'smoke', 1: 'fire'}"):
        self.rows, self.names, self.received = rows, names, None

    def get_inputs(self): return [types.SimpleNamespace(name="images")]
    def get_modelmeta(self): return types.SimpleNamespace(custom_metadata_map={"names": self.names})

    def run(self, _, feed):
        self.received = feed["images"]
        return [np.array([self.rows], dtype=np.float32)]


class TestVideoSource(unittest.TestCase):
    def test_30fps_is_sampled_to_10fps_rgb(self):
        cap = FakeCapture(30, 90)
        frames = list(video_frames("D3_1_C", "x.mp4", cap))
        self.assertEqual(len(frames), 30)
        self.assertEqual([f.image[0, 0, 2] for f in frames[:4]], [0, 3, 6, 9])
        self.assertEqual(frames[0].image[0, 0, 0], 255)     # BGR → RGB
        self.assertAlmostEqual(frames[10].t, 1.0)
        self.assertTrue(cap.released)

    def test_uneven_fps_keeps_average_rate(self):
        self.assertAlmostEqual(len(list(video_frames("a", "x", FakeCapture(25, 250)))), 100, delta=1)

    def test_missing_video_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            list(video_frames("D3_1_C", "none.mp4", FakeCapture(30, 0, opened=False)))


class TestDetectors(unittest.TestCase):
    def test_letterbox_keeps_ratio(self):
        out, scale, left, upper = letterbox(np.full((360, 640, 3), 200, dtype=np.uint8))
        self.assertEqual(out.shape, (640, 640, 3))
        self.assertEqual((scale, left, upper), (1.0, 0, 140))
        self.assertEqual((out[0, 0, 0], out[320, 320, 0]), (114, 200))

    def test_onnx_detector_restores_original_coordinates(self):
        # 1280×720 화면은 0.5배로 줄고 위아래 여백이 140픽셀씩 생긴다
        session = FakeOnnxSession([[160, 230, 320, 410, 0.9, 1], [0, 140, 640, 500, 0.8, 0], [0, 0, 9, 9, 0.1, 1]])
        found = OnnxDetector("m.onnx", session).detect(Frame("c", 0, np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertEqual([d.label for d in found], ["fire", "smoke"])      # 신뢰도 0.1은 제외
        np.testing.assert_allclose(found[0].box, (0.25, 0.25, 0.5, 0.75), atol=1e-6)
        np.testing.assert_allclose(found[1].box, (0, 0, 1, 1), atol=1e-6)
        self.assertEqual(session.received.shape, (1, 3, 640, 640))
        self.assertEqual(session.received.dtype, np.float32)
        self.assertLessEqual(session.received.max(), 1.0)

    def test_wrong_model_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_rows(np.zeros((1, 6, 8400)), ["smoke", "fire"], (4, 4), 1, 0, 0)
        with self.assertRaises(ValueError):
            OnnxDetector("m.onnx", FakeOnnxSession([], names="{0: 'person'}"))

    def test_deepx_detector_uses_bgr_and_normalized_boxes(self):
        seen = {}

        def model(img, **kw):
            seen["pixel"] = img[0, 0].tolist()
            boxes = types.SimpleNamespace(xyxyn=np.array([[.1, .2, .3, .4]]), conf=np.array([.7]), cls=np.array([1.]))
            return [types.SimpleNamespace(names={0: "smoke", 1: "fire"}, boxes=boxes)]
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[..., 0] = 255
        found = DeepxDetector("m", model).detect(Frame("c", 0, image))
        self.assertEqual(seen["pixel"], [0, 0, 255])
        self.assertEqual((found[0].label, found[0].box), ("fire", (.1, .2, .3, .4)))


class TestCameraMonitor(unittest.TestCase):
    def setUp(self):
        self.m = CameraMonitor(ShipGraph(), ["D3_1_C", "D3_3_C"], "D3_2_C")

    def feed(self, camera, detections, n, start=0.0, image=NOISE):
        for i in range(n):
            self.m.update(Frame(camera, start + i / 10, image), detections)

    def test_overlapping_smoke_is_counted_once(self):
        boxes = [Detection("smoke", 1, (0, 0, 0.5, 1)), Detection("smoke", 1, (0.25, 0, 0.75, 1)), FIRE_BOX]
        self.assertAlmostEqual(smoke_area(boxes), 0.75)

    def test_covered_camera(self):
        self.assertTrue(is_blocked(np.zeros((9, 9, 3), dtype=np.uint8)))
        self.assertTrue(is_blocked(None))
        self.assertFalse(is_blocked(NOISE))

    def test_suspect_raises_cost_and_confirmed_blocks(self):
        self.feed("D3_1_C", [FIRE_BOX], 3)
        snap = self.m.evaluate()
        self.assertEqual((snap.states["D3_1_C"], snap.fires), ("SUSPECT", []))
        self.assertEqual(snap.risk["D3_1_C"].smoke, 30.0)
        self.feed("D3_1_C", [FIRE_BOX], 7, start=0.3)
        snap = self.m.evaluate()
        self.assertEqual(snap.fires, ["D3_1_C"])
        self.assertEqual(snap.risk["D3_1_C"].status, "FIRE")
        self.assertNotIn("D3_1_C", snap.route.path)

    def test_smoke_alone_never_confirms_fire(self):
        self.feed("D3_1_C", [Detection("smoke", 0.9, (0, 0, 1, 0.5))], 50)
        snap = self.m.evaluate()
        self.assertEqual((snap.states["D3_1_C"], snap.fires), ("NORMAL", []))
        self.assertEqual(snap.risk["D3_1_C"].smoke, 50.0)

    def test_covered_camera_becomes_estimated_and_fire_stays(self):
        self.feed("D3_1_C", [FIRE_BOX], 10)
        self.feed("D3_3_C", [Detection("smoke", 0.9, (0, 0, 1, 0.5))], 10)
        self.feed("D3_1_C", [], 30, start=1.0, image=None)
        self.feed("D3_3_C", [], 30, start=1.0, image=np.zeros((9, 9, 3), dtype=np.uint8))
        snap = self.m.evaluate()
        self.assertEqual(sorted(snap.unobserved), ["D3_1_C", "D3_3_C"])
        self.assertEqual(snap.states["D3_1_C"], "CONFIRMED")
        self.assertNotIn("D3_1_C", snap.route.path)
        self.assertNotEqual(snap.smoke_source["D3_3_C"], "observed")

    def test_unknown_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            CameraMonitor(ShipGraph(), ["D9_9_C"], "D3_2_C")


class TestDemoRun(unittest.TestCase):
    def test_bundled_script_end_to_end(self):
        with open(os.path.join(ROOT, "data", "demo_detections.json"), encoding="utf-8") as f:
            script = json.load(f)
        cams = script["cameras"]
        monitor = CameraMonitor(ShipGraph(), list(cams), "D3_2_C")
        sources = {c: simulated_frames(c, script["duration"], v.get("blocked", [])) for c, v in cams.items()}
        detector = ScriptedDetector({c: v["events"] for c, v in cams.items()})
        history = list(run(monitor, sources, detector, [(a["camera"], a["at"]) for a in script["acks"]]))
        log = [(t, note) for t, notes, _ in history for note in notes]

        confirmed = [t for t, n in log if "화재 확정" in n]
        self.assertEqual(len(confirmed), 1)                         # 3초의 0.5초짜리 오탐은 확정되지 않는다
        self.assertAlmostEqual(confirmed[0], 8.9)                   # 8.0초부터 10번째 프레임
        for t, _, snap in history:
            if snap.fires:
                self.assertNotIn("D3_1_C", snap.route.path)
        text = [n for _, n in log]
        self.assertTrue(any("해제 거부" in n for n in text))        # 30초 시점
        self.assertTrue(any("화재 해제" in n for n in text))        # 50초 시점
        self.assertIn("미관측: D3_3_C (주변 값으로 추정)", text)
        self.assertEqual(text.count("관측 재개: D3_3_C"), 1)

    def test_detector_is_replaceable(self):
        class AlwaysFire(Detector):
            def detect(self, frame):
                return [FIRE_BOX]
        monitor = CameraMonitor(ShipGraph(), ["D4_1_P"], "D3_2_C")
        *_, (_, _, last) = run(monitor, {"D4_1_P": simulated_frames("D4_1_P", 2)}, AlwaysFire())
        self.assertEqual(last.fires, ["D4_1_P"])


if __name__ == "__main__":
    unittest.main()
