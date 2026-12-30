"""잔류 인원, 성능 지표, 입력 영상 표시 (서버 없이 확인)."""
import argparse
import base64
import os
import struct
import sys
import unittest
import zlib
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import frame_image  # noqa: E402
from detector import FIRE, SMOKE, Detection, Detector, Frame, ScriptedDetector  # noqa: E402
from live_demo import LiveDemo  # noqa: E402
from occupancy import OccupancyTracker, ScriptedPeopleCounter, ZoneCount  # noqa: E402
from performance import APPEARANCE, FIRST_DETECTION, PerformanceMeter  # noqa: E402
from video_demo import DemoSetup, add_arguments, prepare  # noqa: E402
from video_source import simulated_frames  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPT = os.path.join(ROOT, "data", "demo_detections.json")
CAM = "D3_1_C"
BOX = (0.4, 0.4, 0.6, 0.6)
NOISE = np.random.default_rng(1).integers(0, 256, (36, 64, 3), dtype=np.uint8)
HIT = [Detection(FIRE, 0.9, BOX)]


def setup_from(*argv):
    p = argparse.ArgumentParser()
    add_arguments(p)
    with mock.patch("builtins.print"):
        return prepare(p, p.parse_args(argv))


class TestOccupancy(unittest.TestCase):
    def test_scripted_count_holds_until_next_entry(self):
        c = ScriptedPeopleCounter({CAM: [{"from": 5, "count": 0}, {"from": 1, "count": 3}]})
        self.assertEqual([c.count(Frame(CAM, t)) for t in (0, 1, 4.9, 5)], [None, 3, 3, 0])
        self.assertIsNone(c.count(Frame("D3_3_C", 9)))          # 시간표에 없는 구역은 0명이 아니라 모름
        self.assertTrue(c.simulated)

    def test_last_count_is_kept_with_its_time(self):
        tracker = OccupancyTracker(ScriptedPeopleCounter({CAM: [{"from": 0, "count": 2}]}))
        tracker.update(Frame(CAM, 3.0))
        tracker.update(Frame("D3_3_C", 4.0))
        self.assertEqual(tracker.zones, {CAM: ZoneCount(2, 3.0)})

    def test_people_only_come_from_script(self):
        self.assertEqual(set(setup_from("--script", SCRIPT).people.schedule), {CAM, "D3_3_C"})
        with mock.patch("video_demo.OnnxDetector"):
            real = setup_from("--camera", f"{CAM}=a.mp4", "--detector", "onnx", "--model", "m.onnx")
        self.assertIsNone(real.people)                          # 실제 모델 옆에 모의 인원을 섞지 않는다
        self.assertFalse(real.simulated_video)


class TestPerformance(unittest.TestCase):
    def meter(self, **kw):
        self.now = 100.0
        return PerformanceMeter(clock=lambda: self.now, **kw)

    def feed(self, m, n, interval=0.1, start=0.0, delay=0.0, detections=(), seconds=0.02, image=NOISE):
        for i in range(n):
            t = start + i * interval
            self.now = 100.0 + t + delay
            m.frame_done(Frame(CAM, t, image), detections, seconds)

    def test_nothing_is_reported_before_it_is_measured(self):
        m = self.meter()
        self.assertEqual(m.summary(), {"fps": {}, "frameMs": None, "latencies": []})
        self.feed(m, 5)                                         # 0.4초 분량
        self.assertEqual(m.summary()["fps"], {CAM: None})

    def test_fps_uses_wall_clock_of_last_five_seconds(self):
        m = self.meter()
        self.feed(m, 31, interval=0.1)
        self.assertAlmostEqual(m.summary()["fps"][CAM], 10.0)
        self.feed(m, 40, interval=0.25, start=3.25)             # 느려지면 느려진 값이 나와야 한다
        self.assertAlmostEqual(m.summary()["fps"][CAM], 4.0)
        self.assertAlmostEqual(m.summary()["frameMs"], 20.0)

    def test_frames_without_image_do_not_lower_the_average_time(self):
        m = self.meter()
        self.feed(m, 5)
        self.feed(m, 5, start=0.5, seconds=0.0, image=None)
        self.assertAlmostEqual(m.summary()["frameMs"], 20.0)

    def test_latency_counts_from_appearance_and_includes_backlog(self):
        m = self.meter(fire_at={CAM: 2.0})
        self.feed(m, 23)                                        # 2.2초까지 미검출
        self.feed(m, 10, start=2.3, delay=0.5, detections=HIT)  # 처리가 0.5초 밀린 채 3.2초에 확정
        m.guidance_issued([CAM])
        m.guidance_issued([CAM])                                # 같은 화재의 경로 변경 안내는 다시 세지 않는다
        (one,) = m.latencies
        self.assertEqual((one["camera"], one["basis"]), (CAM, APPEARANCE))
        self.assertAlmostEqual(one["seconds"], 3.2 + 0.5 - 2.0)

    def test_unknown_appearance_is_labelled_as_first_detection(self):
        m = self.meter()
        self.feed(m, 10, detections=HIT)
        m.guidance_issued([CAM])
        self.assertEqual(m.latencies[0]["basis"], FIRST_DETECTION)
        self.assertAlmostEqual(m.latencies[0]["seconds"], 0.9)

    def test_alarm_before_appearance_and_second_fire_do_not_use_it(self):
        m = self.meter(fire_at={CAM: 50.0})
        self.feed(m, 10, detections=HIT)                        # 출현 전 확정은 오경보다. 음수 지연을 만들지 않는다
        m.guidance_issued([CAM])
        m.guidance_issued([])                                   # 해제
        self.feed(m, 10, start=60, detections=HIT)
        m.guidance_issued([CAM])
        self.assertEqual([x["basis"] for x in m.latencies], [FIRST_DETECTION] * 2)
        self.assertAlmostEqual(m.latencies[1]["seconds"], 0.9)

    def test_fire_at_option(self):
        self.assertEqual(setup_from("--script", SCRIPT).fire_at, {CAM: 8.0})
        self.assertEqual(setup_from("--script", SCRIPT, "--fire-at", f"{CAM}@7.5").fire_at, {CAM: 7.5})
        for bad in ("D1_1_C@3", f"{CAM}@곧"):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                setup_from("--script", SCRIPT, "--fire-at", bad)


class TestFrames(unittest.TestCase):
    def test_png_without_opencv_keeps_every_pixel(self):
        with mock.patch.object(frame_image, "cv2", None):
            head, data = frame_image.data_url(NOISE).split(",")
        self.assertEqual(head, "data:image/png;base64")
        raw = base64.b64decode(data)
        self.assertEqual(struct.unpack(">II", raw[16:24]), (64, 36))
        size = struct.unpack(">I", raw[33:37])[0]
        rows = np.frombuffer(zlib.decompress(raw[41:41 + size]), np.uint8).reshape(36, 1 + 64 * 3)
        self.assertTrue((rows[:, 1:].reshape(NOISE.shape) == NOISE).all())

    @unittest.skipUnless(frame_image.cv2, "OpenCV가 설치되지 않음")
    def test_jpeg_is_shrunk_and_keeps_colour(self):
        red = np.zeros((720, 1280, 3), np.uint8)
        red[..., 0] = 200
        data = base64.b64decode(frame_image.data_url(red).split(",")[1])
        bgr = frame_image.cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        self.assertEqual(bgr.shape, (270, 480, 3))
        self.assertGreater(bgr[..., 2].mean(), 180)             # 빨강과 파랑이 뒤바뀌지 않아야 한다
        self.assertLess(bgr[..., 0].mean(), 20)

    def demo(self, simulated):
        d = LiveDemo(DemoSetup([CAM, "D3_3_C"], dict, ScriptedDetector({}), "D3_2_C", [], simulated))
        d._frames = {CAM: (Frame(CAM, 1.5, NOISE), [Detection(SMOKE, 0.7, BOX)])}
        return d.frames()

    def test_boxes_travel_with_their_frame(self):
        seen, waiting = self.demo(simulated=False)
        self.assertEqual((seen["t"], seen["boxes"]), (1.5, [{"label": SMOKE, "box": BOX, "confidence": 0.7}]))
        self.assertEqual(waiting, {"camera": "D3_3_C", "t": None, "image": None, "boxes": []})

    def test_scripted_confidence_is_not_shown_as_a_measurement(self):
        self.assertIsNone(self.demo(simulated=True)[0]["boxes"][0]["confidence"])


class TestLiveDemoDashboard(unittest.TestCase):
    def run_demo(self, setup):
        demo = LiveDemo(setup)
        self.addCleanup(demo.stop)
        demo.start()
        demo._thread.join(15)
        self.assertIsNone(demo.payload["error"])
        return demo

    def test_people_latency_and_frames_in_payload(self):
        events = {CAM: [{"from": 0.5, "to": 2.5, "label": FIRE, "box": BOX}]}
        demo = self.run_demo(DemoSetup(
            [CAM, "D3_3_C"],
            lambda: {CAM: simulated_frames(CAM, 3), "D3_3_C": simulated_frames("D3_3_C", 3, [(1.0, 3.0)])},
            ScriptedDetector(events), "D3_2_C", [], True, simulated_video=True,
            people=ScriptedPeopleCounter({CAM: [{"from": 0, "count": 2}],
                                          "D3_3_C": [{"from": 0, "count": 4}, {"from": 1.5, "count": 0}]}),
            fire_at={CAM: 0.5}))
        p = demo.payload
        self.assertTrue(p["peopleSimulated"])
        self.assertEqual(p["people"][CAM]["count"], 2)
        hidden = p["people"]["D3_3_C"]                          # 가려진 뒤의 변화는 알 수 없다
        self.assertEqual((hidden["count"], hidden["at"], hidden["current"]), (4, 0.9, False))
        (latency,) = p["performance"]["latencies"]
        self.assertEqual(latency["basis"], APPEARANCE)
        # 10번째 검출 프레임은 출현 0.9초 뒤에 온다. 그보다 빠른 값이 나오면 잘못 잰 것이다.
        self.assertGreaterEqual(latency["seconds"], 0.89)
        seen, hidden = demo.frames()
        self.assertTrue(seen["image"].startswith("data:image/"))
        self.assertIsNone(hidden["image"])
        demo.stop()
        self.assertEqual([f["image"] for f in demo.frames()], [None, None])
        self.assertIsNone(demo.payload["performance"])

    def test_slow_detector_shows_in_every_metric(self):
        class Slow(Detector):
            def detect(self, frame):
                import time
                time.sleep(0.2)                                 # 초당 5장밖에 처리하지 못하는 검출기
                return HIT
        demo = self.run_demo(DemoSetup([CAM], lambda: {CAM: simulated_frames(CAM, 2)}, Slow(), "D3_2_C", [], False))
        m = demo.payload["performance"]
        self.assertLess(m["fps"][CAM], 5.1)
        self.assertGreater(m["frameMs"], 190)
        self.assertGreater(m["latencies"][0]["seconds"], 1.9)   # 10장 × 0.2초
        self.assertIsNone(demo.payload["people"])


if __name__ == "__main__":
    unittest.main()
