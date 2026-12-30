"""실제 서버를 띄워 웹 지도용 API를 확인한다. FastAPI가 없으면 건너뛴다."""
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

try:
    import uvicorn
    from websockets.sync.client import connect
    import main
except ImportError:
    uvicorn = main = None

from detector import FIRE, ScriptedDetector  # noqa: E402
from live_demo import LiveDemo, display_status, json_safe  # noqa: E402
from video_demo import DemoSetup  # noqa: E402
from video_source import simulated_frames  # noqa: E402

BOX = [0.4, 0.4, 0.6, 0.6]


def strict_json(text):
    """브라우저의 JSON.parse처럼 Infinity와 NaN을 거부한다."""
    def reject(c):
        raise ValueError(f"JSON에 없는 값: {c}")
    return json.loads(text, parse_constant=reject)


class TestPayload(unittest.TestCase):
    def test_infinity_becomes_null(self):
        self.assertEqual(json_safe({"a": [float("inf"), 1.5], "b": (float("nan"),)}), {"a": [None, 1.5], "b": [None]})

    def test_display_status_is_never_safer_than_it_should_be(self):
        self.assertEqual(display_status("LOW", 0, "unknown"), "UNKNOWN")        # 관측 없음 ≠ 안전
        self.assertEqual(display_status("LOW", 0, "observed"), "LOW")
        self.assertEqual(display_status("LOW", 60, "observed"), "HIGH")         # 짙은 연기를 안전으로 칠하지 않는다
        self.assertEqual(display_status("FIRE", 0, "observed"), "FIRE")


@unittest.skipUnless(main, "requirements.txt가 설치되지 않음")
class TestLiveServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=0, log_level="critical"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        while not cls.server.started:
            time.sleep(0.02)
        cls.host = "127.0.0.1:%d" % cls.server.servers[0].sockets[0].getsockname()[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(10)

    def setUp(self):
        self.addCleanup(setattr, main, "live", None)

    def use_demo(self, make_sources=None, events=None, duration=60):
        cams = ["D3_1_C"]
        make = make_sources or (lambda: {c: simulated_frames(c, duration) for c in cams})
        events = events if events is not None else [{"from": 0, "to": 1.5, "label": FIRE, "box": BOX}]
        main.live = LiveDemo(DemoSetup(cams, make, ScriptedDetector({"D3_1_C": events}), "D3_2_C", [], True),
                             main.publish_live)
        self.addCleanup(main.live.stop)

    def request(self, path, body=None, content_type="application/json"):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://{self.host}{path}", data, {"Content-Type": content_type})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def wait_for(self, ws, condition, timeout=8):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            d = strict_json(ws.recv(timeout=timeout))
            if condition(d):
                return d
        self.fail("기다리던 상태가 오지 않음")

    def test_existing_api_returns_valid_json(self):
        """화재가 없을 때 거리값이 무한대라 500 오류가 나던 문제의 재발 방지."""
        self.request("/api/reset", {})
        for path, body in (("/api/state", None), ("/api/risk", None), ("/api/fire", {"nodeId": "D3_1_P"}),
                           ("/api/state", None), ("/api/demo/run", {}), ("/api/reset", {})):
            status, text = self.request(path, body)
            self.assertEqual(status, 200, path)
            strict_json(text)

    def test_serves_map_and_reports_when_not_in_demo_mode(self):
        status, html = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("SHIP-SAFE", html)
        with connect(f"ws://{self.host}/ws/live") as ws:
            self.assertFalse(strict_json(ws.recv())["available"])
        self.assertEqual(self.request("/api/live/start", {})[0], 409)

    def test_fire_reaches_the_map_and_early_release_is_refused(self):
        self.use_demo()
        with connect(f"ws://{self.host}/ws/live") as ws:
            self.assertFalse(strict_json(ws.recv())["running"])
            self.assertEqual(self.request("/api/live/start", {})[0], 200)
            d = self.wait_for(ws, lambda d: d["snapshot"] and d["snapshot"]["fires"])
            self.assertEqual(d["snapshot"]["risk"]["D3_1_C"]["status"], "FIRE")
            self.assertNotIn("D3_1_C", d["snapshot"]["route"]["path"])
            self.assertIn("화재 발생", d["guidance"]["ko"])
            self.assertIn("Fire on", d["guidance"]["en"])

            self.request("/api/live/ack", {"nodeId": "D3_1_C"})
            d = self.wait_for(ws, lambda d: any("해제 거부" in x["text"] for x in d["log"]))
            self.assertEqual(d["snapshot"]["fires"], ["D3_1_C"])

            self.request("/api/live/position", {"nodeId": "D4_1_C"})
            d = self.wait_for(ws, lambda d: d["position"] == "D4_1_C")
            self.assertEqual(d["snapshot"]["route"]["path"][0], "D4_1_C")

            self.request("/api/live/stop", {})
            d = self.wait_for(ws, lambda d: not d["running"])
            self.assertEqual((d["snapshot"], d["position"]), (None, "D3_2_C"))

    def test_late_browser_gets_current_state(self):
        self.use_demo()
        self.request("/api/live/start", {})
        time.sleep(1.5)
        with connect(f"ws://{self.host}/ws/live") as ws:
            self.assertEqual(strict_json(ws.recv())["snapshot"]["fires"], ["D3_1_C"])

    def test_invalid_requests(self):
        self.use_demo()
        self.assertEqual(self.request("/api/live/ack", {"nodeId": "D3_1_C"})[0], 409)       # 실행 전
        self.assertEqual(self.request("/api/live/position", {"nodeId": "없는구역"})[0], 422)
        self.request("/api/live/start", {})
        self.assertEqual(self.request("/api/live/ack", {"nodeId": "D1_1_C"})[0], 422)       # 카메라 없는 구역
        # 다른 웹사이트가 미리 허락받지 않고 보낼 수 있는 형식은 거부해야 한다
        self.assertEqual(self.request("/api/live/stop", {}, "text/plain")[0], 422)
        self.assertTrue(main.live.running)

    def test_frames_with_boxes_are_served_without_caching(self):
        self.assertEqual(self.request("/api/live/frames")[0], 409)          # 시연 모드가 아닐 때
        self.use_demo()
        self.request("/api/live/start", {})
        time.sleep(0.5)
        with urllib.request.urlopen(f"http://{self.host}/api/live/frames", timeout=10) as r:
            self.assertEqual(r.headers["Cache-Control"], "no-store")
            self.assertIsNone(r.headers["Access-Control-Allow-Origin"])     # 다른 웹사이트는 영상을 읽지 못한다
            (cam,) = strict_json(r.read().decode())
        self.assertTrue(cam["image"].startswith("data:image/"))
        self.assertEqual(cam["boxes"], [{"label": FIRE, "box": BOX, "confidence": None}])

    def test_video_error_is_shown_not_swallowed(self):
        def broken():
            raise FileNotFoundError("영상을 열 수 없습니다: cam1.mp4")
        self.use_demo(make_sources=broken)
        with connect(f"ws://{self.host}/ws/live") as ws:
            self.request("/api/live/start", {})
            d = self.wait_for(ws, lambda d: d["error"])
        self.assertIn("cam1.mp4", d["error"])
        self.assertFalse(d["running"])


if __name__ == "__main__":
    unittest.main()
