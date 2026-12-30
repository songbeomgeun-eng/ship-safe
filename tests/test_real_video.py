"""실제 OpenCV와 onnxruntime으로 mp4 파일부터 경로 안내까지 확인한다. 두 패키지가 없으면 건너뛴다.

영상은 시험 중에 만든 색 화면이고, 모델은 '화면이 붉으면 화재'라고 답하는 시험용 ONNX다.
파일 입출력, 색 순서, 모델 실행 형식을 확인하는 시험이며 화재 검출 성능과는 관계없다."""
import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

try:
    import cv2
    import onnxruntime
except ImportError:
    cv2 = onnxruntime = None

import video_demo  # noqa: E402
from detector import Frame, OnnxDetector, _resize_numpy, letterbox  # noqa: E402
from video_source import video_frames  # noqa: E402


# ---- onnx 패키지 없이 작은 모델을 만들기 위한 최소 protobuf 인코더 ----
def varint(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def field(no, value):
    if isinstance(value, int):
        return varint(no << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(no << 3 | 2) + varint(len(value)) + value


def tensor(name, array, dtype):
    return field(5, b"".join(field(1, d) for d in array.shape) + field(2, dtype) + field(8, name) + field(9, array.tobytes()))


def value_info(name, shape):
    dims = b"".join(field(1, field(1, d)) for d in shape)
    return field(1, name) + field(2, field(1, field(1, 1) + field(2, dims)))


def node(op, inputs, output):
    return field(1, b"".join(field(1, i) for i in inputs) + field(2, output) + field(4, op))


def red_is_fire_model():
    """출력 1×1×6 = [160, 230, 320, 410, 2×(평균 R - 평균 B), 1(fire)]"""
    weight = np.zeros((3, 6), dtype=np.float32)
    weight[0, 4], weight[2, 4] = 2, -2
    bias = np.array([[[160, 230, 320, 410, 0, 1]]], dtype=np.float32)
    graph = (node("GlobalAveragePool", ["images"], "mean") + node("Reshape", ["mean", "shape"], "rgb")
             + node("MatMul", ["rgb", "weight"], "score") + node("Add", ["score", "bias"], "output0")
             + field(2, "red_is_fire") + tensor("shape", np.array([1, 1, 3], dtype=np.int64), 7)
             + tensor("weight", weight, 1) + tensor("bias", bias, 1)
             + field(11, value_info("images", (1, 3, 640, 640))) + field(12, value_info("output0", (1, 1, 6))))
    return (field(1, 8) + field(7, graph) + field(8, field(1, "") + field(2, 13))
            + field(14, field(1, "names") + field(2, "{0: 'smoke', 1: 'fire'}")))


@unittest.skipUnless(cv2 and onnxruntime, "requirements-vision.txt가 설치되지 않음")
class TestRealVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="시연 영상 ")      # 한글·공백 경로도 함께 확인
        d = cls._tmp.name
        cls.model = os.path.join(d, "red.onnx")
        with open(cls.model, "wb") as f:
            f.write(red_is_fire_model())
        cls.cam1, cls.cam2 = os.path.join(d, "cam1.mp4"), os.path.join(d, "cam2.mp4")
        cls.write(cls.cam1, 30, [("gray", 2), ("red", 2), ("gray", 2), ("black", 3), ("gray", 2)])
        cls.write(cls.cam2, 25, [("gray", 11)])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def write(path, fps, scenes):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
        assert w.isOpened(), path
        rng = np.random.default_rng(0)
        for color, seconds in scenes:
            base = {"gray": (128, 128, 128), "red": (30, 30, 210), "black": (0, 0, 0)}[color]     # BGR
            img = np.full((360, 640, 3), base, dtype=np.int16)
            if color != "black":
                img += np.repeat(np.repeat(rng.integers(-30, 31, (18, 32, 1)), 20, 0), 20, 1).astype(np.int16)
            for _ in range(int(fps * seconds)):
                w.write(img.clip(0, 255).astype(np.uint8))
        w.release()

    def test_reads_mp4_at_10fps_in_rgb(self):
        for path in (self.cam1, self.cam2):
            frames = list(video_frames("D3_1_C", path))
            self.assertAlmostEqual(len(frames), 110, delta=1)
            self.assertAlmostEqual(frames[-1].t, 10.9, delta=0.1)
        red = next(f for f in video_frames("D3_1_C", self.cam1) if f.t >= 3).image
        self.assertGreater(red[..., 0].mean(), red[..., 2].mean() + 100)

    def test_resize_matches_with_and_without_opencv(self):
        image = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        diff = letterbox(image)[0][140:500].astype(int) - _resize_numpy(image, 640, 360)
        self.assertLessEqual(np.abs(diff).max(), 1)

    def test_onnx_model_runs(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[..., 0] = 255
        d, = OnnxDetector(self.model).detect(Frame("c", 0, image))
        self.assertEqual(d.label, "fire")
        np.testing.assert_allclose(d.box, (0.25, 0.25, 0.5, 0.75), atol=1e-6)

    def test_command_line_from_files_to_guidance(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            video_demo.main(["--camera", f"D3_1_C={self.cam1}", "--camera", f"D3_3_C={self.cam2}",
                             "--detector", "onnx", "--model", self.model])
        text = out.getvalue()
        self.assertRegex(text, r"(?m)^\s+2\.9s  판정: D3_1_C\(중앙 통로\) 화재 확정")
        self.assertIn("후방 비상 출구로 대피하십시오.", text)
        self.assertIn("Evacuate through the aft emergency exit.", text)
        self.assertIn("미관측: D3_1_C", text)
        self.assertIn("관측 재개: D3_1_C", text)
        self.assertNotIn("화재 해제", text)


if __name__ == "__main__":
    unittest.main()
