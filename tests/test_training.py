import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "training"))

import export_onnx  # noqa: E402
import prepare_dfire as pd  # noqa: E402
import train  # noqa: E402


class TestPrepare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.out = Path(tmp.name) / "원본 D-Fire", Path(tmp.name) / "out"
        for split, n in (("train", 20), ("test", 4)):
            for i in range(n):
                self.add(split, f"{split}{i}", "" if i % 2 else "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.1 0.1\n")

    def add(self, split, name, label):
        for kind, ext, text in (("images", ".jpg", "x"), ("labels", ".txt", label)):
            d = self.src / split / kind
            d.mkdir(parents=True, exist_ok=True)
            (d / (name + ext)).write_text(text)

    def lines(self, split):
        return set((self.out / f"{split}.txt").read_text(encoding="utf-8").split("\n")) - {""}

    def test_makes_disjoint_splits_and_keeps_test_apart(self):
        r = pd.prepare(self.src, self.out, ["smoke", "fire"])
        self.assertEqual([r[s]["images"] for s in ("train", "val", "test")], [18, 2, 4])
        self.assertFalse(self.lines("train") & self.lines("val"))
        self.assertTrue(all("/test/" in p for p in self.lines("test")))
        self.assertEqual(r["train"]["fire_boxes"] + r["val"]["fire_boxes"], 10)
        self.assertIn("  0: smoke\n  1: fire", (self.out / "data.yaml").read_text(encoding="utf-8"))

    def test_uses_given_validation_split(self):
        self.add("val", "v0", "")
        r = pd.prepare(self.src, self.out, ["smoke", "fire"])
        self.assertEqual([r[s]["images"] for s in ("train", "val")], [20, 1])

    def test_bad_or_missing_label_stops(self):
        for bad in ("2 0.5 0.5 0.1 0.1", "0 0.5 1.5 0.1 0.1", "0 0.5", "fire 0 0 0 0"):
            self.add("train", "bad", bad)
            with self.assertRaises(SystemExit, msg=bad):
                pd.prepare(self.src, self.out, ["smoke", "fire"])
        (self.src / "train" / "labels" / "bad.txt").unlink()
        with self.assertRaises(SystemExit):
            pd.prepare(self.src, self.out, ["smoke", "fire"])

    def test_detects_swapped_class_ids(self):
        full = Counter({0: 11865, 1: 14692})
        self.assertIn("일치", pd.check_class_order(full, ["smoke", "fire"]))
        with self.assertRaises(SystemExit):
            pd.check_class_order(full, ["fire", "smoke"])
        self.assertIn("확인 불가", pd.check_class_order(Counter({0: 5, 1: 3}), ["smoke", "fire"]))


class TestTrainAndExport(unittest.TestCase):
    """Ultralytics 대역으로 호출 인자만 확인한다. 실제 학습·변환 결과를 검증하는 시험이 아니다."""

    def setUp(self):
        self.yolo = mock.MagicMock()
        self.tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
        self.tmp.close()
        self.addCleanup(os.unlink, self.tmp.name)
        for ctx in (mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=self.yolo)}),
                    contextlib.redirect_stdout(io.StringIO())):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def test_train_arguments(self):
        self.yolo.return_value.trainer.best = "runs/best.pt"
        self.assertEqual(train.main(["--data", self.tmp.name, "--epochs", "3"]), Path("runs/best.pt"))
        kw = self.yolo.return_value.train.call_args.kwargs
        self.assertEqual((kw["epochs"], kw["imgsz"], kw["data"]), (3, 640, self.tmp.name))

    def test_export_uses_nms_free_output_and_checks_result(self):
        self.yolo.return_value.export.return_value = "best.onnx"
        with mock.patch.object(export_onnx, "OnnxDetector") as det:
            export_onnx.main(["--weights", self.tmp.name])
        kw = self.yolo.return_value.export.call_args.kwargs
        self.assertEqual((kw["format"], kw["nms"], kw["imgsz"]), ("onnx", False, 640))
        det.assert_called_once_with("best.onnx")
        det.return_value.detect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
