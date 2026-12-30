import os
import random
import statistics
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fire_confirm import CONFIRMED, NORMAL, SUSPECT, FireConfirmer  # noqa: E402

FPS = 10


class TestFireConfirm(unittest.TestCase):
    """제안서 2-3: 다중 프레임 화재 판정."""

    def setUp(self):
        self.c = FireConfirmer()
        self.frame = 0

    def feed(self, *results):
        for r in results:
            self.c.update(r, self.frame / FPS)
            self.frame += 1
        return self.c.state

    @property
    def now(self):
        return (self.frame - 1) / FPS

    def confirm(self):
        self.assertEqual(self.feed(*[True] * 10), CONFIRMED)

    def test_thresholds_3_and_10(self):
        self.assertEqual(self.feed(True, True), NORMAL)
        self.assertEqual(self.feed(True), SUSPECT)
        self.assertEqual(self.feed(*[True] * 6), SUSPECT)       # 9회
        self.assertEqual(self.feed(True), CONFIRMED)            # 10회

    def test_counts_do_not_need_to_be_consecutive(self):
        self.assertEqual(self.feed(*[True, True, False] * 5), CONFIRMED)    # 15프레임 중 10회

    def test_old_frames_leave_the_window(self):
        self.feed(True, True, True)
        self.assertEqual(self.feed(*[False] * 12), SUSPECT)     # 아직 15프레임 안
        self.assertEqual(self.feed(False), NORMAL)              # 첫 검출이 창 밖으로 나감

    def test_confirmed_never_clears_by_itself(self):
        self.confirm()
        self.assertEqual(self.feed(*[False] * FPS * 120), CONFIRMED)

    def test_acknowledge_before_30s_is_rejected(self):
        self.confirm()
        self.feed(*[False] * FPS * 30)                          # 첫 미검출부터 29.9초
        self.assertFalse(self.c.acknowledge(self.now))
        self.feed(False)                                        # 30.0초
        self.assertTrue(self.c.acknowledge(self.now))
        self.assertEqual(self.c.state, NORMAL)

    def test_redetection_restarts_30s(self):
        self.confirm()
        self.feed(*[False] * FPS * 29, True, *[False] * FPS * 29)
        self.assertFalse(self.c.acknowledge(self.now))

    def test_blocked_camera_is_not_counted_as_clear(self):
        self.confirm()
        self.feed(*[False] * FPS * 20, *[None] * FPS * 20)
        self.assertFalse(self.c.observed)
        self.assertFalse(self.c.acknowledge(self.now))
        self.feed(*[False] * FPS * 20)                          # 합치면 40초지만 이어지지 않았다
        self.assertFalse(self.c.acknowledge(self.now))
        self.assertEqual(self.c.state, CONFIRMED)

    def test_acknowledge_rejected_after_video_stops(self):
        self.confirm()
        self.feed(*[False] * FPS * 40)
        self.assertFalse(self.c.acknowledge(self.now + 5))      # 5초째 영상이 없다

    def test_brief_dropout_keeps_counting(self):
        self.feed(*[True] * 5, None, *[True] * 5)
        self.assertEqual(self.c.state, CONFIRMED)

    def test_reconfirms_after_release(self):
        self.confirm()
        self.feed(*[False] * (FPS * 30 + 1))
        self.assertTrue(self.c.acknowledge(self.now))
        self.assertEqual(self.feed(*[True] * 9), SUSPECT)
        self.assertEqual(self.feed(True), CONFIRMED)

    def test_median_confirm_time_matches_proposal(self):
        """제안서 표(수치 계산): 검출률 70%면 중앙값 1.4초, 80%면 1.2초."""
        rng = random.Random(2027)
        for rate, expected in ((0.7, 1.4), (0.8, 1.2)):
            times = []
            for _ in range(4000):
                c, n = FireConfirmer(), 0
                while c.update(rng.random() < rate, n / FPS) != CONFIRMED:
                    n += 1
                times.append((n + 1) / FPS)
            self.assertAlmostEqual(statistics.median(times), expected, places=6)


if __name__ == "__main__":
    unittest.main()
