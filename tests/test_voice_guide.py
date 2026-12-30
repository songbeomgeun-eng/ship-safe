import io
import os
import re
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from route_engine import RouteResult, evaluate_pipeline  # noqa: E402
from ship_layout import ShipGraph  # noqa: E402
from voice_guide import LANGUAGES, PHRASES, Announcer, VoicePlayer, build_guidance, render_text, spoken_keys  # noqa: E402

UP = ["D3_2_C", "D3_1_C", "D2_1_C", "D1_1_C", "D1_0_C", "EXIT_FWD"]


def route(path):
    return RouteResult(path=path, cost=0)


class TestGuidance(unittest.TestCase):
    def setUp(self):
        self.graph = ShipGraph()

    def test_korean_and_english_sentences(self):
        g = build_guidance(self.graph, route(UP), ["D3_3_C"])
        self.assertEqual(render_text(g, "ko"),
                         "3번 갑판 중앙 통로 화재 발생. 중앙 통로를 따라 선수 방향으로 이동하십시오. "
                         "계단으로 1번 갑판까지 올라가십시오. 중앙 통로를 따라 선수 방향으로 이동하십시오. "
                         "전방 비상 출구로 대피하십시오.")
        self.assertEqual(render_text(g, "en"),
                         "Fire on deck 3, center passage. Follow the center passage toward the bow. "
                         "Take the stairs up to deck 1. Follow the center passage toward the bow. "
                         "Evacuate through the forward emergency exit.")

    def test_no_route_and_arrival(self):
        self.assertIn("구조를 기다리십시오", render_text(build_guidance(self.graph, None), "ko"))
        self.assertIn("wait for rescue", render_text(build_guidance(self.graph, None), "en"))
        self.assertEqual(build_guidance(self.graph, route(["EXIT_FWD"])), [["arrived"]])

    def test_every_zone_and_route_has_phrases_in_both_languages(self):
        """모든 구역의 화재와 모든 출발 위치에 대해 빠진 구문이 없어야 한다."""
        for node in self.graph.nodes.values():
            if node.type == "sink":
                continue
            r = evaluate_pipeline(self.graph, {}, node.id, observed_smoke={})[3]
            g = build_guidance(self.graph, r, [node.id], route_changed=True)
            for lang in LANGUAGES:
                self.assertTrue(render_text(g, lang))
        for key, text in PHRASES.items():
            self.assertFalse(re.search("[가-힣]", text["en"]), key)
            self.assertTrue(re.search("[가-힣]", text["ko"]), key)


class TestAnnouncer(unittest.TestCase):
    def setUp(self):
        self.a = Announcer(ShipGraph())
        self.fwd, self.aft = route(UP), route(["D3_2_C", "D3_3_C", "D2_3_C", "D1_3_C", "D1_4_C", "EXIT_AFT"])

    def test_silent_without_confirmed_fire(self):
        self.assertIsNone(self.a.update(0, [], False, self.fwd))
        self.assertIsNone(self.a.update(1, [], True, self.aft))
        self.assertIsNone(self.a.update(2, [], False, self.fwd))

    def test_speaks_once_then_only_on_change(self):
        self.assertEqual(self.a.update(0, ["D3_1_C"], False, self.aft)[0][0], "fire")
        self.assertIsNone(self.a.update(1, ["D3_1_C"], False, self.aft))
        self.assertEqual(self.a.update(2, ["D3_1_C"], False, None), [["no_route"]])
        self.assertEqual(self.a.update(3, ["D3_1_C"], False, self.aft)[0], ["changed"])
        self.assertEqual(self.a.update(4, [], False, self.fwd), [["cleared"]])

    def test_short_suspicion_does_not_change_guidance(self):
        self.a.update(0, ["D5_1_C"], False, self.fwd)
        self.assertIsNone(self.a.update(1.0, ["D5_1_C"], True, self.aft))
        self.assertIsNone(self.a.update(2.5, ["D5_1_C"], False, self.fwd))

    def test_long_suspicion_is_announced(self):
        self.a.update(0, ["D5_1_C"], False, self.fwd)
        self.assertIsNone(self.a.update(1.0, ["D5_1_C"], True, self.aft))
        self.assertEqual(self.a.update(4.0, ["D5_1_C"], True, self.aft)[0], ["changed"])

    def test_new_fire_is_announced_even_during_suspicion(self):
        self.a.update(0, ["D5_1_C"], False, self.fwd)
        g = self.a.update(1.0, ["D5_1_C", "D3_1_C"], True, self.aft)
        self.assertEqual([s[0] for s in g][:2], ["fire", "changed"])
        self.assertEqual(sum(s[0] == "fire" for s in g), 1)     # 이미 알린 화재는 반복하지 않는다


class TestVoicePlayer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for lang in LANGUAGES:
            (self.dir / lang).mkdir()
            for key in PHRASES:
                self.write(lang, key)

    def write(self, lang, key, rate=1000):
        with wave.open(str(self.dir / lang / f"{key}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(b"\1\0" * 100)

    def player(self):
        p = VoicePlayer(self.dir)
        self.addCleanup(p.close)
        return p

    def test_joins_phrases_of_both_languages(self):
        g = build_guidance(ShipGraph(), route(UP), ["D3_3_C"])
        n = sum(len(spoken_keys(g, lang)) for lang in LANGUAGES)
        with wave.open(io.BytesIO(self.player().compose(g, gap_s=0.05))) as w:
            self.assertEqual(w.getnframes(), n * (100 + 50))

    def test_missing_file_is_found_at_start(self):
        (self.dir / "en" / "no_route.wav").unlink()
        with self.assertRaises(FileNotFoundError):
            VoicePlayer(self.dir)

    def test_mixed_formats_are_rejected(self):
        self.write("en", "arrived", rate=2000)
        with self.assertRaises(ValueError):
            self.player().compose([["arrived"]])


if __name__ == "__main__":
    unittest.main()
