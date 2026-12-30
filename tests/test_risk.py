import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ship_layout import ShipGraph  # noqa: E402
from risk_engine import build_risk_map  # noqa: E402


class TestRiskEngine(unittest.TestCase):
    def setUp(self):
        self.graph = ShipGraph()

    def test_risk_score_safe_by_default(self):
        risk_map = build_risk_map(self.graph, {})
        self.assertEqual(risk_map["D3_2_C"].status, "LOW")

    def test_fire_node_is_forced_fire_regardless_of_ai(self):
        """Safety Rule: 확정 화재는 AI 확률과 무관하게 FIRE 로 강제되어야 한다."""
        fires = {"D3_1_P": {"temperature": 10, "smoke": 0, "intensity": 0.0}}  # AI 확률은 낮게 나올 값
        risk_map = build_risk_map(self.graph, fires)
        self.assertEqual(risk_map["D3_1_P"].status, "FIRE")
        self.assertTrue(risk_map["D3_1_P"].rule_forced)

    def test_neighboring_zone_risk_increases_with_fire(self):
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        risk_map = build_risk_map(self.graph, fires)
        self.assertNotEqual(risk_map["D3_1_C"].status, "LOW")

    def test_distant_zone_remains_low(self):
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        risk_map = build_risk_map(self.graph, fires)
        self.assertEqual(risk_map["D5_4_S"].status, "LOW")


if __name__ == "__main__":
    unittest.main()
