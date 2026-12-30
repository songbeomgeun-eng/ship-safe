import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ship_layout import ShipGraph  # noqa: E402
from risk_engine import build_risk_map  # noqa: E402
from route_engine import evaluate_pipeline, build_voice_message, describe_step  # noqa: E402
from fire_simulation import SimulationState  # noqa: E402


class TestFireSimulation(unittest.TestCase):
    def setUp(self):
        self.graph = ShipGraph()
        self.sim = SimulationState()

    def test_add_and_clear_fire(self):
        self.sim.add_fire("D3_1_P")
        self.assertIn("D3_1_P", self.sim.fires)
        self.sim.clear_fire("D3_1_P")
        self.assertNotIn("D3_1_P", self.sim.fires)

    def test_smoke_does_not_override_existing_fire(self):
        self.sim.add_fire("D3_1_P", intensity=0.9)
        self.sim.add_smoke("D3_1_P")
        self.assertGreaterEqual(self.sim.fires["D3_1_P"]["intensity"], 0.6)

    def test_fire_grows_over_time(self):
        """섹션 3 Stage 2: 로그만 남기지 않고 temperature/smoke/intensity가 실제로 상승해야 한다."""
        self.sim.add_fire("D3_1_P", temperature=280, smoke=45, intensity=0.5)
        before = dict(self.sim.fires["D3_1_P"])
        self.sim.grow_fires(dt_ticks=1.0)
        after = self.sim.fires["D3_1_P"]
        self.assertGreater(after["temperature"], before["temperature"])
        self.assertGreater(after["smoke"], before["smoke"])
        self.assertGreater(after["intensity"], before["intensity"])
        self.assertGreater(self.sim.elapsed, 0)

    def test_fire_propagation_scales_with_distance(self):
        from risk_engine import propagate_fire_environment
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        env = propagate_fire_environment(self.graph, fires)
        # 화재 노드 자체보다 먼 노드의 온도가 같거나 낮아야 한다
        self.assertGreaterEqual(env["D3_1_P"]["temperature"], env["D3_2_C"]["temperature"])
        self.assertGreaterEqual(env["D3_2_C"]["temperature"], env["D5_4_S"]["temperature"])

    def test_voice_matches_route(self):
        """음성 안내가 실제 계산된 Route의 첫 hop과 정확히 일치하는지 검증 (섹션 4-2 버그 수정 확인)."""
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        _, _, _, route, diagnosis = evaluate_pipeline(self.graph, fires, "D3_2_C")
        message = build_voice_message(self.graph, route, diagnosis, fires, route_changed=False)
        first_step_text = describe_step(self.graph, route.path[0], route.path[1])
        self.assertIn(first_step_text, message)

    def test_voice_reports_no_route(self):
        message = build_voice_message(self.graph, None, None, {}, route_changed=False)
        self.assertIn("사용 가능한 대피경로가 없습니다", message)


if __name__ == "__main__":
    unittest.main()
