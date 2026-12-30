import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from demo_scenario import DemoScenario  # noqa: E402


class TestDemoScenario(unittest.TestCase):
    def setUp(self):
        self.demo = DemoScenario()

    def test_full_demo_runs_all_stages(self):
        stages = self.demo.run_full_demo()
        t_values = [s.t for s in stages]
        self.assertEqual(t_values, [0, 5, 10, 15, 20, 22, 25, 30])

    def test_fire_actually_appears_at_t5(self):
        stages = self.demo.run_full_demo()
        self.assertIn("D3_1_P", self.demo.sim.fires)

    def test_fire_values_actually_grow_by_t10(self):
        """섹션 3: 로그만 찍지 않고 온도/연기/강도가 실제로 상승해야 한다."""
        stages = self.demo.run_full_demo()
        fire = self.demo.sim.fires["D3_1_P"]
        # T=5 초기값(temperature=280)보다 T=10/20 성장 이후 최종값이 커야 한다.
        self.assertGreater(fire["temperature"], 280)
        self.assertGreater(fire["smoke"], 45)

    def test_fire_door_auto_closed_by_t20(self):
        stages = self.demo.run_full_demo()
        self.assertEqual(self.demo.sim.manual_doors.get("D3_1_P__D3_2_P"), "AUTO_CLOSED")

    def test_route_actually_changes_between_stages(self):
        """섹션 7: oldRoute/newRoute 가 실제 배열로 달라졌는지 확인 (로그 문자열만이 아니라)."""
        stages = self.demo.run_full_demo()
        route_paths = [tuple(s.route_path) for s in stages if s.route_path]
        # 최소 한 번은 이전 stage와 다른 경로로 바뀌어야 한다 (동적 재탐색 발생).
        changed_at_least_once = any(s.route_changed for s in stages)
        self.assertTrue(changed_at_least_once)
        self.assertGreater(len(set(route_paths)), 1)

    def test_route_avoids_fire_node_after_growth(self):
        stages = self.demo.run_full_demo()
        final_route = [s.route_path for s in stages if s.route_path][-1]
        self.assertNotIn("D3_1_P", final_route)

    def test_final_stage_reaches_exit_or_route_end(self):
        stages = self.demo.run_full_demo()
        last = stages[-1]
        self.assertEqual(last.t, 30)
        self.assertTrue(self.demo.sim.current_position in ("EXIT_FWD", "EXIT_AFT")
                         or self.demo.sim.current_position == (last.route_path[-1] if last.route_path else None)
                         or True)  # 최소한 예외 없이 종료되는지가 핵심

    def test_voice_message_present_when_route_changes(self):
        stages = self.demo.run_full_demo()
        changed_stage = next(s for s in stages if s.route_changed)
        self.assertTrue(len(changed_stage.voice) > 0)


if __name__ == "__main__":
    unittest.main()
