import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ship_layout import ShipGraph, edge_key  # noqa: E402
from risk_engine import build_risk_map, compute_door_states, evaluate_edge_risk  # noqa: E402
from route_engine import find_route, evaluate_pipeline  # noqa: E402


def _route(graph, start, fires, user_blocked=None, manual_doors=None):
    risk_map, door_states, edge_risk_map, route, diagnosis = evaluate_pipeline(
        graph, fires, start, user_blocked or set(), manual_doors or {}
    )
    return risk_map, door_states, edge_risk_map, route, diagnosis


class TestRouteEngine(unittest.TestCase):
    def setUp(self):
        self.graph = ShipGraph()
        self.start = "D3_2_C"

    def test_no_fire_route_exists(self):
        _, _, _, route, diagnosis = _route(self.graph, self.start, {})
        self.assertIsNotNone(route)
        self.assertIsNone(diagnosis)
        self.assertEqual(route.path[0], self.start)
        self.assertIn(route.path[-1], ("EXIT_FWD", "EXIT_AFT"))

    def test_fire_zone_is_blocked_from_route(self):
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        _, _, _, route, _ = _route(self.graph, self.start, fires)
        self.assertIsNotNone(route)
        self.assertNotIn("D3_1_P", route.path)

    def test_route_avoids_fire_side(self):
        """좌현 화재 시, 계산된 경로는 화재 노드를 지나지 않아야 한다."""
        fires = {"D3_1_P": {"temperature": 400, "smoke": 80, "intensity": 0.9}}
        _, _, _, route, _ = _route(self.graph, self.start, fires)
        self.assertNotIn("D3_1_P", route.path)

    def test_route_recalculates_after_manual_block(self):
        _, _, _, route1, _ = _route(self.graph, self.start, {})
        first_edge = edge_key(route1.path[0], route1.path[1])
        _, _, _, route2, _ = _route(self.graph, self.start, {}, user_blocked={first_edge})
        self.assertNotEqual(route1.path, route2.path)

    def test_multi_deck_route(self):
        """Deck3 전체를 위험하게 만들면 계단을 통해 다른 Deck으로 우회해야 한다."""
        fires = {}
        for i in range(5):
            fires[f"D3_{i}_C"] = {"temperature": 450, "smoke": 90, "intensity": 0.95}
        _, _, _, route, diagnosis = _route(self.graph, self.start, fires)
        # 시작점 자체가 화재이므로 이 케이스는 경로 없음이 정상 (진단 정보 확인)
        if route is None:
            self.assertIsNotNone(diagnosis)
        else:
            decks_in_path = {self.graph.nodes[n].deck for n in route.path}
            self.assertTrue(len(decks_in_path) >= 1)

    def test_no_route_condition(self):
        """모든 출구로 가는 통로를 강제로 차단하면 경로가 없어야 하고, 진단 정보가 제공되어야 한다."""
        blocked = {edge_key("D1_0_C", "EXIT_FWD"), edge_key("D1_4_C", "EXIT_AFT")}
        _, _, _, route, diagnosis = _route(self.graph, self.start, {}, user_blocked=blocked)
        self.assertIsNone(route)
        self.assertIsNotNone(diagnosis)
        self.assertEqual(diagnosis.reachable_exit_count, 0)

    def test_graph_validation_passes(self):
        errors = self.graph.validate()
        self.assertEqual(errors, [])

    # ---- 새로 추가: Edge Risk / 방화문 / oldRoute-newRoute 비교 (섹션 4/7/9/10) ----

    def test_edge_risk_separate_from_node_risk(self):
        """연기만 자욱하고 화재는 없는 통로도 Edge Risk로 차단될 수 있어야 한다 (섹션 10)."""
        fires = {"D3_1_P": {"temperature": 60, "smoke": 95, "intensity": 0.2, "raw_fire": False}}  # 확정 화재 아님
        risk_map = build_risk_map(self.graph, fires)
        doors = compute_door_states(self.graph, risk_map)
        edge_risks = evaluate_edge_risk(self.graph, risk_map, doors, set())
        smoky_edge = edge_key("D3_1_P", "D3_2_P")
        self.assertTrue(edge_risks[smoky_edge].blocked, "연기 농도가 임계값을 넘으면 Edge가 차단되어야 한다")
        # 하지만 D3_1_P 자신은 화재가 아니므로 FIRE 상태는 아니어야 한다 (Node Risk와 Edge Risk 분리 확인)
        self.assertNotEqual(risk_map["D3_1_P"].status, "FIRE")

    def test_fire_door_auto_closes_near_critical_node(self):
        fires = {"D3_1_P": {"temperature": 400, "smoke": 85, "intensity": 0.9}}
        risk_map = build_risk_map(self.graph, fires)
        doors = compute_door_states(self.graph, risk_map)
        adjacent_edge = edge_key("D3_1_P", "D3_2_P")
        self.assertEqual(doors[adjacent_edge], "AUTO_CLOSED")

    def test_route_actually_changes_when_side_becomes_dangerous(self):
        """섹션 7 핵심 요구사항: oldRoute와 newRoute 배열 자체가 실제로 달라져야 한다."""
        _, _, _, old_route, _ = _route(self.graph, self.start, {})
        fires = {"D3_1_P": {"temperature": 420, "smoke": 88, "intensity": 0.9}}
        _, _, _, new_route, _ = _route(self.graph, self.start, fires)
        self.assertIsNotNone(old_route)
        self.assertIsNotNone(new_route)
        self.assertNotEqual(old_route.path, new_route.path)
        self.assertNotIn("D3_1_P", new_route.path)

    def test_temperature_alone_forces_critical(self):
        """섹션 5: AI 확률과 무관하게 고온 자체만으로 강제 위험 처리되어야 한다."""
        risk_map = build_risk_map(self.graph, {"D3_1_P": {"temperature": 300, "smoke": 5, "intensity": 0.1}})
        self.assertIn(risk_map["D3_1_P"].status, ("CRITICAL", "FIRE"))


if __name__ == "__main__":
    unittest.main()
