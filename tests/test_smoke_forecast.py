import json
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ship_layout import ShipGraph, edge_key  # noqa: E402
from smoke_forecast import SmokeForecast, forecast_smoke  # noqa: E402
from route_engine import evaluate_pipeline, find_route  # noqa: E402


class TestSmokeForecast(unittest.TestCase):
    """제안서 식 (1): 120초 연기 확산 예측."""

    def setUp(self):
        self.graph = ShipGraph()

    def test_no_smoke_stays_clear(self):
        f = forecast_smoke(self.graph, {})
        self.assertEqual(f.snapshots.max(), 0.0)

    def test_covers_120_seconds_and_holds_last_value(self):
        f = forecast_smoke(self.graph, {}, fire_nodes=["D3_2_C"])
        self.assertEqual(len(f.snapshots), 25)      # 0, 5, ..., 120초
        self.assertEqual(f.at("D3_1_C", 500), f.at("D3_1_C", 120))

    def test_first_step_matches_hand_calculation(self):
        """방(R0)은 통로 하나에만 연결되어 있어 손으로 검산할 수 있다."""
        room, corridor = "D3_R0", "D3_0_S"
        f = forecast_smoke(self.graph, {room: 0.8})
        # 1스텝(2.5초): 0.8 × 0.035 × 2.5 = 0.07 이동
        r1, c1 = 0.8 - 0.07, 0.07
        # 2스텝: 방은 통로와의 농도 차만큼만 더 잃는다
        self.assertAlmostEqual(f.at(room, 5), r1 - 0.035 * 2.5 * (r1 - c1), places=9)

    def test_fire_source_increases_smoke_over_time(self):
        f = forecast_smoke(self.graph, {}, fire_nodes=["D3_2_C"])
        self.assertLess(f.at("D3_1_C", 10), f.at("D3_1_C", 60))
        self.assertLess(f.at("D3_1_C", 60), f.at("D3_1_C", 120))

    def test_smoke_rises_faster_than_it_descends(self):
        f = forecast_smoke(self.graph, {"D3_1_C": 1.0})
        self.assertGreater(f.at("D2_1_C", 5), f.at("D4_1_C", 5))

    def test_closed_door_slows_but_does_not_stop_smoke(self):
        room = "D3_R0"
        door = edge_key(room, "D3_0_S")
        opened = forecast_smoke(self.graph, {room: 1.0}).at("D3_0_S", 5)
        closed = forecast_smoke(self.graph, {room: 1.0}, closed_edges=[door]).at("D3_0_S", 5)
        self.assertGreater(closed, 0.0)
        self.assertLess(closed, opened * 0.2)

    def test_concentration_stays_between_0_and_1(self):
        fires = [n for n in self.graph.nodes if n.startswith("D3_")]
        f = forecast_smoke(self.graph, {n: 1.0 for n in fires}, fire_nodes=fires)
        self.assertGreaterEqual(f.snapshots.min(), 0.0)
        self.assertLessEqual(f.snapshots.max(), 1.0)


class TestForecastRouting(unittest.TestCase):
    """제안서 식 (2): 도착 시각의 예측 농도를 반영한 경로 탐색."""

    def setUp(self):
        self.graph = ShipGraph()
        self.start = "D3_2_C"

    def _forecast(self, smoke_at):
        """smoke_at(node_id, seconds) 함수로 원하는 예측 상황을 직접 만든다."""
        ids = [n for n in self.graph.nodes if n != "SAFE_EXIT"]
        snaps = np.array([[smoke_at(n, 5 * k) for n in ids] for k in range(25)])
        return SmokeForecast({n: i for i, n in enumerate(ids)}, snaps)

    def _find(self, forecast):
        risk, _, edges, _, _ = evaluate_pipeline(self.graph, {}, self.start)
        return find_route(self.graph, self.start, risk, edges, forecast)[0]

    def test_cost_follows_formula(self):
        """비용 = Σ 통과 시간 × (1 + 30 × 도착 시각의 예측 농도)."""
        route = self._find(self._forecast(lambda n, t: 0.1 if t < 40 else 0.2))
        edges = {e.id: e for e in self.graph.edges}
        t = cost = 0.0
        for a, b in zip(route.path, route.path[1:]):
            e = edges[edge_key(a, b)]
            tau = e.distance / (0.5 if e.type == "stair" else 1.0)
            t += tau
            cost += tau * (1 + 30 * (0.1 if t < 40 else 0.2))
        self.assertAlmostEqual(route.cost, cost, places=1)
        self.assertAlmostEqual(route.travel_time, t, places=1)

    def test_avoids_area_that_will_fill_before_arrival(self):
        """지금은 깨끗해도 도착할 때 연기가 찰 경로는 피한다."""
        base = self._find(self._forecast(lambda n, t: 0.0))
        self.assertEqual(base.path[-1], "EXIT_FWD")
        late = self._find(self._forecast(lambda n, t: 0.8 if n == "D1_0_C" and t >= 60 else 0.0))
        self.assertEqual(late.path[-1], "EXIT_AFT")

    def test_ignores_smoke_that_comes_after_passing(self):
        """이미 지나간 뒤에 차는 연기 때문에 돌아가지는 않는다."""
        base = self._find(self._forecast(lambda n, t: 0.0))
        after = self._find(self._forecast(lambda n, t: 0.8 if n == "D3_1_C" and t >= 60 else 0.0))
        self.assertEqual(after.path, base.path)

    def test_result_is_json_serializable(self):
        """main.py가 route.__dict__를 그대로 JSON으로 보내므로 numpy 값이 섞이면 안 된다."""
        fires = {"D3_1_P": {"temperature": 280, "smoke": 45, "intensity": 0.5}}
        route = evaluate_pipeline(self.graph, fires, self.start)[3]
        json.dumps(route.__dict__)
        self.assertEqual(len(route.path), len(route.arrival_times))
        self.assertEqual(len(route.path), len(route.predicted_smoke))

    def test_1000_random_fires_never_cross_fire_or_closed_edge(self):
        """제안서 3-2 '경로 안전성' 기준: 화점 무작위 1,000회에서 확정 화재 노드 통과 0건."""
        rng = random.Random(2027)
        spaces = [n.id for n in self.graph.nodes.values() if n.type in ("corridor", "room")]
        edge_ids = [e.id for e in self.graph.edges if e.type not in ("sink", "stair")]
        found = 0
        for _ in range(1000):
            *fire_nodes, start = rng.sample(spaces, rng.choice([2, 3]))
            fires = {n: {"temperature": rng.uniform(100, 550), "smoke": rng.uniform(30, 100),
                         "intensity": rng.random()} for n in fire_nodes}
            doors = {e: "CLOSED" for e in rng.sample(edge_ids, 4)}
            _, door_states, _, route, _ = evaluate_pipeline(self.graph, fires, start, manual_doors=doors)
            if route is None:
                continue
            found += 1
            self.assertFalse(set(fire_nodes) & set(route.path))
            for a, b in zip(route.path, route.path[1:]):
                self.assertEqual(door_states[edge_key(a, b)], "OPEN")
        self.assertGreater(found, 500, "경로를 거의 못 찾으면 이 시험은 의미가 없다")


if __name__ == "__main__":
    unittest.main()
