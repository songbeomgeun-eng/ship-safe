import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ship_layout import ShipGraph  # noqa: E402
from observation import ESTIMATED, OBSERVED, UNKNOWN, estimate_smoke  # noqa: E402
from route_engine import evaluate_pipeline  # noqa: E402


class TestObservation(unittest.TestCase):
    """제안서 식 (3): 미관측 구역 보간."""

    def setUp(self):
        self.graph = ShipGraph()
        self.spaces = [n.id for n in self.graph.nodes.values() if n.type != "sink"]

    def test_unobserved_node_is_mean_of_observed_neighbors(self):
        # D1_0_P의 이웃은 D1_0_C와 D1_1_P 둘뿐이다
        values, source = estimate_smoke(self.graph, {"D1_0_C": 0.2, "D1_1_P": 0.6})
        self.assertAlmostEqual(values["D1_0_P"], 0.4)
        self.assertEqual(source["D1_0_P"], ESTIMATED)

    def test_observed_values_are_never_changed(self):
        observed = {"D3_2_C": 0.9, "D3_1_C": 0.0}
        values, source = estimate_smoke(self.graph, observed)
        for nid, v in observed.items():
            self.assertEqual(values[nid], v)
            self.assertEqual(source[nid], OBSERVED)

    def test_spreads_exactly_three_hops(self):
        """한 노드만 관측하면 세 칸까지만 추정하고 그 너머는 '모름'으로 남긴다."""
        start = "D3_0_P"
        hops, frontier = {start: 0}, [start]
        while frontier:
            u = frontier.pop(0)
            for v, _, _ in self.graph.adjacency[u]:
                if v not in hops and v != "SAFE_EXIT":
                    hops[v] = hops[u] + 1
                    frontier.append(v)
        values, source = estimate_smoke(self.graph, {start: 0.5})
        for nid in self.spaces:
            if hops[nid] <= 3:
                self.assertAlmostEqual(values[nid], 0.5)
            else:
                self.assertEqual((values[nid], source[nid]), (0.0, UNKNOWN), nid)

    def test_no_observation_is_all_unknown(self):
        _, source = estimate_smoke(self.graph, {})
        self.assertEqual(set(source.values()), {UNKNOWN})
        self.assertEqual(len(source), len(self.spaces))

    def test_pipeline_uses_observed_and_interpolated_smoke(self):
        observed = {"D1_0_C": 0.2, "D1_1_P": 0.6}
        risk = evaluate_pipeline(self.graph, {}, "D3_2_C", observed_smoke=observed)[0]
        self.assertAlmostEqual(risk["D1_0_C"].smoke, 20.0)
        self.assertAlmostEqual(risk["D1_0_P"].smoke, 40.0)

    def test_smoke_seen_by_camera_changes_route(self):
        clear = evaluate_pipeline(self.graph, {}, "D3_2_C", observed_smoke={})[3]
        smoky = evaluate_pipeline(self.graph, {}, "D3_2_C", observed_smoke={"D3_1_C": 0.6, "D3_3_C": 0.0})[3]
        self.assertEqual(clear.path[1], "D3_1_C")
        self.assertNotIn("D3_1_C", smoky.path)


if __name__ == "__main__":
    unittest.main()
