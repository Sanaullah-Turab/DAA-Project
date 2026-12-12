"""Unit tests for the Lahore schematic demonstration network and visual outputs."""

from pathlib import Path
import tempfile
import unittest

from ambulance_routing.algorithms import floyd_warshall, verify_path
from ambulance_routing.city_demo import build_lahore_demo_network, generate_demo_figures
from ambulance_routing.dispatch import (
    TrafficUpdate,
    UpdateKind,
    apply_traffic_update,
    dispatch_with_dijkstra,
    dispatch_with_floyd,
    recompute_floyd_after_update,
)


class TestLahoreCityDemo(unittest.TestCase):
    def test_baseline_and_dynamic_reroute_correctness(self) -> None:
        net = build_lahore_demo_network()
        self.assertGreaterEqual(len(net.stations), 3)
        self.assertGreaterEqual(len(net.hospitals), 2)
        self.assertGreaterEqual(len(net.incidents), 3)

        floyd = floyd_warshall(net.to_adjacency_matrix())
        d_base = dispatch_with_dijkstra(net, 5)
        f_base = dispatch_with_floyd(net, floyd, 5)
        self.assertEqual(d_base.station, 0)
        self.assertEqual(d_base.hospital, 3)
        self.assertEqual(d_base.total_travel_minutes, 14.0)
        self.assertEqual(f_base.total_travel_minutes, 14.0)
        self.assertTrue(verify_path(net, d_base.to_incident_path, 0, 5, d_base.to_incident_minutes))
        self.assertTrue(verify_path(net, d_base.to_hospital_path, 5, 3, d_base.to_hospital_minutes))

        apply_traffic_update(net, TrafficUpdate(UpdateKind.CONGESTION, 0, 8, new_weight=20.0))
        apply_traffic_update(net, TrafficUpdate(UpdateKind.CLOSURE, 5, 10))
        floyd_dyn, _ = recompute_floyd_after_update(net)
        d_dyn = dispatch_with_dijkstra(net, 5)
        f_dyn = dispatch_with_floyd(net, floyd_dyn, 5)
        self.assertEqual(d_dyn.station, 2)
        self.assertEqual(d_dyn.hospital, 4)
        self.assertEqual(d_dyn.total_travel_minutes, 22.0)
        self.assertEqual(f_dyn.total_travel_minutes, 22.0)
        self.assertEqual(d_dyn.combined_path, [2, 8, 5, 9, 11, 4])

    def test_generates_demo_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = generate_demo_figures(Path(tmpdir))
            self.assertEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(p.exists() and p.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
