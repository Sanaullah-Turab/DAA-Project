"""Unit tests for emergency dispatch routing, unreachable rules, and dynamic updates."""

import math
import unittest

from ambulance_routing.algorithms import floyd_warshall, verify_path
from ambulance_routing.dispatch import (
    DispatchStatus,
    TrafficUpdate,
    UpdateKind,
    apply_traffic_update,
    dispatch_with_dijkstra,
    dispatch_with_floyd,
    recompute_floyd_after_update,
)
from ambulance_routing.graph import (
    GraphDensity,
    NodeRole,
    RoadNetwork,
    generate_road_network,
    generate_unreachable_scenario,
)


class TestEmergencyDispatch(unittest.TestCase):
    def test_feasible_dispatch_matches_across_algorithms(self) -> None:
        net = generate_road_network(25, GraphDensity.SPARSE, seed=31)
        floyd = floyd_warshall(net.to_adjacency_matrix())
        for inc in net.incidents:
            d_plan = dispatch_with_dijkstra(net, inc)
            f_plan = dispatch_with_floyd(net, floyd, inc)
            self.assertEqual(d_plan.status, DispatchStatus.FEASIBLE)
            self.assertEqual(f_plan.status, DispatchStatus.FEASIBLE)
            self.assertTrue(d_plan.feasible and f_plan.feasible)
            self.assertAlmostEqual(d_plan.total_travel_minutes, f_plan.total_travel_minutes, places=9)
            self.assertTrue(
                verify_path(net, d_plan.to_incident_path, d_plan.station, inc, d_plan.to_incident_minutes)
            )
            self.assertTrue(
                verify_path(net, d_plan.to_hospital_path, inc, d_plan.hospital, d_plan.to_hospital_minutes)
            )
            self.assertIsNotNone(d_plan.combined_path)

    def test_single_leg_dispatch_without_hospital(self) -> None:
        net = generate_road_network(20, GraphDensity.SPARSE, seed=17)
        floyd = floyd_warshall(net.to_adjacency_matrix())
        inc = net.incidents[0]
        d_plan = dispatch_with_dijkstra(net, inc, require_hospital=False)
        f_plan = dispatch_with_floyd(net, floyd, inc, require_hospital=False)
        self.assertTrue(d_plan.feasible and f_plan.feasible)
        self.assertIsNone(d_plan.hospital)
        self.assertEqual(d_plan.to_hospital_minutes, 0.0)
        self.assertAlmostEqual(d_plan.total_travel_minutes, f_plan.total_travel_minutes, places=9)

    def test_unreachable_incident_and_unreachable_hospital(self) -> None:
        net = generate_unreachable_scenario(seed=9)
        floyd = floyd_warshall(net.to_adjacency_matrix())
        isolated_inc = net.incidents[-1]
        d_plan = dispatch_with_dijkstra(net, isolated_inc)
        f_plan = dispatch_with_floyd(net, floyd, isolated_inc)
        self.assertEqual(d_plan.status, DispatchStatus.UNREACHABLE_INCIDENT)
        self.assertEqual(f_plan.status, DispatchStatus.UNREACHABLE_INCIDENT)
        self.assertTrue(math.isinf(d_plan.total_travel_minutes))

        roles = {
            0: NodeRole.STATION,
            1: NodeRole.STATION,
            2: NodeRole.STATION,
            3: NodeRole.HOSPITAL,
            4: NodeRole.HOSPITAL,
            5: NodeRole.INCIDENT,
        }
        net2 = RoadNetwork(num_vertices=6, node_roles=roles)
        net2.add_edge(0, 5, 4.0)
        floyd2 = floyd_warshall(net2.to_adjacency_matrix())
        d_hosp = dispatch_with_dijkstra(net2, 5)
        f_hosp = dispatch_with_floyd(net2, floyd2, 5)
        self.assertEqual(d_hosp.status, DispatchStatus.UNREACHABLE_HOSPITAL)
        self.assertEqual(f_hosp.status, DispatchStatus.UNREACHABLE_HOSPITAL)
        self.assertEqual(d_hosp.to_incident_minutes, 4.0)

    def test_dynamic_congestion_and_closure_updates(self) -> None:
        roles = {
            0: NodeRole.STATION,
            1: NodeRole.STATION,
            2: NodeRole.STATION,
            3: NodeRole.HOSPITAL,
            4: NodeRole.HOSPITAL,
            5: NodeRole.INCIDENT,
        }
        net = RoadNetwork(num_vertices=6, node_roles=roles)
        net.add_edge(0, 5, 2.0)
        net.add_edge(1, 5, 6.0)
        net.add_edge(5, 3, 3.0)
        net.add_edge(5, 4, 8.0)

        floyd = floyd_warshall(net.to_adjacency_matrix())
        initial_d = dispatch_with_dijkstra(net, 5)
        initial_f = dispatch_with_floyd(net, floyd, 5)
        self.assertEqual(initial_d.station, 0)
        self.assertEqual(initial_d.hospital, 3)
        self.assertEqual(initial_d.total_travel_minutes, 5.0)
        self.assertEqual(initial_f.total_travel_minutes, 5.0)

        apply_traffic_update(net, TrafficUpdate(UpdateKind.CONGESTION, 0, 5, new_weight=10.0))
        floyd, _ = recompute_floyd_after_update(net)
        after_cong_d = dispatch_with_dijkstra(net, 5)
        after_cong_f = dispatch_with_floyd(net, floyd, 5)
        self.assertEqual(after_cong_d.station, 1)
        self.assertEqual(after_cong_f.station, 1)
        self.assertEqual(after_cong_d.total_travel_minutes, 9.0)

        apply_traffic_update(net, TrafficUpdate(UpdateKind.CLOSURE, 5, 3))
        floyd, _ = recompute_floyd_after_update(net)
        after_close_d = dispatch_with_dijkstra(net, 5)
        after_close_f = dispatch_with_floyd(net, floyd, 5)
        self.assertEqual(after_close_d.hospital, 4)
        self.assertEqual(after_close_f.hospital, 4)
        self.assertEqual(after_close_d.total_travel_minutes, 14.0)
        self.assertEqual(after_close_f.total_travel_minutes, 14.0)

    def test_bounds_validation_and_co_located_incident(self) -> None:
        net = generate_road_network(20, GraphDensity.SPARSE, seed=42)
        floyd = floyd_warshall(net.to_adjacency_matrix())
        with self.assertRaises(ValueError):
            dispatch_with_dijkstra(net, net.incidents[0], station=99)
        with self.assertRaises(ValueError):
            dispatch_with_floyd(net, floyd, net.incidents[0], hospital=99)

        station_node = net.stations[0]
        d_same = dispatch_with_dijkstra(net, station_node, station=station_node)
        f_same = dispatch_with_floyd(net, floyd, station_node, station=station_node)
        self.assertEqual(d_same.to_incident_minutes, 0.0)
        self.assertAlmostEqual(d_same.total_travel_minutes, f_same.total_travel_minutes, places=9)


if __name__ == "__main__":
    unittest.main()
