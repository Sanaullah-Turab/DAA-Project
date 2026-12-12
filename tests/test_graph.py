"""Unit tests for road-network construction, validation, and serialization."""

import math
from pathlib import Path
import tempfile
import unittest

from ambulance_routing.graph import (
    GraphDensity,
    RoadNetwork,
    generate_road_network,
    generate_unreachable_scenario,
    target_edge_count,
)


class TestRoadNetwork(unittest.TestCase):
    def test_reproducible_generation_sparse_and_dense(self) -> None:
        for n in (20, 50, 100, 200):
            g_sparse_1 = generate_road_network(n, GraphDensity.SPARSE, seed=123)
            g_sparse_2 = generate_road_network(n, GraphDensity.SPARSE, seed=123)
            self.assertEqual(g_sparse_1.edges, g_sparse_2.edges)
            self.assertEqual(g_sparse_1.edge_count, target_edge_count(n, GraphDensity.SPARSE))
            self.assertGreaterEqual(len(g_sparse_1.stations), 3)
            self.assertGreaterEqual(len(g_sparse_1.hospitals), 2)
            self.assertGreaterEqual(len(g_sparse_1.incidents), 2)

            g_dense = generate_road_network(n, GraphDensity.DENSE, seed=123)
            self.assertEqual(g_dense.edge_count, target_edge_count(n, GraphDensity.DENSE))

    def test_rejects_negative_weights_and_self_loops(self) -> None:
        net = RoadNetwork(num_vertices=4)
        net.add_edge(0, 1, 0.0)
        self.assertEqual(net.edge_weight(0, 1), 0.0)
        with self.assertRaises(ValueError):
            net.add_edge(1, 2, -1.5)
        with self.assertRaises(ValueError):
            net.add_edge(2, 2, 3.0)
        with self.assertRaises(ValueError):
            net.add_edge(0, 2, math.inf)

    def test_dynamic_weight_update_and_closure(self) -> None:
        net = RoadNetwork(num_vertices=4)
        net.add_edge(0, 1, 5.0)
        net.update_edge_weight(0, 1, 12.5)
        self.assertEqual(net.edge_weight(0, 1), 12.5)
        removed = net.close_road(0, 1)
        self.assertEqual(removed, 12.5)
        self.assertIsNone(net.edge_weight(0, 1))
        with self.assertRaises(KeyError):
            net.close_road(0, 1)

    def test_representations_and_json_round_trip(self) -> None:
        net = generate_road_network(20, GraphDensity.SPARSE, seed=7)
        adj_list = net.to_adjacency_list()
        adj_matrix = net.to_adjacency_matrix()
        self.assertEqual(sum(len(row) for row in adj_list), net.edge_count)
        for v in range(net.num_vertices):
            self.assertEqual(adj_matrix[v][v], 0.0)
        for (u, v), w in net.edges.items():
            self.assertEqual(adj_matrix[u][v], w)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "net.json"
            net.save_json(path)
            loaded = RoadNetwork.load_json(path)
            self.assertEqual(loaded.num_vertices, net.num_vertices)
            self.assertEqual(loaded.edges, net.edges)
            self.assertEqual(loaded.node_roles, net.node_roles)

    def test_unreachable_scenario(self) -> None:
        net = generate_unreachable_scenario(seed=5)
        isolated = net.incidents[-1]
        incoming = [edge for edge in net.edges if edge[1] == isolated]
        self.assertEqual(incoming, [])


if __name__ == "__main__":
    unittest.main()
