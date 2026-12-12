"""Unit tests verifying correctness and path reconstruction of shortest-path algorithms."""

import math
import unittest

from ambulance_routing.algorithms import (
    dijkstra_sssp,
    floyd_warshall,
    verify_path,
)
from ambulance_routing.graph import GraphDensity, RoadNetwork, generate_road_network


class TestShortestPathAlgorithms(unittest.TestCase):
    def test_handcrafted_graph_zero_weight_and_unreachable(self) -> None:
        net = RoadNetwork(num_vertices=5)
        net.add_edge(0, 1, 4.0)
        net.add_edge(0, 2, 1.0)
        net.add_edge(2, 1, 2.0)
        net.add_edge(1, 3, 0.0)
        net.add_edge(2, 3, 5.0)

        adj_list = net.to_adjacency_list()
        adj_matrix = net.to_adjacency_matrix()
        floyd = floyd_warshall(adj_matrix)
        dijk = dijkstra_sssp(adj_list, 0)

        self.assertEqual(dijk.distances[0], 0.0)
        self.assertEqual(dijk.distances[1], 3.0)
        self.assertEqual(dijk.distances[2], 1.0)
        self.assertEqual(dijk.distances[3], 3.0)
        self.assertTrue(math.isinf(dijk.distances[4]))

        for target in range(5):
            self.assertAlmostEqual(
                dijk.distances[target] if not math.isinf(dijk.distances[target]) else 1e9,
                floyd.query_distance(0, target) if not math.isinf(floyd.query_distance(0, target)) else 1e9,
            )
            d_path = dijk.reconstruct_path(target)
            f_path = floyd.reconstruct_path(0, target)
            self.assertTrue(verify_path(net, d_path, 0, target, dijk.distances[target]))
            self.assertTrue(verify_path(net, f_path, 0, target, floyd.query_distance(0, target)))

        self.assertEqual(dijk.reconstruct_path(3), [0, 2, 1, 3])
        self.assertEqual(floyd.reconstruct_path(0, 3), [0, 2, 1, 3])
        self.assertIsNone(dijk.reconstruct_path(4))
        self.assertIsNone(floyd.reconstruct_path(0, 4))

    def test_dijkstra_early_exit_matches_full_sssp(self) -> None:
        net = generate_road_network(30, GraphDensity.SPARSE, seed=11)
        adj_list = net.to_adjacency_list()
        full = dijkstra_sssp(adj_list, 0)
        for target in (1, 10, 25):
            targeted = dijkstra_sssp(adj_list, 0, target=target)
            self.assertAlmostEqual(full.distances[target], targeted.distances[target], places=9)
            self.assertTrue(verify_path(net, targeted.reconstruct_path(target), 0, target, targeted.distances[target]))

    def test_cross_check_all_pairs_sparse_and_dense(self) -> None:
        for density in (GraphDensity.SPARSE, GraphDensity.DENSE):
            net = generate_road_network(25, density, seed=77)
            adj_list = net.to_adjacency_list()
            floyd = floyd_warshall(net.to_adjacency_matrix())
            for u in range(net.num_vertices):
                dijk = dijkstra_sssp(adj_list, u)
                for v in range(net.num_vertices):
                    d_dist = dijk.distances[v]
                    f_dist = floyd.query_distance(u, v)
                    self.assertTrue(math.isclose(d_dist, f_dist, rel_tol=0.0, abs_tol=1e-9))
                    self.assertTrue(verify_path(net, dijk.reconstruct_path(v), u, v, d_dist))
                    self.assertTrue(verify_path(net, floyd.reconstruct_path(u, v), u, v, f_dist))

    def test_verify_path_rejects_invalid_paths(self) -> None:
        net = RoadNetwork(num_vertices=3)
        net.add_edge(0, 1, 2.0)
        net.add_edge(1, 2, 3.0)
        self.assertTrue(verify_path(net, [0, 1, 2], 0, 2, 5.0))
        self.assertFalse(verify_path(net, [0, 2], 0, 2, 5.0))
        self.assertFalse(verify_path(net, [0, 1], 0, 2, 5.0))
        self.assertFalse(verify_path(net, [0, 1, 2], 0, 2, 4.0))

    def test_rejects_invalid_matrix_shapes_and_nan_weights(self) -> None:
        with self.assertRaises(ValueError):
            floyd_warshall([[0.0, 1.0], [1.0]])
        with self.assertRaises(ValueError):
            floyd_warshall([[0.0, math.nan], [math.inf, 0.0]])
        with self.assertRaises(ValueError):
            dijkstra_sssp([[(1, math.nan)], []], 0)
        res = floyd_warshall([[0.0, 1.0], [math.inf, 0.0]])
        with self.assertRaises(ValueError):
            res.query_distance(0, 5)


if __name__ == "__main__":
    unittest.main()
