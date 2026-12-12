"""Unit tests for numerical asymptotic growth proxy calculations."""

import math
import unittest

from ambulance_routing.complexity import (
    PROXY_DISCLAIMER,
    compute_proxy_table,
    dijkstra_growth_proxy,
    floyd_growth_proxy,
)


class TestComplexityProxies(unittest.TestCase):
    def test_exact_formulas(self) -> None:
        self.assertAlmostEqual(
            dijkstra_growth_proxy(20, 80, queries=1),
            100.0 * math.log2(20),
            places=6,
        )
        self.assertAlmostEqual(
            dijkstra_growth_proxy(20, 80, queries=10),
            10.0 * 100.0 * math.log2(20),
            places=6,
        )
        self.assertEqual(floyd_growth_proxy(20, queries=0), 8000.0)
        self.assertEqual(floyd_growth_proxy(20, queries=100), 8100.0)

    def test_proxy_table_covers_all_required_sizes(self) -> None:
        rows = compute_proxy_table()
        self.assertEqual(len(rows), 8)
        sizes = {(r.num_vertices, r.density) for r in rows}
        for v in (20, 50, 100, 200):
            self.assertIn((v, "sparse"), sizes)
            self.assertIn((v, "dense"), sizes)
        self.assertIn("not exact", PROXY_DISCLAIMER.lower())


if __name__ == "__main__":
    unittest.main()
