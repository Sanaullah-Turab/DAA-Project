"""Numerical asymptotic growth proxy calculations for Dijkstra and Floyd-Warshall."""

from __future__ import annotations

from dataclasses import dataclass
import math

from ambulance_routing.graph import GraphDensity, target_edge_count

PROXY_DISCLAIMER = (
    "Growth proxies ((V + E) * log2(V), V^3, and Q * (V + E) * log2(V)) are "
    "illustrative asymptotic scaling indicators, not exact CPU operation counts "
    "or measured execution times in milliseconds."
)

DEFAULT_VERTEX_SIZES: tuple[int, ...] = (20, 50, 100, 200)
DEFAULT_QUERY_COUNTS: tuple[int, ...] = (1, 10, 100)


@dataclass(frozen=True)
class ComplexityProxyRow:
    """Numerical growth proxy values for a single (V, density) configuration."""

    num_vertices: int
    density: str
    num_edges: int
    dijkstra_single_proxy: float
    floyd_preprocessing_proxy: float
    dijkstra_q1_proxy: float
    dijkstra_q10_proxy: float
    dijkstra_q100_proxy: float
    floyd_q1_proxy: float
    floyd_q10_proxy: float
    floyd_q100_proxy: float
    crossover_queries_q: float


def dijkstra_growth_proxy(num_vertices: int, num_edges: int, queries: int = 1) -> float:
    """Compute Q * (V + E) * log2(V) growth proxy."""
    if num_vertices < 2:
        return 0.0
    return float(queries) * float(num_vertices + num_edges) * math.log2(num_vertices)


def floyd_growth_proxy(num_vertices: int, queries: int = 0) -> float:
    """Compute V^3 + Q growth proxy (preprocessing plus Q O(1) distance lookups)."""
    return float(num_vertices ** 3 + queries)


def compute_proxy_table(
    vertex_sizes: tuple[int, ...] = DEFAULT_VERTEX_SIZES,
    densities: tuple[GraphDensity, ...] = (GraphDensity.SPARSE, GraphDensity.DENSE),
) -> list[ComplexityProxyRow]:
    """Generate numerical complexity proxy rows across vertex counts and densities."""
    rows: list[ComplexityProxyRow] = []
    for v in vertex_sizes:
        for density in densities:
            e = target_edge_count(v, density)
            d_single = dijkstra_growth_proxy(v, e, queries=1)
            f_prep = floyd_growth_proxy(v, queries=0)
            crossover = f_prep / d_single if d_single > 0.0 else math.inf
            rows.append(
                ComplexityProxyRow(
                    num_vertices=v,
                    density=density.value,
                    num_edges=e,
                    dijkstra_single_proxy=d_single,
                    floyd_preprocessing_proxy=f_prep,
                    dijkstra_q1_proxy=d_single,
                    dijkstra_q10_proxy=dijkstra_growth_proxy(v, e, queries=10),
                    dijkstra_q100_proxy=dijkstra_growth_proxy(v, e, queries=100),
                    floyd_q1_proxy=floyd_growth_proxy(v, queries=1),
                    floyd_q10_proxy=floyd_growth_proxy(v, queries=10),
                    floyd_q100_proxy=floyd_growth_proxy(v, queries=100),
                    crossover_queries_q=crossover,
                )
            )
    return rows
