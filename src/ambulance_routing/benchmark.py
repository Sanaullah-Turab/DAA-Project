"""Reproducible empirical timing harness for Dijkstra, Floyd-Warshall, and updates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

from ambulance_routing.algorithms import dijkstra_sssp, floyd_warshall, verify_path
from ambulance_routing.complexity import (
    DEFAULT_QUERY_COUNTS,
    DEFAULT_VERTEX_SIZES,
    compute_proxy_table,
)
from ambulance_routing.dispatch import (
    TrafficUpdate,
    UpdateKind,
    apply_traffic_update,
    dispatch_with_dijkstra,
    dispatch_with_floyd,
    recompute_floyd_after_update,
)
from ambulance_routing.graph import GraphDensity, RoadNetwork, generate_road_network


@dataclass(frozen=True)
class SingleRunSummary:
    """Median single-query Dijkstra and Floyd preprocessing timings for one graph."""

    num_vertices: int
    density: str
    num_edges: int
    dijkstra_single_median_ms: float
    floyd_preprocess_median_ms: float
    dijkstra_raw_ms: list[float]
    floyd_raw_ms: list[float]


@dataclass(frozen=True)
class EndToEndQueryRow:
    """End-to-end preprocessing plus Q varied-source query timings."""

    num_vertices: int
    density: str
    num_edges: int
    queries: int
    dijkstra_prep_ms: float
    dijkstra_queries_ms: float
    dijkstra_total_ms: float
    floyd_prep_ms: float
    floyd_queries_ms: float
    floyd_total_ms: float
    faster_algorithm: str


@dataclass(frozen=True)
class DynamicUpdateRow:
    """Update-to-answer comparison for congestion and road-closure events."""

    num_vertices: int
    density: str
    num_edges: int
    update_kind: str
    incident: int
    before_minutes: float
    after_minutes: float
    dijkstra_update_answer_ms: float
    floyd_update_answer_ms: float
    speedup_dijkstra_over_floyd: float


@dataclass(frozen=True)
class BenchmarkReportData:
    """Container holding all benchmark tables and raw timings."""

    seed: int
    dijkstra_repeats: int
    floyd_repeats: int
    single_run_rows: list[SingleRunSummary]
    end_to_end_rows: list[EndToEndQueryRow]
    dynamic_update_rows: list[DynamicUpdateRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "dijkstra_repeats": self.dijkstra_repeats,
            "floyd_repeats": self.floyd_repeats,
            "single_run_rows": [asdict(r) for r in self.single_run_rows],
            "end_to_end_rows": [asdict(r) for r in self.end_to_end_rows],
            "dynamic_update_rows": [asdict(r) for r in self.dynamic_update_rows],
            "proxy_rows": [asdict(r) for r in compute_proxy_table()],
        }

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _sample_varied_query_pairs(
    num_vertices: int,
    count: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Generate varied-source (u, v) query pairs with u != v."""
    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    for i in range(count):
        u = i % num_vertices
        v = rng.randrange(num_vertices - 1)
        if v >= u:
            v += 1
        pairs.append((u, v))
    return pairs


def _time_dijkstra_single(
    network: RoadNetwork,
    query_pairs: list[tuple[int, int]],
    repeats: int,
) -> list[float]:
    adj_list = network.to_adjacency_list()
    dijkstra_sssp(adj_list, query_pairs[0][0])
    samples: list[float] = []
    for idx in range(repeats):
        u, v = query_pairs[idx % len(query_pairs)]
        t0 = time.perf_counter_ns()
        res = dijkstra_sssp(adj_list, u)
        path = res.reconstruct_path(v)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if not verify_path(network, path, u, v, res.distances[v]):
            raise AssertionError(f"Dijkstra produced invalid path for ({u}, {v}).")
        samples.append(elapsed_ms)
    return samples


def _time_floyd_preprocess(
    network: RoadNetwork,
    repeats: int,
) -> list[float]:
    matrix = network.to_adjacency_matrix()
    floyd_warshall(matrix)
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        adj_mat = network.to_adjacency_matrix()
        floyd_warshall(adj_mat)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        samples.append(elapsed_ms)
    return samples


def _time_end_to_end_queries(
    network: RoadNetwork,
    query_pairs: list[tuple[int, int]],
    repeats: int,
) -> tuple[float, float, float, float, float, float]:
    d_prep_samples: list[float] = []
    d_query_samples: list[float] = []
    d_total_samples: list[float] = []

    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        adj_list = network.to_adjacency_list()
        t1 = time.perf_counter_ns()
        for u, v in query_pairs:
            res = dijkstra_sssp(adj_list, u)
            res.reconstruct_path(v)
        t2 = time.perf_counter_ns()
        d_prep_samples.append((t1 - t0) / 1_000_000.0)
        d_query_samples.append((t2 - t1) / 1_000_000.0)
        d_total_samples.append((t2 - t0) / 1_000_000.0)

    f_prep_samples: list[float] = []
    f_query_samples: list[float] = []
    f_total_samples: list[float] = []

    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        adj_mat = network.to_adjacency_matrix()
        floyd_res = floyd_warshall(adj_mat)
        t1 = time.perf_counter_ns()
        for u, v in query_pairs:
            floyd_res.query_distance(u, v)
            floyd_res.reconstruct_path(u, v)
        t2 = time.perf_counter_ns()
        f_prep_samples.append((t1 - t0) / 1_000_000.0)
        f_query_samples.append((t2 - t1) / 1_000_000.0)
        f_total_samples.append((t2 - t0) / 1_000_000.0)

    return (
        statistics.median(d_prep_samples),
        statistics.median(d_query_samples),
        statistics.median(d_total_samples),
        statistics.median(f_prep_samples),
        statistics.median(f_query_samples),
        statistics.median(f_total_samples),
    )


def _find_active_route_edge(network: RoadNetwork, incident: int) -> tuple[int, int]:
    plan = dispatch_with_dijkstra(network, incident)
    if plan.to_incident_path and len(plan.to_incident_path) >= 2:
        return plan.to_incident_path[0], plan.to_incident_path[1]
    if plan.to_hospital_path and len(plan.to_hospital_path) >= 2:
        return plan.to_hospital_path[0], plan.to_hospital_path[1]
    return next(iter(network.edges.keys()))


def _benchmark_dynamic_updates(
    network: RoadNetwork,
    repeats: int,
) -> list[DynamicUpdateRow]:
    incident = network.incidents[0]
    baseline = dispatch_with_dijkstra(network, incident)
    target_u, target_v = _find_active_route_edge(network, incident)
    original_w = network.edge_weight(target_u, target_v)
    if original_w is None:
        raise RuntimeError("Expected active edge weight to exist.")

    updates = [
        TrafficUpdate(
            kind=UpdateKind.CONGESTION,
            u=target_u,
            v=target_v,
            new_weight=round(original_w * 4.0 + 10.0, 2),
        ),
        TrafficUpdate(
            kind=UpdateKind.CLOSURE,
            u=target_u,
            v=target_v,
        ),
    ]

    rows: list[DynamicUpdateRow] = []
    for update in updates:
        d_samples: list[float] = []
        f_samples: list[float] = []
        after_minutes = baseline.total_travel_minutes

        for _ in range(repeats):
            net_d = network.copy()
            t0 = time.perf_counter_ns()
            apply_traffic_update(net_d, update)
            d_plan = dispatch_with_dijkstra(net_d, incident)
            t1 = time.perf_counter_ns()
            d_samples.append((t1 - t0) / 1_000_000.0)
            after_minutes = d_plan.total_travel_minutes

            net_f = network.copy()
            t2 = time.perf_counter_ns()
            apply_traffic_update(net_f, update)
            floyd_res, _ = recompute_floyd_after_update(net_f)
            f_plan = dispatch_with_floyd(net_f, floyd_res, incident)
            t3 = time.perf_counter_ns()
            f_samples.append((t3 - t2) / 1_000_000.0)
            if abs(d_plan.total_travel_minutes - f_plan.total_travel_minutes) > 1e-9:
                if not (d_plan.feasible is False and f_plan.feasible is False):
                    raise AssertionError("Mismatch between Dijkstra and Floyd after update.")

        d_med = statistics.median(d_samples)
        f_med = statistics.median(f_samples)
        rows.append(
            DynamicUpdateRow(
                num_vertices=network.num_vertices,
                density=(
                    GraphDensity.SPARSE.value
                    if network.edge_count <= 4 * network.num_vertices
                    else GraphDensity.DENSE.value
                ),
                num_edges=network.edge_count,
                update_kind=update.kind.value,
                incident=incident,
                before_minutes=baseline.total_travel_minutes,
                after_minutes=after_minutes,
                dijkstra_update_answer_ms=d_med,
                floyd_update_answer_ms=f_med,
                speedup_dijkstra_over_floyd=(f_med / d_med if d_med > 0.0 else 0.0),
            )
        )
    return rows


def run_full_benchmarks(
    vertex_sizes: tuple[int, ...] = DEFAULT_VERTEX_SIZES,
    query_counts: tuple[int, ...] = DEFAULT_QUERY_COUNTS,
    seed: int = 42,
    dijkstra_repeats: int = 15,
    floyd_repeats: int = 5,
) -> BenchmarkReportData:
    """Execute complete controlled empirical benchmarks across V, density, Q, and updates."""
    single_run_rows: list[SingleRunSummary] = []
    end_to_end_rows: list[EndToEndQueryRow] = []
    dynamic_update_rows: list[DynamicUpdateRow] = []

    for v in vertex_sizes:
        for density in (GraphDensity.SPARSE, GraphDensity.DENSE):
            net = generate_road_network(v, density=density, seed=seed + v)
            query_pool = _sample_varied_query_pairs(v, max(query_counts), seed=seed + v + 500)

            d_raw = _time_dijkstra_single(net, query_pool, repeats=dijkstra_repeats)
            f_raw = _time_floyd_preprocess(net, repeats=floyd_repeats)
            single_run_rows.append(
                SingleRunSummary(
                    num_vertices=v,
                    density=density.value,
                    num_edges=net.edge_count,
                    dijkstra_single_median_ms=statistics.median(d_raw),
                    floyd_preprocess_median_ms=statistics.median(f_raw),
                    dijkstra_raw_ms=d_raw,
                    floyd_raw_ms=f_raw,
                )
            )

            for q in query_counts:
                q_pairs = query_pool[:q]
                d_prep, d_qry, d_tot, f_prep, f_qry, f_tot = _time_end_to_end_queries(
                    net, q_pairs, repeats=floyd_repeats
                )
                faster = "dijkstra" if d_tot <= f_tot else "floyd_warshall"
                end_to_end_rows.append(
                    EndToEndQueryRow(
                        num_vertices=v,
                        density=density.value,
                        num_edges=net.edge_count,
                        queries=q,
                        dijkstra_prep_ms=d_prep,
                        dijkstra_queries_ms=d_qry,
                        dijkstra_total_ms=d_tot,
                        floyd_prep_ms=f_prep,
                        floyd_queries_ms=f_qry,
                        floyd_total_ms=f_tot,
                        faster_algorithm=faster,
                    )
                )

            dynamic_update_rows.extend(_benchmark_dynamic_updates(net, repeats=floyd_repeats))

    return BenchmarkReportData(
        seed=seed,
        dijkstra_repeats=dijkstra_repeats,
        floyd_repeats=floyd_repeats,
        single_run_rows=single_run_rows,
        end_to_end_rows=end_to_end_rows,
        dynamic_update_rows=dynamic_update_rows,
    )
