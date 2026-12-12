"""Command-line interface for emergency dispatch demonstration and benchmarks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ambulance_routing.algorithms import floyd_warshall
from ambulance_routing.benchmark import BenchmarkReportData, run_full_benchmarks
from ambulance_routing.complexity import PROXY_DISCLAIMER, compute_proxy_table
from ambulance_routing.dispatch import (
    TrafficUpdate,
    UpdateKind,
    apply_traffic_update,
    dispatch_with_dijkstra,
    dispatch_with_floyd,
    recompute_floyd_after_update,
)
from ambulance_routing.graph import (
    GraphDensity,
    RoadNetwork,
    generate_road_network,
    generate_unreachable_scenario,
)
from ambulance_routing.plots import generate_all_plots
from ambulance_routing.ui import serve_ui


def export_csv_tables(data: BenchmarkReportData, results_dir: Path) -> None:
    """Write complexity proxy, summary, end-to-end query, and update CSVs."""
    results_dir.mkdir(parents=True, exist_ok=True)

    proxy_rows = compute_proxy_table()
    with (results_dir / "complexity_proxies.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "V", "density", "E", "dijkstra_proxy", "floyd_proxy",
            "dijkstra_q1_proxy", "dijkstra_q10_proxy", "dijkstra_q100_proxy",
            "floyd_q1_proxy", "floyd_q10_proxy", "floyd_q100_proxy",
            "crossover_q",
        ])
        for r in proxy_rows:
            writer.writerow([
                r.num_vertices, r.density, r.num_edges,
                f"{r.dijkstra_single_proxy:.2f}", f"{r.floyd_preprocessing_proxy:.0f}",
                f"{r.dijkstra_q1_proxy:.2f}", f"{r.dijkstra_q10_proxy:.2f}",
                f"{r.dijkstra_q100_proxy:.2f}", f"{r.floyd_q1_proxy:.0f}",
                f"{r.floyd_q10_proxy:.0f}", f"{r.floyd_q100_proxy:.0f}",
                f"{r.crossover_queries_q:.2f}",
            ])

    with (results_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "V", "density", "E", "dijkstra_single_median_ms", "floyd_preprocess_median_ms"
        ])
        for r in data.single_run_rows:
            writer.writerow([
                r.num_vertices, r.density, r.num_edges,
                f"{r.dijkstra_single_median_ms:.4f}", f"{r.floyd_preprocess_median_ms:.4f}",
            ])

    with (results_dir / "end_to_end_queries.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "V", "density", "E", "Q",
            "dijkstra_prep_ms", "dijkstra_queries_ms", "dijkstra_total_ms",
            "floyd_prep_ms", "floyd_queries_ms", "floyd_total_ms",
            "faster_algorithm",
        ])
        for r in data.end_to_end_rows:
            writer.writerow([
                r.num_vertices, r.density, r.num_edges, r.queries,
                f"{r.dijkstra_prep_ms:.4f}", f"{r.dijkstra_queries_ms:.4f}", f"{r.dijkstra_total_ms:.4f}",
                f"{r.floyd_prep_ms:.4f}", f"{r.floyd_queries_ms:.4f}", f"{r.floyd_total_ms:.4f}",
                r.faster_algorithm,
            ])

    with (results_dir / "dynamic_updates.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "V", "density", "E", "update_kind", "incident",
            "before_minutes", "after_minutes",
            "dijkstra_update_answer_ms", "floyd_update_answer_ms",
            "speedup_dijkstra_over_floyd",
        ])
        for r in data.dynamic_update_rows:
            writer.writerow([
                r.num_vertices, r.density, r.num_edges, r.update_kind, r.incident,
                f"{r.before_minutes:.2f}", f"{r.after_minutes:.2f}",
                f"{r.dijkstra_update_answer_ms:.4f}", f"{r.floyd_update_answer_ms:.4f}",
                f"{r.speedup_dijkstra_over_floyd:.2f}",
            ])


def run_demo(network_path: Path | None = None) -> None:
    """Demonstrate dispatch routing, unreachable handling, and traffic updates."""
    if network_path and network_path.exists():
        net = RoadNetwork.load_json(network_path)
    else:
        net = generate_road_network(20, GraphDensity.SPARSE, seed=42)

    print(f"Network: V={net.num_vertices}, E={net.edge_count}")
    print(f"Stations: {net.stations}, Hospitals: {net.hospitals}, Incidents: {net.incidents}")

    floyd = floyd_warshall(net.to_adjacency_matrix())
    incident = net.incidents[0]

    d_plan = dispatch_with_dijkstra(net, incident)
    f_plan = dispatch_with_floyd(net, floyd, incident)
    print(
        f"\n[Dispatch to Incident {incident}] "
        f"Dijkstra travel={d_plan.total_travel_minutes:.2f} min "
        f"(compute={d_plan.compute_time_ms:.4f} ms), path={d_plan.combined_path}"
    )
    print(
        f"[Dispatch to Incident {incident}] "
        f"Floyd    travel={f_plan.total_travel_minutes:.2f} min "
        f"(compute={f_plan.compute_time_ms:.4f} ms), path={f_plan.combined_path}"
    )

    if d_plan.to_incident_path and len(d_plan.to_incident_path) >= 2:
        u, v = d_plan.to_incident_path[0], d_plan.to_incident_path[1]
        old_w = net.edge_weight(u, v) or 1.0
        cong_net = net.copy()
        apply_traffic_update(cong_net, TrafficUpdate(UpdateKind.CONGESTION, u, v, round(old_w * 5.0 + 10.0, 2)))
        d_cong = dispatch_with_dijkstra(cong_net, incident)
        floyd_cong, f_prep_ms = recompute_floyd_after_update(cong_net)
        f_cong = dispatch_with_floyd(cong_net, floyd_cong, incident)
        print(
            f"\n[Congestion on ({u}, {v})] "
            f"Dijkstra={d_cong.total_travel_minutes:.2f} min ({d_cong.compute_time_ms:.4f} ms), "
            f"Floyd={f_cong.total_travel_minutes:.2f} min "
            f"(recompute={f_prep_ms:.4f} ms + lookup={f_cong.compute_time_ms:.4f} ms)"
        )

        close_net = net.copy()
        apply_traffic_update(close_net, TrafficUpdate(UpdateKind.CLOSURE, u, v))
        d_close = dispatch_with_dijkstra(close_net, incident)
        floyd_close, f_close_prep_ms = recompute_floyd_after_update(close_net)
        f_close = dispatch_with_floyd(close_net, floyd_close, incident)
        print(
            f"[Road Closure on ({u}, {v})] "
            f"Dijkstra={d_close.total_travel_minutes:.2f} min ({d_close.compute_time_ms:.4f} ms), "
            f"Floyd={f_close.total_travel_minutes:.2f} min "
            f"(recompute={f_close_prep_ms:.4f} ms + lookup={f_close.compute_time_ms:.4f} ms)"
        )

    unreach_net = generate_unreachable_scenario(seed=99)
    unreach_inc = unreach_net.incidents[-1]
    unreach_plan = dispatch_with_dijkstra(unreach_net, unreach_inc)
    print(
        f"\n[Unreachable Incident {unreach_inc}] "
        f"feasible={unreach_plan.feasible}, status={unreach_plan.status.value}"
    )


def run_benchmark_cli(results_dir: Path, seed: int) -> None:
    """Execute full benchmarks, export CSV/JSON/plots, and print summary."""
    print(PROXY_DISCLAIMER)
    data = run_full_benchmarks(seed=seed)
    data.save_json(results_dir / "raw_timings.json")
    export_csv_tables(data, results_dir)
    plots = generate_all_plots(data, results_dir / "plots")

    print("\nMeasured Single-Query Dijkstra vs Floyd Preprocessing (Median ms):")
    for r in data.single_run_rows:
        print(
            f"V={r.num_vertices:3d} | {r.density:6s} | E={r.num_edges:4d} | "
            f"Dijkstra={r.dijkstra_single_median_ms:8.4f} ms | "
            f"Floyd={r.floyd_preprocess_median_ms:9.4f} ms"
        )
    print(f"\nSaved raw timings, CSVs, and {len(plots)} plots to {results_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Emergency Ambulance Route Optimization Simulator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run interactive dispatch and update demo")
    demo_cmd.add_argument(
        "--network",
        type=Path,
        default=Path("data/sample_city_network.json"),
        help="Path to sample network JSON file",
    )

    bench_cmd = sub.add_parser("benchmark", help="Run full empirical benchmarks and plots")
    bench_cmd.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for CSVs, JSON, and PNG plots",
    )
    bench_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    ui_cmd = sub.add_parser("ui", help="Launch local web UI for interactive demo")
    ui_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    ui_cmd.add_argument("--port", type=int, default=8050, help="Bind port")
    ui_cmd.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing benchmark CSVs and plots",
    )
    ui_cmd.add_argument("--open", action="store_true", help="Open UI in default browser")

    args = parser.parse_args()
    if args.command == "demo":
        run_demo(args.network)
    elif args.command == "benchmark":
        run_benchmark_cli(args.results_dir, args.seed)
    elif args.command == "ui":
        serve_ui(
            host=args.host,
            port=args.port,
            results_dir=args.results_dir,
            open_browser=args.open,
        )


if __name__ == "__main__":
    main()
