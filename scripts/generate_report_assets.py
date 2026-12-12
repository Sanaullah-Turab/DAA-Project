"""Generate reproducible sample dataset, benchmark CSVs, raw timings, and plots."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ambulance_routing.benchmark import run_full_benchmarks
from ambulance_routing.city_demo import build_lahore_demo_network, generate_demo_figures
from ambulance_routing.cli import export_csv_tables
from ambulance_routing.complexity import compute_proxy_table
from ambulance_routing.graph import GraphDensity, generate_road_network
from ambulance_routing.plots import generate_all_plots


def main() -> None:
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    plots_dir = results_dir / "plots"

    sample_net = generate_road_network(
        num_vertices=20,
        density=GraphDensity.SPARSE,
        seed=42,
        num_stations=3,
        num_hospitals=2,
        num_incidents=4,
    )
    sample_net.save_json(data_dir / "sample_city_network.json")
    lahore_net = build_lahore_demo_network()
    lahore_net.save_json(data_dir / "lahore_emergency_network.json")

    benchmark_data = run_full_benchmarks(seed=42, dijkstra_repeats=15, floyd_repeats=5)
    benchmark_data.save_json(results_dir / "raw_timings.json")
    export_csv_tables(benchmark_data, results_dir)
    generate_all_plots(benchmark_data, plots_dir)
    generate_demo_figures(plots_dir)

    proxies = {
        (r.num_vertices, r.density): r
        for r in compute_proxy_table()
    }
    print("=== REQUIRED ANALYSIS TABLE ===")
    for row in benchmark_data.single_run_rows:
        p = proxies[(row.num_vertices, row.density)]
        print(
            f"V={row.num_vertices:3d} | {row.density:6s} | E={row.num_edges:4d} | "
            f"D_proxy={p.dijkstra_single_proxy:10.2f} | "
            f"F_proxy={p.floyd_preprocessing_proxy:10.0f} | "
            f"D_ms={row.dijkstra_single_median_ms:8.4f} | "
            f"F_ms={row.floyd_preprocess_median_ms:9.4f}"
        )


if __name__ == "__main__":
    main()
