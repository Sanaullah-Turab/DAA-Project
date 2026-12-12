"""Matplotlib plots for theoretical vs empirical complexity and update trade-offs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ambulance_routing.benchmark import BenchmarkReportData
from ambulance_routing.complexity import compute_proxy_table


def generate_all_plots(
    data: BenchmarkReportData,
    output_dir: str | Path,
) -> list[Path]:
    """Generate and save all analytical charts to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    saved.append(_plot_runtime_vs_v(data, out / "runtime_vs_v_sparse_dense.png"))
    saved.append(_plot_runtime_vs_e(data, out / "runtime_vs_e.png"))
    saved.append(_plot_end_to_end_vs_q(data, out / "end_to_end_vs_q.png"))
    saved.append(_plot_proxy_vs_empirical(data, out / "proxy_vs_empirical.png"))
    saved.append(_plot_dynamic_updates(data, out / "dynamic_update_tradeoff.png"))
    return saved


def _plot_runtime_vs_v(data: BenchmarkReportData, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, density, title in (
        (axes[0], "sparse", "Sparse Networks (E = 4V)"),
        (axes[1], "dense", "Dense Networks (E = V(V-1)/4)"),
    ):
        rows = sorted(
            [r for r in data.single_run_rows if r.density == density],
            key=lambda r: r.num_vertices,
        )
        vs = [r.num_vertices for r in rows]
        d_ms = [r.dijkstra_single_median_ms for r in rows]
        f_ms = [r.floyd_preprocess_median_ms for r in rows]

        ax.plot(vs, d_ms, marker="o", linewidth=2, label="Dijkstra (1 SSSP query)")
        ax.plot(vs, f_ms, marker="s", linewidth=2, label="Floyd-Warshall (preprocessing)")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Vertices (V)")
        ax.set_xticks(vs)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()

    axes[0].set_ylabel("Median Runtime (ms, log scale)")
    fig.suptitle("Single-Query Dijkstra vs Floyd-Warshall Preprocessing Time")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_runtime_vs_e(data: BenchmarkReportData, path: Path) -> Path:
    rows = sorted(data.single_run_rows, key=lambda r: r.num_edges)
    es = [r.num_edges for r in rows]
    d_ms = [r.dijkstra_single_median_ms for r in rows]
    f_ms = [r.floyd_preprocess_median_ms for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(es, d_ms, s=65, marker="o", label="Dijkstra (1 SSSP query)", zorder=3)
    ax.scatter(es, f_ms, s=65, marker="s", label="Floyd-Warshall (preprocessing)", zorder=3)
    ax.plot(es, d_ms, linewidth=1.2, alpha=0.55)
    ax.plot(es, f_ms, linewidth=1.2, alpha=0.55)
    for r in rows:
        offset_y = -12 if r.density == "dense" else 7
        ax.annotate(
            f"V={r.num_vertices} ({r.density[0].upper()})",
            (r.num_edges, r.dijkstra_single_median_ms),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=7.5,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Execution Time vs Directed Road Segment Count (E)")
    ax.set_xlabel("Directed Edges (E, log scale)")
    ax.set_ylabel("Median Runtime (ms, log scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_end_to_end_vs_q(data: BenchmarkReportData, path: Path) -> Path:
    target_vs = [20, 50, 100, 200]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    flat_axes = [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]

    for ax, v in zip(flat_axes, target_vs):
        for density, ls in (("sparse", "-"), ("dense", "--")):
            rows = sorted(
                [r for r in data.end_to_end_rows if r.num_vertices == v and r.density == density],
                key=lambda r: r.queries,
            )
            qs = [r.queries for r in rows]
            d_tot = [r.dijkstra_total_ms for r in rows]
            f_tot = [r.floyd_total_ms for r in rows]
            ax.plot(qs, d_tot, marker="o", linestyle=ls, label=f"Dijkstra ({density})")
            ax.plot(qs, f_tot, marker="s", linestyle=ls, label=f"Floyd ({density})")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1, 10, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"V = {v} Vertices")
        ax.set_xlabel("Query Volume (Q, varied sources)")
        ax.set_ylabel("End-to-End Time (ms, log)")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle("End-to-End Computational Cost (Preprocessing + Q Queries)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_proxy_vs_empirical(data: BenchmarkReportData, path: Path) -> Path:
    proxies = {
        (r.num_vertices, r.density): r
        for r in compute_proxy_table()
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, density, title in (
        (axes[0], "sparse", "Sparse Networks: Ratio Comparison"),
        (axes[1], "dense", "Dense Networks: Ratio Comparison"),
    ):
        rows = sorted(
            [r for r in data.single_run_rows if r.density == density],
            key=lambda r: r.num_vertices,
        )
        vs = [r.num_vertices for r in rows]
        proxy_ratios = [
            proxies[(r.num_vertices, density)].crossover_queries_q
            for r in rows
        ]
        emp_ratios = [
            r.floyd_preprocess_median_ms / r.dijkstra_single_median_ms
            if r.dijkstra_single_median_ms > 0
            else 0.0
            for r in rows
        ]

        ax.plot(vs, proxy_ratios, marker="o", linewidth=2, label="Asymptotic Proxy Ratio: V^3 / ((V+E)log2 V)")
        ax.plot(vs, emp_ratios, marker="^", linewidth=2, label="Empirical Ratio: Floyd ms / Dijkstra ms")
        ax.set_title(title)
        ax.set_xlabel("Vertices (V)")
        ax.set_xticks(vs)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Break-Even Query Count (Q*)")
    fig.suptitle("Theoretical Proxy Crossover vs Empirical Runtime Crossover")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_dynamic_updates(data: BenchmarkReportData, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, kind, title in (
        (axes[0], "congestion", "Congestion Update (Weight Increase)"),
        (axes[1], "closure", "Road Closure (Edge Removal)"),
    ):
        for density, marker in (("sparse", "o"), ("dense", "s")):
            rows = sorted(
                [
                    r
                    for r in data.dynamic_update_rows
                    if r.update_kind == kind and r.density == density
                ],
                key=lambda r: r.num_vertices,
            )
            vs = [r.num_vertices for r in rows]
            d_ms = [r.dijkstra_update_answer_ms for r in rows]
            f_ms = [r.floyd_update_answer_ms for r in rows]
            ax.plot(vs, d_ms, marker=marker, linestyle="-", label=f"Dijkstra ({density})")
            ax.plot(vs, f_ms, marker=marker, linestyle="--", label=f"Floyd Recompute ({density})")

        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Vertices (V)")
        ax.set_xticks([20, 50, 100, 200])
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Update-to-Answer Runtime (ms, log)")
    fig.suptitle("Dynamic Network Updates: Dijkstra Query vs Full Floyd Recomputation")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
