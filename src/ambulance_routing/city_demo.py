"""Original Lahore Metro schematic road network and visual demonstration figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from ambulance_routing.algorithms import FloydResult, dijkstra_sssp, floyd_warshall
from ambulance_routing.dispatch import (
    DispatchPlan,
    TrafficUpdate,
    UpdateKind,
    apply_traffic_update,
    dispatch_with_dijkstra,
    dispatch_with_floyd,
    recompute_floyd_after_update,
)
from ambulance_routing.graph import NodeRole, RoadNetwork


def build_lahore_demo_network() -> RoadNetwork:
    """Create a 12-node schematic Lahore emergency road network with coordinates."""
    roles = {
        0: NodeRole.STATION,
        1: NodeRole.STATION,
        2: NodeRole.STATION,
        3: NodeRole.HOSPITAL,
        4: NodeRole.HOSPITAL,
        5: NodeRole.INCIDENT,
        6: NodeRole.INCIDENT,
        7: NodeRole.INCIDENT,
        8: NodeRole.INTERSECTION,
        9: NodeRole.INTERSECTION,
        10: NodeRole.INTERSECTION,
        11: NodeRole.INTERSECTION,
    }
    names = {
        0: "Gulberg Station",
        1: "Model Town Station",
        2: "Shadman Station",
        3: "Services Hospital",
        4: "Jinnah Hospital",
        5: "Liberty Incident",
        6: "Thokar Incident",
        7: "Mall Road Incident",
        8: "Kalma Chowk",
        9: "Canal Bank",
        10: "Mozang Chungi",
        11: "Barkat Market",
    }
    positions = {
        0: (140.0, 160.0),
        1: (155.0, 470.0),
        2: (490.0, 100.0),
        3: (860.0, 180.0),
        4: (850.0, 465.0),
        5: (520.0, 280.0),
        6: (345.0, 490.0),
        7: (675.0, 130.0),
        8: (335.0, 275.0),
        9: (495.0, 415.0),
        10: (690.0, 285.0),
        11: (660.0, 465.0),
    }
    edges = {
        (0, 8): 4.0,
        (0, 2): 7.0,
        (1, 6): 5.0,
        (1, 8): 8.0,
        (2, 7): 5.0,
        (2, 8): 6.0,
        (8, 5): 3.0,
        (8, 9): 5.0,
        (6, 9): 4.0,
        (6, 11): 7.0,
        (7, 5): 5.0,
        (7, 3): 6.0,
        (7, 2): 6.0,
        (5, 10): 3.0,
        (5, 9): 4.0,
        (5, 8): 4.0,
        (9, 5): 4.0,
        (9, 10): 4.0,
        (9, 11): 4.0,
        (9, 6): 5.0,
        (10, 3): 4.0,
        (10, 4): 6.0,
        (10, 7): 5.0,
        (11, 4): 5.0,
        (11, 10): 5.0,
        (3, 10): 5.0,
        (4, 11): 6.0,
    }
    return RoadNetwork(
        num_vertices=12,
        node_roles=roles,
        node_names=names,
        edges=edges,
        node_positions=positions,
    )


def _edge_pairs_from_path(path: list[int] | None) -> set[tuple[int, int]]:
    if not path or len(path) < 2:
        return set()
    return {(path[i], path[i + 1]) for i in range(len(path) - 1)}


def _station_and_hospital_times(
    network: RoadNetwork,
    incident: int,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    adj = network.to_adjacency_list()
    station_rows: list[tuple[str, float]] = []
    for s in network.stations:
        res = dijkstra_sssp(adj, s, target=incident)
        station_rows.append((network.node_names[s], res.distances[incident]))
    from_inc = dijkstra_sssp(adj, incident)
    hospital_rows: list[tuple[str, float]] = []
    for h in network.hospitals:
        hospital_rows.append((network.node_names[h], from_inc.distances[h]))
    return station_rows, hospital_rows


def render_city_route_figure(
    network: RoadNetwork,
    plan: DispatchPlan,
    title: str,
    output_path: str | Path,
    congested_edges: tuple[tuple[int, int], ...] = (),
    closed_edges: tuple[tuple[int, int], ...] = (),
) -> Path:
    """Render schematic city route graph and candidate station/hospital travel-time bars."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_stn = fig.add_subplot(gs[0, 1])
    ax_hosp = fig.add_subplot(gs[1, 1])

    leg1_edges = _edge_pairs_from_path(plan.to_incident_path)
    leg2_edges = _edge_pairs_from_path(plan.to_hospital_path)
    congested_set = set(congested_edges)

    pos = network.node_positions
    for (u, v), w in network.edges.items():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        if (u, v) in leg1_edges:
            color, lw, alpha, rad = "#d97706", 2.8, 0.95, 0.08
        elif (u, v) in leg2_edges:
            color, lw, alpha, rad = "#059669", 2.8, 0.95, 0.08
        elif (u, v) in congested_set:
            color, lw, alpha, rad = "#dc2626", 2.2, 0.85, 0.12
        else:
            color, lw, alpha, rad = "#94a3b8", 1.1, 0.45, 0.08

        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=lw,
            color=color,
            alpha=alpha,
            shrinkA=14,
            shrinkB=14,
            zorder=2 if (u, v) in (leg1_edges | leg2_edges | congested_set) else 1,
        )
        ax_map.add_patch(arrow)

        if (u, v) in (leg1_edges | leg2_edges | congested_set) or u < v or (v, u) not in network.edges:
            mx = (x1 + x2) / 2.0 + (y2 - y1) * 0.06
            my = (y1 + y2) / 2.0 - (x2 - x1) * 0.06
            ax_map.text(
                mx,
                my,
                f"{w:.0f}m",
                fontsize=7.2,
                color="#b91c1c" if (u, v) in congested_set else "#334155",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                zorder=3,
            )

    for (u, v) in closed_edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax_map.plot([x1, x2], [y1, y2], linestyle="--", color="#ef4444", linewidth=2.0, alpha=0.85, zorder=2)
        ax_map.text(
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            "CLOSED",
            fontsize=7,
            color="white",
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#dc2626", "edgecolor": "none"},
            zorder=4,
        )

    role_colors = {
        NodeRole.STATION: "#2563eb",
        NodeRole.HOSPITAL: "#16a34a",
        NodeRole.INCIDENT: "#dc2626",
        NodeRole.INTERSECTION: "#475569",
    }
    for v in range(network.num_vertices):
        x, y = pos[v]
        role = network.node_roles[v]
        c = role_colors[role]
        size = 300 if v in (plan.station, plan.incident, plan.hospital) else 200
        edge_col = "#0f172a" if v in (plan.station, plan.incident, plan.hospital) else "white"
        ax_map.scatter([x], [y], s=size, color=c, edgecolors=edge_col, linewidths=1.8, zorder=5)
        ax_map.text(x, y, str(v), color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=6)
        ax_map.text(x, y - 28, network.node_names[v], fontsize=7.8, ha="center", va="top", color="#0f172a", zorder=6)

    ax_map.set_xlim(40, 960)
    ax_map.set_ylim(545, 40)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_title(title, fontsize=10.5, fontweight="bold")
    for spine in ax_map.spines.values():
        spine.set_edgecolor("#cbd5e1")

    stn_rows, hosp_rows = _station_and_hospital_times(network, plan.incident)
    stn_names = [r[0].replace(" Station", "") for r in stn_rows]
    stn_vals = [r[1] if r[1] < 1e9 else 0.0 for r in stn_rows]
    stn_cols = ["#d97706" if network.node_names[plan.station] == r[0] else "#cbd5e1" for r in stn_rows]
    ax_stn.barh(stn_names, stn_vals, color=stn_cols)
    ax_stn.set_title("Station -> Incident (min)", fontsize=9.5)
    ax_stn.set_xlabel("Minutes")
    ax_stn.grid(axis="x", linestyle="--", alpha=0.4)

    hosp_names = [r[0].replace(" Hospital", "") for r in hosp_rows]
    hosp_vals = [r[1] if r[1] < 1e9 else 0.0 for r in hosp_rows]
    hosp_cols = ["#059669" if network.node_names[plan.hospital] == r[0] else "#cbd5e1" for r in hosp_rows]
    ax_hosp.barh(hosp_names, hosp_vals, color=hosp_cols)
    ax_hosp.set_title("Incident -> Hospital (min)", fontsize=9.5)
    ax_hosp.set_xlabel("Minutes")
    ax_hosp.grid(axis="x", linestyle="--", alpha=0.4)

    route_str = " -> ".join(network.node_names[n] for n in (plan.combined_path or []))
    fig.suptitle(
        f"Total Travel Time: {plan.total_travel_minutes:.1f} min | Route: {route_str}",
        fontsize=10,
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def render_floyd_heatmap_figure(
    network: RoadNetwork,
    floyd_result: FloydResult,
    output_path: str | Path,
    highlight_leg1: tuple[int, int] | None = None,
    highlight_leg2: tuple[int, int] | None = None,
) -> Path:
    """Render Floyd-Warshall all-pairs shortest-path travel-time heatmap."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = network.num_vertices
    mat = floyd_result.distances
    labels = [f"{v}: {network.node_names[v].split()[0]}" for v in range(n)]

    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(mat, cmap="YlGnBu")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Shortest Travel Time (min)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Destination Vertex")
    ax.set_ylabel("Source Vertex")
    ax.set_title("Floyd-Warshall All-Pairs Shortest Travel Time Matrix (Lahore Demo)")

    max_val = max(val for row in mat for val in row if val < 1e9)
    for i in range(n):
        for j in range(n):
            val = mat[i][j]
            txt = "inf" if val >= 1e9 else f"{val:.0f}"
            txt_color = "white" if (val < 1e9 and val > max_val * 0.55) else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=7.5)

    for cell, color in ((highlight_leg1, "#d97706"), (highlight_leg2, "#059669")):
        if cell is not None:
            r, c = cell
            rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=color, linewidth=2.6)
            ax.add_patch(rect)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_demo_figures(plots_dir: str | Path) -> list[Path]:
    """Generate baseline route, Floyd heatmap, and congestion/closure detour diagrams."""
    out_dir = Path(plots_dir)
    base_net = build_lahore_demo_network()
    incident = 5
    floyd_base = floyd_warshall(base_net.to_adjacency_matrix())
    plan_base = dispatch_with_floyd(base_net, floyd_base, incident)

    dyn_net = base_net.copy()
    apply_traffic_update(dyn_net, TrafficUpdate(UpdateKind.CONGESTION, 0, 8, new_weight=20.0))
    apply_traffic_update(dyn_net, TrafficUpdate(UpdateKind.CLOSURE, 5, 10))
    floyd_dyn, _ = recompute_floyd_after_update(dyn_net)
    plan_dyn = dispatch_with_dijkstra(dyn_net, incident)

    return [
        render_city_route_figure(
            base_net,
            plan_base,
            "Baseline Optimal Dispatch (Lahore Metro Network)",
            out_dir / "demo_baseline_routes.png",
        ),
        render_floyd_heatmap_figure(
            base_net,
            floyd_base,
            out_dir / "demo_floyd_matrix.png",
            highlight_leg1=(plan_base.station, incident) if plan_base.station is not None else None,
            highlight_leg2=(incident, plan_base.hospital) if plan_base.hospital is not None else None,
        ),
        render_city_route_figure(
            dyn_net,
            plan_dyn,
            "Dynamic Reroute After Congestion (0->8) and Closure (5->10)",
            out_dir / "demo_dynamic_reroute.png",
            congested_edges=((0, 8),),
            closed_edges=((5, 10),),
        ),
    ]
