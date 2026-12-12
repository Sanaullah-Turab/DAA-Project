"""Minimal modern local web UI for interactive ambulance dispatch demonstration."""

from __future__ import annotations

import csv
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse
import webbrowser

from ambulance_routing.algorithms import DijkstraResult, FloydResult, dijkstra_sssp, floyd_warshall
from ambulance_routing.city_demo import build_lahore_demo_network
from ambulance_routing.complexity import PROXY_DISCLAIMER, compute_proxy_table
from ambulance_routing.dispatch import (
    DispatchPlan,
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


def _ensure_positions(network: RoadNetwork) -> dict[int, tuple[float, float]]:
    if len(network.node_positions) == network.num_vertices:
        return dict(network.node_positions)
    cx, cy = 480.0, 270.0
    rx, ry = 360.0, 195.0
    positions: dict[int, tuple[float, float]] = {}
    for idx in range(network.num_vertices):
        angle = (2.0 * math.pi * idx) / network.num_vertices - (math.pi / 2.0)
        positions[idx] = (
            round(cx + rx * math.cos(angle), 1),
            round(cy + ry * math.sin(angle), 1),
        )
    return positions


def _settle_order_rows(network: RoadNetwork, res: DijkstraResult) -> list[dict[str, Any]]:
    reachable = [
        (dist, 0 if vid == res.source else 1, vid)
        for vid, dist in enumerate(res.distances)
        if not math.isinf(dist)
    ]
    reachable.sort()
    rows: list[dict[str, Any]] = []
    for step, (dist, _, vid) in enumerate(reachable, start=1):
        parent_id = res.parents[vid]
        rows.append({
            "step": step,
            "node_id": vid,
            "node": f"{vid}: {network.node_names[vid]}",
            "time_min": round(dist, 2),
            "reached_from": (
                "Source"
                if parent_id is None
                else f"{parent_id}: {network.node_names[parent_id]}"
            ),
        })
    return rows


def _plan_to_dict(network: RoadNetwork, plan: DispatchPlan) -> dict[str, Any]:
    def _fmt_min(val: float) -> float | None:
        return None if math.isinf(val) else round(val, 4)

    return {
        "algorithm": plan.algorithm,
        "status": plan.status.value,
        "feasible": plan.feasible,
        "station": plan.station,
        "station_name": network.node_names[plan.station] if plan.station is not None else None,
        "incident": plan.incident,
        "incident_name": network.node_names[plan.incident],
        "hospital": plan.hospital,
        "hospital_name": network.node_names[plan.hospital] if plan.hospital is not None else None,
        "to_incident_minutes": _fmt_min(plan.to_incident_minutes),
        "to_hospital_minutes": _fmt_min(plan.to_hospital_minutes),
        "total_travel_minutes": _fmt_min(plan.total_travel_minutes),
        "to_incident_path": plan.to_incident_path,
        "to_hospital_path": plan.to_hospital_path,
        "combined_path": plan.combined_path,
        "combined_names": (
            [network.node_names[v] for v in plan.combined_path]
            if plan.combined_path
            else None
        ),
        "compute_time_ms": round(plan.compute_time_ms, 4),
    }


class DemoSessionState:
    """Thread-safe simulator state managing network scenarios, updates, and Floyd cache."""

    def __init__(self, results_dir: Path) -> None:
        self._lock = threading.Lock()
        self.results_dir = results_dir
        self.scenario = "lahore"
        self.network: RoadNetwork = build_lahore_demo_network()
        self.floyd_result: FloydResult = floyd_warshall(self.network.to_adjacency_matrix())
        self.last_floyd_prep_ms: float = 0.0
        self.congested_edges: list[tuple[int, int]] = []
        self.closed_edges: list[tuple[int, int]] = []
        self._init_scenario("lahore")

    def _init_scenario(self, scenario: str) -> None:
        self.scenario = scenario
        if scenario == "lahore":
            self.network = build_lahore_demo_network()
        elif scenario == "sparse20":
            self.network = generate_road_network(20, GraphDensity.SPARSE, seed=42)
        elif scenario == "unreachable":
            self.network = generate_unreachable_scenario(seed=99)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
        self.floyd_result, self.last_floyd_prep_ms = recompute_floyd_after_update(self.network)
        self.congested_edges = []
        self.closed_edges = []

    def reset(self, scenario: str | None = None) -> dict[str, Any]:
        with self._lock:
            target = scenario if scenario is not None else self.scenario
            self._init_scenario(target)
            return self._snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        positions = _ensure_positions(self.network)
        nodes = [
            {
                "id": v,
                "name": self.network.node_names[v],
                "role": self.network.node_roles[v].value,
                "x": positions[v][0],
                "y": positions[v][1],
            }
            for v in range(self.network.num_vertices)
        ]
        edges = [
            {
                "u": u,
                "v": v,
                "u_name": self.network.node_names[u],
                "v_name": self.network.node_names[v],
                "weight": w,
                "congested": [u, v] in [list(e) for e in self.congested_edges],
            }
            for (u, v), w in sorted(self.network.edges.items())
        ]
        matrix = [
            [None if math.isinf(val) else round(val, 2) for val in row]
            for row in self.floyd_result.distances
        ]
        return {
            "scenario": self.scenario,
            "num_vertices": self.network.num_vertices,
            "edge_count": self.network.edge_count,
            "stations": self.network.stations,
            "hospitals": self.network.hospitals,
            "incidents": self.network.incidents,
            "nodes": nodes,
            "edges": edges,
            "congested_edges": [list(e) for e in self.congested_edges],
            "closed_edges": [list(e) for e in self.closed_edges],
            "floyd_prep_ms": round(self.last_floyd_prep_ms, 4),
            "floyd_matrix": matrix,
        }

    def run_dispatch(
        self,
        incident: int,
        station: int | None = None,
        hospital: int | None = None,
        require_hospital: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            d_plan = dispatch_with_dijkstra(
                self.network,
                incident=incident,
                station=station,
                hospital=hospital,
                require_hospital=require_hospital,
            )
            f_plan = dispatch_with_floyd(
                self.network,
                self.floyd_result,
                incident=incident,
                station=station,
                hospital=hospital,
                require_hospital=require_hospital,
            )

            adj = self.network.to_adjacency_list()
            station_candidates = []
            station_results: dict[int, DijkstraResult] = {}
            for s in self.network.stations:
                res = dijkstra_sssp(adj, s)
                station_results[s] = res
                dist_val = res.distances[incident]
                station_candidates.append({
                    "id": s,
                    "name": self.network.node_names[s],
                    "minutes": None if math.isinf(dist_val) else round(dist_val, 2),
                })

            from_inc = dijkstra_sssp(adj, incident)
            hospital_candidates = []
            for h in self.network.hospitals:
                dist_val = from_inc.distances[h]
                hospital_candidates.append({
                    "id": h,
                    "name": self.network.node_names[h],
                    "minutes": None if math.isinf(dist_val) else round(dist_val, 2),
                })

            from_station_settle = (
                _settle_order_rows(
                    self.network,
                    station_results.get(d_plan.station) or dijkstra_sssp(adj, d_plan.station),
                )
                if d_plan.station is not None
                else []
            )
            from_incident_settle = (
                _settle_order_rows(self.network, from_inc)
                if require_hospital and d_plan.station is not None
                else []
            )

            return {
                "dijkstra": _plan_to_dict(self.network, d_plan),
                "floyd": _plan_to_dict(self.network, f_plan),
                "floyd_prep_ms": round(self.last_floyd_prep_ms, 4),
                "station_candidates": station_candidates,
                "hospital_candidates": hospital_candidates,
                "settle_order": {
                    "from_station": from_station_settle,
                    "from_incident": from_incident_settle,
                },
            }

    def apply_update(
        self,
        kind: str,
        u: int,
        v: int,
        new_weight: float | None = None,
        delta_minutes: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            update_kind = UpdateKind(kind)
            if update_kind == UpdateKind.CONGESTION:
                cur_w = self.network.edge_weight(u, v)
                if cur_w is None:
                    raise KeyError(f"Road ({u}, {v}) does not exist or is already closed.")
                target_w = (
                    float(new_weight)
                    if new_weight is not None
                    else round(cur_w + float(delta_minutes or 15.0), 2)
                )
                apply_traffic_update(self.network, TrafficUpdate(UpdateKind.CONGESTION, u, v, target_w))
                if (u, v) not in self.congested_edges:
                    self.congested_edges.append((u, v))
            else:
                apply_traffic_update(self.network, TrafficUpdate(UpdateKind.CLOSURE, u, v))
                if (u, v) in self.congested_edges:
                    self.congested_edges.remove((u, v))
                if (u, v) not in self.closed_edges:
                    self.closed_edges.append((u, v))

            self.floyd_result, self.last_floyd_prep_ms = recompute_floyd_after_update(self.network)
            snap = self._snapshot()
            snap["recompute_floyd_ms"] = round(self.last_floyd_prep_ms, 4)
            return snap


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_benchmark_payload(results_dir: Path) -> dict[str, Any]:
    """Read exported benchmark tables and list available plot files."""
    plots_dir = results_dir / "plots"
    plot_files = sorted(p.name for p in plots_dir.glob("*.png")) if plots_dir.exists() else []
    proxies = [asdict(r) for r in compute_proxy_table()]
    return {
        "disclaimer": PROXY_DISCLAIMER,
        "proxies": proxies,
        "summary": _read_csv_rows(results_dir / "benchmark_summary.csv"),
        "end_to_end": _read_csv_rows(results_dir / "end_to_end_queries.csv"),
        "dynamic_updates": _read_csv_rows(results_dir / "dynamic_updates.csv"),
        "plots": plot_files,
    }


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Emergency Ambulance Route Optimizer</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #0f172a;
      --blue: #2563eb;
      --green: #059669;
      --amber: #d97706;
      --red: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .brand h1 { margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: -0.01em; }
    .brand p { margin: 2px 0 0; font-size: 0.8rem; color: var(--muted); }
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .tab-btn.active {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }
    main { max-width: 1380px; margin: 0 auto; padding: 20px 24px 40px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .layout {
      display: grid;
      grid-template-columns: 330px 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 980px) {
      .layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 0.92rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }
    .stack { display: flex; flex-direction: column; gap: 14px; }
    .field { display: flex; flex-direction: column; gap: 5px; margin-bottom: 10px; }
    .field label { font-size: 0.8rem; font-weight: 600; color: #334155; }
    select, input[type="number"] {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 0.86rem;
      background: #ffffff;
      color: var(--text);
    }
    .check-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.85rem;
      margin: 8px 0 12px;
      color: #334155;
    }
    .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    button.primary {
      width: 100%;
      padding: 9px 12px;
      border: none;
      border-radius: 8px;
      background: var(--blue);
      color: #ffffff;
      font-weight: 600;
      font-size: 0.86rem;
      cursor: pointer;
    }
    button.primary:hover { background: #1d4ed8; }
    button.warn {
      padding: 8px 10px;
      border: 1px solid #fdba74;
      border-radius: 8px;
      background: #fff7ed;
      color: #c2410c;
      font-weight: 600;
      font-size: 0.82rem;
      cursor: pointer;
    }
    button.danger {
      padding: 8px 10px;
      border: 1px solid #fca5a5;
      border-radius: 8px;
      background: #fef2f2;
      color: #b91c1c;
      font-weight: 600;
      font-size: 0.82rem;
      cursor: pointer;
    }
    button.ghost {
      width: 100%;
      margin-top: 8px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #f8fafc;
      color: #334155;
      font-weight: 600;
      font-size: 0.82rem;
      cursor: pointer;
    }
    .svg-wrap {
      width: 100%;
      overflow: hidden;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #fcfdff;
    }
    svg { width: 100%; height: auto; display: block; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-top: 10px;
      font-size: 0.78rem;
      color: #475569;
    }
    .dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 999px;
      margin-right: 5px;
      vertical-align: middle;
    }
    .results-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }
    .metric-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      background: #ffffff;
    }
    .metric-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }
    .badge {
      font-size: 0.72rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 999px;
      text-transform: uppercase;
    }
    .badge.ok { background: #dcfce7; color: #166534; }
    .badge.err { background: #fee2e2; color: #991b1b; }
    .kpi-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 10px;
    }
    .kpi {
      background: #f8fafc;
      border-radius: 8px;
      padding: 8px 10px;
    }
    .kpi span { display: block; font-size: 0.72rem; color: var(--muted); }
    .kpi strong { font-size: 1.05rem; font-variant-numeric: tabular-nums; }
    .route-box {
      font-size: 0.8rem;
      background: #f8fafc;
      padding: 8px 10px;
      border-radius: 8px;
      color: #1e293b;
      word-break: break-word;
    }
    .bars-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }
    @media (max-width: 720px) { .bars-grid { grid-template-columns: 1fr; } }
    .bar-item { margin-bottom: 8px; }
    .bar-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.8rem;
      margin-bottom: 3px;
      font-variant-numeric: tabular-nums;
    }
    .bar-track {
      height: 8px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 999px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
      font-variant-numeric: tabular-nums;
    }
    th, td {
      border-bottom: 1px solid var(--border);
      padding: 7px 8px;
      text-align: right;
    }
    th:first-child, td:first-child,
    th.left, td.left { text-align: left; }
    th { background: #f8fafc; color: #334155; font-weight: 700; position: sticky; top: 0; }
    .table-scroll { max-height: 360px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
    .matrix-cell { text-align: center !important; font-size: 0.74rem; padding: 5px; }
    .notice {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      color: #1e3a8a;
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 0.84rem;
      margin-bottom: 14px;
    }
    .plots-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 16px;
    }
    .plot-card img { width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); }
    pre {
      background: #0f172a;
      color: #e2e8f0;
      padding: 12px;
      border-radius: 8px;
      font-size: 0.78rem;
      overflow-x: auto;
      margin: 0;
    }
    .events-list { font-size: 0.78rem; color: #475569; margin-top: 8px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Emergency Ambulance Route Optimizer</h1>
      <p>DAA Complex Computing Problem | Sanaullah Turab (01-136242-026) &amp; Uzair Attiq (01-136242-029)</p>
    </div>
    <nav class="tabs">
      <button class="tab-btn active" data-tab="sim">Dispatch Simulator</button>
      <button class="tab-btn" data-tab="matrix">Floyd Matrix &amp; Algorithms</button>
      <button class="tab-btn" data-tab="bench">Complexity &amp; Benchmarks</button>
    </nav>
  </header>

  <main>
    <section id="tab-sim" class="tab-panel active">
      <div class="layout">
        <div class="stack">
          <div class="card">
            <h2>Network &amp; Dispatch</h2>
            <div class="field">
              <label for="scenario-select">City / Graph Scenario</label>
              <select id="scenario-select">
                <option value="lahore">Lahore Metro Network (12 nodes)</option>
                <option value="sparse20">Synthetic Sparse Network (V=20, E=80)</option>
                <option value="unreachable">Unreachable Incident Test (V=20)</option>
              </select>
            </div>
            <div class="field">
              <label for="incident-select">Emergency Incident Location</label>
              <select id="incident-select"></select>
            </div>
            <div class="field">
              <label for="algo-select">Routing View</label>
              <select id="algo-select">
                <option value="both">Compare Dijkstra vs Floyd-Warshall</option>
                <option value="dijkstra">Dijkstra Only (Greedy Min-Heap)</option>
                <option value="floyd">Floyd-Warshall Only (DP Table)</option>
              </select>
            </div>
            <div class="field">
              <label for="station-select">Ambulance Station</label>
              <select id="station-select"></select>
            </div>
            <div class="field">
              <label for="hospital-select">Destination Hospital</label>
              <select id="hospital-select"></select>
            </div>
            <label class="check-row">
              <input type="checkbox" id="require-hospital" checked />
              Include onward transport to hospital
            </label>
            <button class="primary" id="btn-dispatch">Compute Shortest Dispatch Route</button>
          </div>

          <div class="card">
            <h2>Dynamic Traffic &amp; Closures</h2>
            <div class="field">
              <label for="edge-select">Road Segment (u -&gt; v)</label>
              <select id="edge-select"></select>
            </div>
            <div class="field">
              <label for="congestion-delta">Congestion Penalty (+ minutes)</label>
              <input type="number" id="congestion-delta" min="1" max="120" value="16" />
            </div>
            <div class="btn-row">
              <button class="warn" id="btn-congestion">Add Traffic Jam</button>
              <button class="danger" id="btn-closure">Close Road</button>
            </div>
            <button class="ghost" id="btn-reset">Reset Road Network</button>
            <div class="events-list" id="events-summary">No active road disruptions.</div>
          </div>
        </div>

        <div class="stack">
          <div class="card">
            <h2>Interactive Road Network Map</h2>
            <div class="svg-wrap">
              <svg id="graph-svg" viewBox="0 0 960 545"></svg>
            </div>
            <div class="legend">
              <span><i class="dot" style="background:#2563eb"></i>Station</span>
              <span><i class="dot" style="background:#059669"></i>Hospital</span>
              <span><i class="dot" style="background:#dc2626"></i>Incident</span>
              <span><i class="dot" style="background:#475569"></i>Intersection</span>
              <span><i class="dot" style="background:#d97706"></i>Leg 1 (Station -&gt; Incident)</span>
              <span><i class="dot" style="background:#10b981"></i>Leg 2 (Incident -&gt; Hospital)</span>
              <span><i class="dot" style="background:#ef4444"></i>Closed / Congested</span>
            </div>
          </div>

          <div class="results-grid" id="dispatch-cards"></div>

          <div class="bars-grid">
            <div class="card">
              <h2>Candidate Stations to Incident</h2>
              <div id="station-bars"></div>
            </div>
            <div class="card">
              <h2>Incident to Candidate Hospitals</h2>
              <div id="hospital-bars"></div>
            </div>
          </div>

          <div class="card">
            <h2>How Dijkstra Settled Nodes</h2>
            <div class="bars-grid">
              <div>
                <h3 style="margin:0 0 8px;font-size:0.84rem;color:#334155;">From Dispatch Station</h3>
                <div class="table-scroll" id="settle-station-wrap"></div>
              </div>
              <div>
                <h3 style="margin:0 0 8px;font-size:0.84rem;color:#334155;">From Incident</h3>
                <div class="table-scroll" id="settle-incident-wrap"></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section id="tab-matrix" class="tab-panel">
      <div class="stack">
        <div class="card">
          <h2>Live Floyd-Warshall All-Pairs Shortest Travel Time Matrix (Minutes)</h2>
          <p style="font-size:0.83rem;color:#475569;margin-top:0;">
            INF means no directed road path exists from the row node to the column node.
            Updates automatically after congestion or road-closure recomputation. Highlighted cells indicate the active dispatch legs.
          </p>
          <div class="table-scroll" id="floyd-matrix-container"></div>
        </div>
        <div class="results-grid">
          <div class="card">
            <h2>Dijkstra (Greedy): O((V + E) log V)</h2>
            <pre>DIJKSTRA(AdjList, source):
  dist[v] = INF, parent[v] = NULL
  dist[source] = 0; push (0, source) into min_heap
  while min_heap not empty:
    (d, u) = pop_min(min_heap)
    if d &gt; dist[u]: continue
    for (v, w) in AdjList[u]:
      if d + w &lt; dist[v]:
        dist[v] = d + w; parent[v] = u
        push (dist[v], v) into min_heap</pre>
          </div>
          <div class="card">
            <h2>Floyd-Warshall (Dynamic Programming): O(V^3)</h2>
            <pre>FLOYD_WARSHALL(AdjMatrix, V):
  dist = copy(AdjMatrix); init next_hop
  for k = 0 to V - 1:
    for i = 0 to V - 1:
      if dist[i][k] == INF: continue
      for j = 0 to V - 1:
        if dist[i][k] + dist[k][j] &lt; dist[i][j]:
          dist[i][j] = dist[i][k] + dist[k][j]
          next_hop[i][j] = next_hop[i][k]</pre>
          </div>
        </div>
      </div>
    </section>

    <section id="tab-bench" class="tab-panel">
      <div class="stack">
        <div class="notice" id="proxy-disclaimer"></div>
        <div class="card">
          <h2>Required Analysis Table: Proxies &amp; Median Runtimes</h2>
          <div class="table-scroll" id="required-table-wrap"></div>
        </div>
        <div class="card">
          <h2>End-to-End Workload Comparison (Q = 1, 10, 100 Varied Sources)</h2>
          <div class="table-scroll" id="e2e-table-wrap"></div>
        </div>
        <div class="card">
          <h2>Dynamic Congestion &amp; Closure Update Trade-Off</h2>
          <div class="table-scroll" id="updates-table-wrap"></div>
        </div>
        <div class="plots-grid" id="plots-grid"></div>
      </div>
    </section>
  </main>

  <script>
    let state = null;
    let lastDispatch = null;

    async function api(path, body = null) {
      const opts = body
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
        : { method: "GET" };
      const res = await fetch(path, opts);
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || res.statusText);
      }
      return res.json();
    }

    function populateSelectors() {
      const incSel = document.getElementById("incident-select");
      const stnSel = document.getElementById("station-select");
      const hospSel = document.getElementById("hospital-select");
      const edgeSel = document.getElementById("edge-select");

      const prevInc = incSel.value;
      incSel.innerHTML = "";
      state.incidents.forEach((vid) => {
        const n = state.nodes[vid];
        const opt = new Option(`${n.id}: ${n.name}`, vid);
        incSel.add(opt);
      });
      if (state.incidents.includes(Number(prevInc))) incSel.value = prevInc;

      stnSel.innerHTML = "";
      stnSel.add(new Option("Auto-Select Optimal Station", ""));
      state.stations.forEach((vid) => stnSel.add(new Option(`${vid}: ${state.nodes[vid].name}`, vid)));

      hospSel.innerHTML = "";
      hospSel.add(new Option("Auto-Select Optimal Hospital", ""));
      state.hospitals.forEach((vid) => hospSel.add(new Option(`${vid}: ${state.nodes[vid].name}`, vid)));

      edgeSel.innerHTML = "";
      state.edges.forEach((e) => {
        edgeSel.add(new Option(`${e.u} -> ${e.v} (${e.u_name} to ${e.v_name}, ${e.weight}m)`, `${e.u},${e.v}`));
      });

      const ev = document.getElementById("events-summary");
      const parts = [];
      if (state.congested_edges.length) parts.push(`Congested: ${state.congested_edges.map(e => `${e[0]}->${e[1]}`).join(", ")}`);
      if (state.closed_edges.length) parts.push(`Closed: ${state.closed_edges.map(e => `${e[0]}->${e[1]}`).join(", ")}`);
      ev.textContent = parts.length ? parts.join(" | ") : "No active road disruptions.";
    }

    function edgeSet(path) {
      const set = new Set();
      if (!path || path.length < 2) return set;
      for (let i = 0; i < path.length - 1; i++) set.add(`${path[i]},${path[i + 1]}`);
      return set;
    }

    function renderGraph() {
      const svg = document.getElementById("graph-svg");
      const mode = document.getElementById("algo-select").value;
      const activePlan = mode === "floyd" ? lastDispatch?.floyd : lastDispatch?.dijkstra;
      const leg1 = edgeSet(activePlan?.to_incident_path);
      const leg2 = edgeSet(activePlan?.to_hospital_path);

      let html = `<defs>
        <marker id="arr-muted" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/></marker>
        <marker id="arr-leg1" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/></marker>
        <marker id="arr-leg2" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#10b981"/></marker>
        <marker id="arr-cong" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444"/></marker>
      </defs>`;

      state.edges.forEach((e) => {
        const p1 = state.nodes[e.u];
        const p2 = state.nodes[e.v];
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const len = Math.hypot(dx, dy) || 1;
        const ux = dx / len;
        const uy = dy / len;
        const r = state.num_vertices > 14 ? 14 : 18;
        const sx = p1.x + ux * r;
        const sy = p1.y + uy * r;
        const tx = p2.x - ux * (r + 3);
        const ty = p2.y - uy * (r + 3);
        const mx = (sx + tx) / 2 - uy * 12;
        const my = (sy + ty) / 2 + ux * 12;

        const key = `${e.u},${e.v}`;
        let stroke = "#cbd5e1";
        let width = state.num_vertices > 14 ? 1.2 : 1.7;
        let marker = "url(#arr-muted)";
        if (leg1.has(key)) { stroke = "#d97706"; width = 3.2; marker = "url(#arr-leg1)"; }
        else if (leg2.has(key)) { stroke = "#10b981"; width = 3.2; marker = "url(#arr-leg2)"; }
        else if (e.congested) { stroke = "#ef4444"; width = 2.4; marker = "url(#arr-cong)"; }

        html += `<path d="M ${sx} ${sy} Q ${mx} ${my} ${tx} ${ty}" fill="none" stroke="${stroke}" stroke-width="${width}" marker-end="${marker}" style="cursor:pointer" onclick="selectEdge('${key}')"/>`;
        if (state.num_vertices <= 14 || leg1.has(key) || leg2.has(key) || e.congested) {
          html += `<text x="${mx}" y="${my}" text-anchor="middle" font-size="10" fill="${e.congested ? '#b91c1c' : '#475569'}" font-weight="600">${e.weight}m</text>`;
        }
      });

      state.closed_edges.forEach(([u, v]) => {
        const p1 = state.nodes[u];
        const p2 = state.nodes[v];
        html += `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="#ef4444" stroke-width="2" stroke-dasharray="5,5"/>`;
      });

      const roleColors = { station: "#2563eb", hospital: "#059669", incident: "#dc2626", intersection: "#475569" };
      state.nodes.forEach((n) => {
        const rad = state.num_vertices > 14 ? 13 : 17;
        const isActive = activePlan && (n.id === activePlan.station || n.id === activePlan.incident || n.id === activePlan.hospital);
        html += `<circle cx="${n.x}" cy="${n.y}" r="${rad}" fill="${roleColors[n.role]}" stroke="${isActive ? '#0f172a' : '#ffffff'}" stroke-width="${isActive ? 3 : 2}"/>`;
        html += `<text x="${n.x}" y="${n.y + 4}" text-anchor="middle" font-size="${state.num_vertices > 14 ? 9.5 : 11}" font-weight="700" fill="#ffffff">${n.id}</text>`;
        if (state.num_vertices <= 14 || n.role !== "intersection") {
          html += `<text x="${n.x}" y="${n.y + rad + 13}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">${n.name}</text>`;
        }
      });

      svg.innerHTML = html;
    }

    function selectEdge(key) {
      document.getElementById("edge-select").value = key;
    }

    function renderDispatchCards() {
      const mode = document.getElementById("algo-select").value;
      const container = document.getElementById("dispatch-cards");
      const plans = [];
      if (mode === "both" || mode === "dijkstra") plans.push({ title: "Dijkstra (Greedy Min-Heap)", data: lastDispatch.dijkstra, extra: null });
      if (mode === "both" || mode === "floyd") plans.push({ title: "Floyd-Warshall (DP Matrix)", data: lastDispatch.floyd, extra: lastDispatch.floyd_prep_ms });

      container.innerHTML = plans.map(({ title, data, extra }) => {
        const badge = data.feasible ? `<span class="badge ok">Feasible</span>` : `<span class="badge err">${data.status}</span>`;
        const travel = data.total_travel_minutes !== null ? `${data.total_travel_minutes} min` : "Unreachable";
        const legInfo = data.feasible
          ? `Leg 1: ${data.to_incident_minutes}m | Leg 2: ${data.to_hospital_minutes}m`
          : "No feasible route";
        const routeText = data.combined_names ? data.combined_names.join(" -> ") : "No path available";
        const prepNote = extra !== null ? ` (table prep: ${extra} ms)` : "";
        return `<div class="metric-card">
          <div class="metric-head"><strong>${title}</strong>${badge}</div>
          <div class="kpi-row">
            <div class="kpi"><span>Road Travel Time</span><strong>${travel}</strong><span>${legInfo}</span></div>
            <div class="kpi"><span>Compute Time</span><strong>${data.compute_time_ms} ms</strong><span>Query latency${prepNote}</span></div>
          </div>
          <div class="route-box"><strong>Route:</strong> ${routeText}</div>
        </div>`;
      }).join("");

      renderBars("station-bars", lastDispatch.station_candidates, lastDispatch.dijkstra.station, "#d97706");
      renderBars("hospital-bars", lastDispatch.hospital_candidates, lastDispatch.dijkstra.hospital, "#059669");
      renderSettleTable("settle-station-wrap", lastDispatch.settle_order?.from_station || []);
      renderSettleTable("settle-incident-wrap", lastDispatch.settle_order?.from_incident || []);
    }

    function renderSettleTable(elId, rows) {
      if (!rows.length) {
        document.getElementById(elId).innerHTML = "<div style='padding:10px;font-size:0.82rem;color:#64748b;'>No settled nodes for this search.</div>";
        return;
      }
      let html = "<table><thead><tr><th>Step</th><th class='left'>Node</th><th>Time (min)</th><th class='left'>Reached from</th></tr></thead><tbody>";
      rows.forEach(r => {
        html += `<tr><td>${r.step}</td><td class='left'>${r.node}</td><td>${r.time_min}</td><td class='left'>${r.reached_from}</td></tr>`;
      });
      html += "</tbody></table>";
      document.getElementById(elId).innerHTML = html;
    }

    function renderBars(elId, rows, chosenId, activeColor) {
      const maxVal = Math.max(...rows.map(r => r.minutes || 0), 1);
      document.getElementById(elId).innerHTML = rows.map(r => {
        const pct = r.minutes !== null ? Math.max((r.minutes / maxVal) * 100, 6) : 100;
        const fill = r.minutes === null ? "#fecaca" : (r.id === chosenId ? activeColor : "#94a3b8");
        const label = r.minutes !== null ? `${r.minutes} min${r.id === chosenId ? " (chosen)" : ""}` : "Unreachable";
        return `<div class="bar-item">
          <div class="bar-label"><span>${r.name}</span><span>${label}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${fill}"></div></div>
        </div>`;
      }).join("");
    }

    function renderFloydMatrix() {
      const mat = state.floyd_matrix;
      const d = lastDispatch?.dijkstra;
      let html = "<table><thead><tr><th class='left'>From \\ To</th>";
      state.nodes.forEach(n => { html += `<th class='matrix-cell'>${n.id}</th>`; });
      html += "</tr></thead><tbody>";
      state.nodes.forEach((rowNode, i) => {
        html += `<tr><td class='left'><strong>${rowNode.id}</strong> ${rowNode.name}</td>`;
        mat[i].forEach((val, j) => {
          const isLeg1 = d && d.station === i && d.incident === j;
          const isLeg2 = d && d.incident === i && d.hospital === j;
          const bg = isLeg1 ? "#fef3c7" : (isLeg2 ? "#d1fae5" : "transparent");
          const fw = (isLeg1 || isLeg2) ? "700" : "400";
          html += `<td class='matrix-cell' style='background:${bg};font-weight:${fw}'>${val === null ? "INF" : val}</td>`;
        });
        html += "</tr>";
      });
      html += "</tbody></table>";
      document.getElementById("floyd-matrix-container").innerHTML = html;
    }

    async function refreshDispatch() {
      const incident = Number(document.getElementById("incident-select").value);
      const stnVal = document.getElementById("station-select").value;
      const hospVal = document.getElementById("hospital-select").value;
      const reqHosp = document.getElementById("require-hospital").checked;
      lastDispatch = await api("/api/dispatch", {
        incident,
        station: stnVal === "" ? null : Number(stnVal),
        hospital: hospVal === "" ? null : Number(hospVal),
        require_hospital: reqHosp,
      });
      renderGraph();
      renderDispatchCards();
      renderFloydMatrix();
    }

    async function loadScenario(scenario) {
      state = await api("/api/reset", { scenario });
      populateSelectors();
      await refreshDispatch();
    }

    async function loadBenchmarks() {
      const data = await api("/api/benchmarks");
      document.getElementById("proxy-disclaimer").textContent = data.disclaimer;

      const summaryMap = {};
      data.summary.forEach(r => { summaryMap[`${r.V}-${r.density}`] = r; });

      let reqHtml = "<table><thead><tr><th>V</th><th class='left'>Density</th><th>E</th><th>Dijkstra Proxy</th><th>Floyd Proxy</th><th>Dijkstra (ms)</th><th>Floyd Prep (ms)</th></tr></thead><tbody>";
      data.proxies.forEach(p => {
        const m = summaryMap[`${p.num_vertices}-${p.density}`] || {};
        reqHtml += `<tr><td>${p.num_vertices}</td><td class='left'>${p.density}</td><td>${p.num_edges}</td><td>${Number(p.dijkstra_single_proxy).toFixed(2)}</td><td>${Number(p.floyd_preprocessing_proxy).toLocaleString()}</td><td>${m.dijkstra_single_median_ms || "-"}</td><td>${m.floyd_preprocess_median_ms || "-"}</td></tr>`;
      });
      reqHtml += "</tbody></table>";
      document.getElementById("required-table-wrap").innerHTML = reqHtml;

      let e2eHtml = "<table><thead><tr><th>V</th><th class='left'>Density</th><th>E</th><th>Q</th><th>Dijkstra Total (ms)</th><th>Floyd Total (ms)</th><th class='left'>Faster</th></tr></thead><tbody>";
      data.end_to_end.forEach(r => {
        e2eHtml += `<tr><td>${r.V}</td><td class='left'>${r.density}</td><td>${r.E}</td><td>${r.Q}</td><td>${r.dijkstra_total_ms}</td><td>${r.floyd_total_ms}</td><td class='left'>${r.faster_algorithm}</td></tr>`;
      });
      e2eHtml += "</tbody></table>";
      document.getElementById("e2e-table-wrap").innerHTML = e2eHtml;

      let updHtml = "<table><thead><tr><th>V</th><th class='left'>Density</th><th class='left'>Update</th><th>Before (min)</th><th>After (min)</th><th>Dijkstra (ms)</th><th>Floyd Recompute (ms)</th><th>Speedup</th></tr></thead><tbody>";
      data.dynamic_updates.forEach(r => {
        updHtml += `<tr><td>${r.V}</td><td class='left'>${r.density}</td><td class='left'>${r.update_kind}</td><td>${r.before_minutes}</td><td>${r.after_minutes}</td><td>${r.dijkstra_update_answer_ms}</td><td>${r.floyd_update_answer_ms}</td><td>${r.speedup_dijkstra_over_floyd}x</td></tr>`;
      });
      updHtml += "</tbody></table>";
      document.getElementById("updates-table-wrap").innerHTML = updHtml;

      document.getElementById("plots-grid").innerHTML = data.plots
        .filter(name => !name.startsWith("demo_"))
        .map(name => `<div class="card plot-card"><h2>${name}</h2><img src="/plots/${name}" alt="${name}" /></div>`)
        .join("");
    }

    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    document.getElementById("scenario-select").addEventListener("change", e => loadScenario(e.target.value));
    document.getElementById("btn-dispatch").addEventListener("click", refreshDispatch);
    document.getElementById("algo-select").addEventListener("change", () => { renderGraph(); renderDispatchCards(); });
    document.getElementById("incident-select").addEventListener("change", refreshDispatch);
    document.getElementById("station-select").addEventListener("change", refreshDispatch);
    document.getElementById("hospital-select").addEventListener("change", refreshDispatch);
    document.getElementById("require-hospital").addEventListener("change", refreshDispatch);

    document.getElementById("btn-congestion").addEventListener("click", async () => {
      const [u, v] = document.getElementById("edge-select").value.split(",").map(Number);
      const delta = Number(document.getElementById("congestion-delta").value || 15);
      state = await api("/api/update", { kind: "congestion", u, v, delta_minutes: delta });
      populateSelectors();
      await refreshDispatch();
    });

    document.getElementById("btn-closure").addEventListener("click", async () => {
      const [u, v] = document.getElementById("edge-select").value.split(",").map(Number);
      state = await api("/api/update", { kind: "closure", u, v });
      populateSelectors();
      await refreshDispatch();
    });

    document.getElementById("btn-reset").addEventListener("click", async () => {
      await loadScenario(document.getElementById("scenario-select").value);
    });

    (async () => {
      state = await api("/api/state");
      populateSelectors();
      await refreshDispatch();
      await loadBenchmarks();
    })();
  </script>
</body>
</html>
"""


def create_ui_handler(session: DemoSessionState) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler bound to a DemoSessionState instance."""

    class DispatchUIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                html = UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, session.snapshot())
                return
            if parsed.path == "/api/benchmarks":
                self._send_json(HTTPStatus.OK, load_benchmark_payload(session.results_dir))
                return
            if parsed.path.startswith("/plots/"):
                filename = Path(parsed.path).name
                img_path = session.results_dir / "plots" / filename
                if img_path.exists() and img_path.suffix == ".png":
                    data = img_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
                if self.path == "/api/dispatch":
                    result = session.run_dispatch(
                        incident=int(body["incident"]),
                        station=body.get("station"),
                        hospital=body.get("hospital"),
                        require_hospital=bool(body.get("require_hospital", True)),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if self.path == "/api/update":
                    result = session.apply_update(
                        kind=str(body["kind"]),
                        u=int(body["u"]),
                        v=int(body["v"]),
                        new_weight=body.get("new_weight"),
                        delta_minutes=body.get("delta_minutes"),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if self.path == "/api/reset":
                    result = session.reset(body.get("scenario"))
                    self._send_json(HTTPStatus.OK, result)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return DispatchUIHandler


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8050,
    results_dir: Path = Path("results"),
    open_browser: bool = False,
) -> None:
    """Start the local demonstration web server."""
    session = DemoSessionState(results_dir=results_dir)
    handler = create_ui_handler(session)
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{server.server_port}"
    print(f"Ambulance Route Optimizer UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
