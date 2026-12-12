"""Directed road-network model, graph representations, and reproducible generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import random
from typing import Any


class NodeRole(str, Enum):
    """Semantic role of an intersection vertex in the emergency network."""

    STATION = "station"
    HOSPITAL = "hospital"
    INCIDENT = "incident"
    INTERSECTION = "intersection"


class GraphDensity(str, Enum):
    """Target density regime for synthetic benchmark networks."""

    SPARSE = "sparse"
    DENSE = "dense"


@dataclass
class RoadNetwork:
    """Directed weighted graph representing a city road network.

    Edge weights denote estimated road-travel times in minutes and must remain
    finite and nonnegative. Closed roads are removed rather than assigned
    negative costs.
    """

    num_vertices: int
    node_roles: dict[int, NodeRole] = field(default_factory=dict)
    node_names: dict[int, str] = field(default_factory=dict)
    edges: dict[tuple[int, int], float] = field(default_factory=dict)
    node_positions: dict[int, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.num_vertices, bool) or self.num_vertices < 1:
            raise ValueError("num_vertices must be at least 1.")
        for v in range(self.num_vertices):
            self.node_roles.setdefault(v, NodeRole.INTERSECTION)
            self.node_names.setdefault(v, f"Node-{v}")
        validated: dict[tuple[int, int], float] = {}
        for (u, v), w in self.edges.items():
            self._validate_edge(u, v, w)
            validated[(int(u), int(v))] = float(w)
        self.edges = validated
        self.node_positions = {
            int(v): (float(pos[0]), float(pos[1]))
            for v, pos in self.node_positions.items()
            if 0 <= int(v) < self.num_vertices
        }

    def _validate_vertex(self, v: int) -> None:
        if not (0 <= v < self.num_vertices):
            raise ValueError(f"Vertex {v} out of range [0, {self.num_vertices - 1}].")

    def _validate_edge(self, u: int, v: int, weight: float) -> None:
        self._validate_vertex(u)
        self._validate_vertex(v)
        if u == v:
            raise ValueError(f"Self-loops are not permitted ({u} -> {v}).")
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Edge weight must be finite and nonnegative, got {weight}.")

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def stations(self) -> list[int]:
        return sorted(v for v, role in self.node_roles.items() if role == NodeRole.STATION)

    @property
    def hospitals(self) -> list[int]:
        return sorted(v for v, role in self.node_roles.items() if role == NodeRole.HOSPITAL)

    @property
    def incidents(self) -> list[int]:
        return sorted(v for v, role in self.node_roles.items() if role == NodeRole.INCIDENT)

    def add_edge(self, u: int, v: int, weight: float) -> None:
        """Insert or overwrite a directed road segment (u, v) with travel minutes."""
        self._validate_edge(u, v, weight)
        self.edges[(u, v)] = float(weight)

    def update_edge_weight(self, u: int, v: int, new_weight: float) -> None:
        """Update travel time on an existing road segment (e.g., peak congestion)."""
        if (u, v) not in self.edges:
            raise KeyError(f"Road segment ({u}, {v}) does not exist.")
        self._validate_edge(u, v, new_weight)
        self.edges[(u, v)] = float(new_weight)

    def close_road(self, u: int, v: int) -> float:
        """Remove a closed road segment from the active graph and return prior weight."""
        if (u, v) not in self.edges:
            raise KeyError(f"Road segment ({u}, {v}) does not exist.")
        return self.edges.pop((u, v))

    def edge_weight(self, u: int, v: int) -> float | None:
        return self.edges.get((u, v))

    def to_adjacency_list(self) -> list[list[tuple[int, float]]]:
        """Build an adjacency list for O(V + E) space and fast neighbor traversal."""
        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.num_vertices)]
        for (u, v), w in self.edges.items():
            adj[u].append((v, w))
        for neighbors in adj:
            neighbors.sort(key=lambda item: item[0])
        return adj

    def to_adjacency_matrix(self) -> list[list[float]]:
        """Build an O(V^2) adjacency matrix initialized for Floyd-Warshall."""
        matrix = [[math.inf] * self.num_vertices for _ in range(self.num_vertices)]
        for v in range(self.num_vertices):
            matrix[v][v] = 0.0
        for (u, v), w in self.edges.items():
            matrix[u][v] = w
        return matrix

    def copy(self) -> RoadNetwork:
        return RoadNetwork(
            num_vertices=self.num_vertices,
            node_roles=dict(self.node_roles),
            node_names=dict(self.node_names),
            edges=dict(self.edges),
            node_positions=dict(self.node_positions),
        )

    def to_dict(self) -> dict[str, Any]:
        nodes_list: list[dict[str, Any]] = []
        for v in range(self.num_vertices):
            entry: dict[str, Any] = {
                "id": v,
                "name": self.node_names[v],
                "role": self.node_roles[v].value,
            }
            if v in self.node_positions:
                entry["x"] = self.node_positions[v][0]
                entry["y"] = self.node_positions[v][1]
            nodes_list.append(entry)
        return {
            "num_vertices": self.num_vertices,
            "nodes": nodes_list,
            "edges": [
                {"u": u, "v": v, "weight": w}
                for (u, v), w in sorted(self.edges.items())
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RoadNetwork:
        num_vertices = int(payload["num_vertices"])
        node_roles: dict[int, NodeRole] = {}
        node_names: dict[int, str] = {}
        node_positions: dict[int, tuple[float, float]] = {}
        for node in payload.get("nodes", []):
            vid = int(node["id"])
            node_roles[vid] = NodeRole(node["role"])
            node_names[vid] = str(node["name"])
            if "x" in node and "y" in node:
                node_positions[vid] = (float(node["x"]), float(node["y"]))
        edges: dict[tuple[int, int], float] = {}
        for edge in payload.get("edges", []):
            edges[(int(edge["u"]), int(edge["v"]))] = float(edge["weight"])
        return cls(
            num_vertices=num_vertices,
            node_roles=node_roles,
            node_names=node_names,
            edges=edges,
            node_positions=node_positions,
        )

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> RoadNetwork:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def target_edge_count(num_vertices: int, density: GraphDensity | str) -> int:
    """Compute target directed edge count for sparse (~4V) or dense (~V(V-1)/4) graphs."""
    if num_vertices < 2:
        return 0
    regime = GraphDensity(density)
    max_edges = num_vertices * (num_vertices - 1)
    if regime == GraphDensity.SPARSE:
        return min(4 * num_vertices, max_edges)
    return max(num_vertices, max_edges // 4)


def _index_to_directed_pair(idx: int, num_vertices: int) -> tuple[int, int]:
    u = idx // (num_vertices - 1)
    raw_v = idx % (num_vertices - 1)
    v = raw_v if raw_v < u else raw_v + 1
    return u, v


def generate_road_network(
    num_vertices: int,
    density: GraphDensity | str = GraphDensity.SPARSE,
    seed: int = 42,
    num_stations: int = 3,
    num_hospitals: int = 2,
    num_incidents: int = 4,
    ensure_connected: bool = True,
    min_weight: float = 1.0,
    max_weight: float = 25.0,
) -> RoadNetwork:
    """Generate a reproducible directed road network with facility roles and weights."""
    if num_stations < 3:
        raise ValueError("At least 3 ambulance stations are required.")
    if num_hospitals < 2:
        raise ValueError("At least 2 hospitals are required.")
    if num_incidents < 2:
        raise ValueError("At least 2 emergency incident locations are required.")
    if num_vertices < num_stations + num_hospitals + num_incidents:
        raise ValueError("num_vertices is too small to place all required facility roles.")
    if min_weight < 0.0 or max_weight < min_weight:
        raise ValueError("Invalid weight bounds.")

    rng = random.Random(seed)
    roles: dict[int, NodeRole] = {}
    names: dict[int, str] = {}

    cursor = 0
    for idx in range(1, num_stations + 1):
        roles[cursor] = NodeRole.STATION
        names[cursor] = f"Station-{idx}"
        cursor += 1
    for idx in range(1, num_hospitals + 1):
        roles[cursor] = NodeRole.HOSPITAL
        names[cursor] = f"Hospital-{idx}"
        cursor += 1
    for idx in range(1, num_incidents + 1):
        roles[cursor] = NodeRole.INCIDENT
        names[cursor] = f"Incident-{idx}"
        cursor += 1
    for v in range(cursor, num_vertices):
        roles[v] = NodeRole.INTERSECTION
        names[v] = f"Intersection-{v}"

    desired_edges = target_edge_count(num_vertices, density)
    edges: dict[tuple[int, int], float] = {}

    if ensure_connected and desired_edges >= num_vertices:
        order = list(range(num_vertices))
        rng.shuffle(order)
        for i in range(num_vertices):
            u = order[i]
            v = order[(i + 1) % num_vertices]
            edges[(u, v)] = round(rng.uniform(min_weight, max_weight), 2)

    total_possible = num_vertices * (num_vertices - 1)
    while len(edges) < desired_edges:
        idx = rng.randrange(total_possible)
        pair = _index_to_directed_pair(idx, num_vertices)
        if pair not in edges:
            edges[pair] = round(rng.uniform(min_weight, max_weight), 2)

    return RoadNetwork(
        num_vertices=num_vertices,
        node_roles=roles,
        node_names=names,
        edges=edges,
    )


def generate_unreachable_scenario(seed: int = 99) -> RoadNetwork:
    """Create a network with unreachable incident and isolated hospital test cases."""
    network = generate_road_network(
        num_vertices=20,
        density=GraphDensity.SPARSE,
        seed=seed,
        num_stations=3,
        num_hospitals=2,
        num_incidents=4,
        ensure_connected=True,
    )
    isolated_incident = network.incidents[-1]
    for (u, v) in list(network.edges.keys()):
        if v == isolated_incident:
            network.close_road(u, v)
    return network
