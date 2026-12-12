"""Shortest-path algorithms: heap-based Dijkstra and Floyd-Warshall."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

from ambulance_routing.graph import RoadNetwork


@dataclass(frozen=True)
class DijkstraResult:
    """Single-source shortest-path distances and predecessor tree."""

    source: int
    distances: list[float]
    parents: list[int | None]

    def reconstruct_path(self, target: int) -> list[int] | None:
        """Reconstruct shortest path from source to target, or None if unreachable."""
        if not (0 <= target < len(self.distances)):
            raise ValueError(f"Target vertex {target} out of range.")
        if math.isinf(self.distances[target]):
            return None
        path: list[int] = []
        current: int | None = target
        while current is not None:
            path.append(current)
            if current == self.source:
                break
            current = self.parents[current]
        if not path or path[-1] != self.source:
            return None
        path.reverse()
        return path


@dataclass(frozen=True)
class FloydResult:
    """All-pairs shortest-path distance matrix and next-hop routing table."""

    distances: list[list[float]]
    next_hop: list[list[int | None]]

    def query_distance(self, source: int, target: int) -> float:
        """Return precomputed shortest travel time in O(1) time."""
        n = len(self.distances)
        if not (0 <= source < n and 0 <= target < n):
            raise ValueError("Source or target vertex out of range.")
        return self.distances[source][target]

    def reconstruct_path(self, source: int, target: int) -> list[int] | None:
        """Reconstruct shortest path from source to target in O(path length) time."""
        n = len(self.distances)
        if not (0 <= source < n and 0 <= target < n):
            raise ValueError("Source or target vertex out of range.")
        if math.isinf(self.distances[source][target]) or self.next_hop[source][target] is None:
            return None
        if source == target:
            return [source]
        path = [source]
        current = source
        while current != target:
            nxt = self.next_hop[current][target]
            if nxt is None:
                return None
            path.append(nxt)
            current = nxt
            if len(path) > n:
                return None
        return path


def dijkstra_sssp(
    adj_list: list[list[tuple[int, float]]],
    source: int,
    target: int | None = None,
) -> DijkstraResult:
    """Compute single-source shortest paths using an adjacency list and binary min-heap."""
    n = len(adj_list)
    if not (0 <= source < n):
        raise ValueError(f"Source vertex {source} out of range [0, {n - 1}].")
    if target is not None and not (0 <= target < n):
        raise ValueError(f"Target vertex {target} out of range [0, {n - 1}].")

    dist = [math.inf] * n
    parents: list[int | None] = [None] * n
    dist[source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, source)]

    while heap:
        current_dist, u = heapq.heappop(heap)
        if current_dist > dist[u]:
            continue
        if target is not None and u == target:
            break
        for v, weight in adj_list[u]:
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"Dijkstra requires finite nonnegative edge weights, got {weight}.")
            candidate = current_dist + weight
            if candidate < dist[v]:
                dist[v] = candidate
                parents[v] = u
                heapq.heappush(heap, (candidate, v))

    return DijkstraResult(source=source, distances=dist, parents=parents)


def floyd_warshall(adj_matrix: list[list[float]]) -> FloydResult:
    """Compute all-pairs shortest paths via Floyd-Warshall dynamic programming."""
    n = len(adj_matrix)
    if any(len(row) != n for row in adj_matrix):
        raise ValueError("Adjacency matrix must be square (V x V).")
    dist = [row[:] for row in adj_matrix]
    next_hop: list[list[int | None]] = [[None] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if math.isnan(dist[i][j]):
                raise ValueError(f"Edge ({i}, {j}) weight cannot be NaN.")
            if i == j:
                dist[i][j] = 0.0
                next_hop[i][j] = i
            elif not math.isinf(dist[i][j]):
                if dist[i][j] < 0.0:
                    raise ValueError(f"Edge ({i}, {j}) has negative weight {dist[i][j]}.")
                next_hop[i][j] = j

    for k in range(n):
        dist_k = dist[k]
        for i in range(n):
            dist_i = dist[i]
            dik = dist_i[k]
            if math.isinf(dik):
                continue
            next_i = next_hop[i]
            next_ik = next_i[k]
            for j in range(n):
                candidate = dik + dist_k[j]
                if candidate < dist_i[j]:
                    dist_i[j] = candidate
                    next_i[j] = next_ik

    return FloydResult(distances=dist, next_hop=next_hop)


def verify_path(
    network: RoadNetwork,
    path: list[int] | None,
    source: int,
    target: int,
    expected_distance: float,
    tol: float = 1e-9,
) -> bool:
    """Verify path validity against the graph and confirm its weight matches expected_distance."""
    if math.isinf(expected_distance):
        return path is None
    if not path or path[0] != source or path[-1] != target:
        return False
    total = 0.0
    for idx in range(len(path) - 1):
        w = network.edge_weight(path[idx], path[idx + 1])
        if w is None:
            return False
        total += w
    return math.isclose(total, expected_distance, rel_tol=0.0, abs_tol=tol)
