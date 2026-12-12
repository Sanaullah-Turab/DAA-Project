"""Emergency ambulance dispatch workflows and dynamic traffic update handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time

from ambulance_routing.algorithms import (
    FloydResult,
    dijkstra_sssp,
    floyd_warshall,
)
from ambulance_routing.graph import RoadNetwork


class DispatchStatus(str, Enum):
    """Outcome state of an ambulance dispatch query."""

    FEASIBLE = "feasible"
    UNREACHABLE_INCIDENT = "unreachable_incident"
    UNREACHABLE_HOSPITAL = "unreachable_hospital"


class UpdateKind(str, Enum):
    """Supported dynamic road-network events."""

    CONGESTION = "congestion"
    CLOSURE = "closure"


@dataclass(frozen=True)
class TrafficUpdate:
    """Represents a travel-time increase or road closure on directed edge (u, v)."""

    kind: UpdateKind
    u: int
    v: int
    new_weight: float | None = None


@dataclass(frozen=True)
class DispatchPlan:
    """Complete two-leg (or one-leg) emergency dispatch result and timing."""

    algorithm: str
    status: DispatchStatus
    feasible: bool
    station: int | None
    incident: int
    hospital: int | None
    to_incident_minutes: float
    to_hospital_minutes: float
    total_travel_minutes: float
    to_incident_path: list[int] | None
    to_hospital_path: list[int] | None
    compute_time_ms: float

    @property
    def combined_path(self) -> list[int] | None:
        """Return full route from station through incident to hospital when feasible."""
        if not self.feasible or self.to_incident_path is None:
            return None
        if self.to_hospital_path is None:
            return list(self.to_incident_path)
        return list(self.to_incident_path) + list(self.to_hospital_path[1:])


def _validate_dispatch_roles(
    network: RoadNetwork,
    incident: int,
    station: int | None,
    hospital: int | None,
) -> tuple[list[int], list[int]]:
    if not (0 <= incident < network.num_vertices):
        raise ValueError(f"Incident vertex {incident} out of range.")
    if station is not None and not (0 <= station < network.num_vertices):
        raise ValueError(f"Station vertex {station} out of range.")
    if hospital is not None and not (0 <= hospital < network.num_vertices):
        raise ValueError(f"Hospital vertex {hospital} out of range.")
    candidate_stations = [station] if station is not None else network.stations
    if not candidate_stations:
        raise ValueError("No ambulance stations defined in network.")
    candidate_hospitals = [hospital] if hospital is not None else network.hospitals
    return candidate_stations, candidate_hospitals


def dispatch_with_dijkstra(
    network: RoadNetwork,
    incident: int,
    station: int | None = None,
    hospital: int | None = None,
    require_hospital: bool = True,
    adj_list: list[list[tuple[int, float]]] | None = None,
) -> DispatchPlan:
    """Plan an ambulance dispatch using heap-based Dijkstra."""
    candidate_stations, candidate_hospitals = _validate_dispatch_roles(
        network, incident, station, hospital
    )
    if require_hospital and not candidate_hospitals:
        raise ValueError("No hospitals defined in network.")

    start_ns = time.perf_counter_ns()
    graph_adj = adj_list if adj_list is not None else network.to_adjacency_list()

    best_station: int | None = None
    best_inc_dist = math.inf
    best_inc_result = None
    target_arg = incident if station is not None else None

    for s in candidate_stations:
        res = dijkstra_sssp(graph_adj, s, target=target_arg)
        d = res.distances[incident]
        if d < best_inc_dist:
            best_inc_dist = d
            best_station = s
            best_inc_result = res

    if best_station is None or best_inc_result is None or math.isinf(best_inc_dist):
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="dijkstra",
            status=DispatchStatus.UNREACHABLE_INCIDENT,
            feasible=False,
            station=None,
            incident=incident,
            hospital=None,
            to_incident_minutes=math.inf,
            to_hospital_minutes=math.inf,
            total_travel_minutes=math.inf,
            to_incident_path=None,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    to_incident_path = best_inc_result.reconstruct_path(incident)

    if not require_hospital:
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="dijkstra",
            status=DispatchStatus.FEASIBLE,
            feasible=True,
            station=best_station,
            incident=incident,
            hospital=None,
            to_incident_minutes=best_inc_dist,
            to_hospital_minutes=0.0,
            total_travel_minutes=best_inc_dist,
            to_incident_path=to_incident_path,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    hosp_target = hospital if hospital is not None else None
    from_incident_res = dijkstra_sssp(graph_adj, incident, target=hosp_target)
    best_hospital: int | None = None
    best_hosp_dist = math.inf
    for h in candidate_hospitals:
        d = from_incident_res.distances[h]
        if d < best_hosp_dist:
            best_hosp_dist = d
            best_hospital = h

    if best_hospital is None or math.isinf(best_hosp_dist):
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="dijkstra",
            status=DispatchStatus.UNREACHABLE_HOSPITAL,
            feasible=False,
            station=best_station,
            incident=incident,
            hospital=None,
            to_incident_minutes=best_inc_dist,
            to_hospital_minutes=math.inf,
            total_travel_minutes=math.inf,
            to_incident_path=to_incident_path,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    to_hospital_path = from_incident_res.reconstruct_path(best_hospital)
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return DispatchPlan(
        algorithm="dijkstra",
        status=DispatchStatus.FEASIBLE,
        feasible=True,
        station=best_station,
        incident=incident,
        hospital=best_hospital,
        to_incident_minutes=best_inc_dist,
        to_hospital_minutes=best_hosp_dist,
        total_travel_minutes=best_inc_dist + best_hosp_dist,
        to_incident_path=to_incident_path,
        to_hospital_path=to_hospital_path,
        compute_time_ms=elapsed_ms,
    )


def dispatch_with_floyd(
    network: RoadNetwork,
    floyd_result: FloydResult,
    incident: int,
    station: int | None = None,
    hospital: int | None = None,
    require_hospital: bool = True,
) -> DispatchPlan:
    """Plan an ambulance dispatch using precomputed Floyd-Warshall tables."""
    candidate_stations, candidate_hospitals = _validate_dispatch_roles(
        network, incident, station, hospital
    )
    if require_hospital and not candidate_hospitals:
        raise ValueError("No hospitals defined in network.")

    start_ns = time.perf_counter_ns()

    best_station: int | None = None
    best_inc_dist = math.inf
    for s in candidate_stations:
        d = floyd_result.query_distance(s, incident)
        if d < best_inc_dist:
            best_inc_dist = d
            best_station = s

    if best_station is None or math.isinf(best_inc_dist):
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="floyd_warshall",
            status=DispatchStatus.UNREACHABLE_INCIDENT,
            feasible=False,
            station=None,
            incident=incident,
            hospital=None,
            to_incident_minutes=math.inf,
            to_hospital_minutes=math.inf,
            total_travel_minutes=math.inf,
            to_incident_path=None,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    to_incident_path = floyd_result.reconstruct_path(best_station, incident)

    if not require_hospital:
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="floyd_warshall",
            status=DispatchStatus.FEASIBLE,
            feasible=True,
            station=best_station,
            incident=incident,
            hospital=None,
            to_incident_minutes=best_inc_dist,
            to_hospital_minutes=0.0,
            total_travel_minutes=best_inc_dist,
            to_incident_path=to_incident_path,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    best_hospital: int | None = None
    best_hosp_dist = math.inf
    for h in candidate_hospitals:
        d = floyd_result.query_distance(incident, h)
        if d < best_hosp_dist:
            best_hosp_dist = d
            best_hospital = h

    if best_hospital is None or math.isinf(best_hosp_dist):
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return DispatchPlan(
            algorithm="floyd_warshall",
            status=DispatchStatus.UNREACHABLE_HOSPITAL,
            feasible=False,
            station=best_station,
            incident=incident,
            hospital=None,
            to_incident_minutes=best_inc_dist,
            to_hospital_minutes=math.inf,
            total_travel_minutes=math.inf,
            to_incident_path=to_incident_path,
            to_hospital_path=None,
            compute_time_ms=elapsed_ms,
        )

    to_hospital_path = floyd_result.reconstruct_path(incident, best_hospital)
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return DispatchPlan(
        algorithm="floyd_warshall",
        status=DispatchStatus.FEASIBLE,
        feasible=True,
        station=best_station,
        incident=incident,
        hospital=best_hospital,
        to_incident_minutes=best_inc_dist,
        to_hospital_minutes=best_hosp_dist,
        total_travel_minutes=best_inc_dist + best_hosp_dist,
        to_incident_path=to_incident_path,
        to_hospital_path=to_hospital_path,
        compute_time_ms=elapsed_ms,
    )


def apply_traffic_update(network: RoadNetwork, update: TrafficUpdate) -> None:
    """Apply a congestion weight increase or road closure in place."""
    if update.kind == UpdateKind.CONGESTION:
        if update.new_weight is None:
            raise ValueError("CONGESTION update requires new_weight.")
        network.update_edge_weight(update.u, update.v, update.new_weight)
    elif update.kind == UpdateKind.CLOSURE:
        network.close_road(update.u, update.v)
    else:
        raise ValueError(f"Unsupported update kind: {update.kind}")


def recompute_floyd_after_update(network: RoadNetwork) -> tuple[FloydResult, float]:
    """Recompute all-pairs shortest paths from scratch after a dynamic graph change."""
    start_ns = time.perf_counter_ns()
    matrix = network.to_adjacency_matrix()
    result = floyd_warshall(matrix)
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return result, elapsed_ms
