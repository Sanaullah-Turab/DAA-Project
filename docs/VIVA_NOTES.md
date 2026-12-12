# Viva Preparation Notes (Q and A)

Concise defense reference grounded directly in `src/ambulance_routing/` and `results/`.

## 1. Why does Dijkstra's greedy choice work with nonnegative edge weights?
In `dijkstra_sssp` (`src/ambulance_routing/algorithms.py`), the binary min-heap always extracts the unsettled vertex `u` with minimum tentative distance `dist[u]`. Any alternative path from `source` to `u` must exit the already-settled set through some other unsettled vertex `x` whose tentative distance satisfies `dist[x] >= dist[u]`. Because every edge weight satisfies `w >= 0` (enforced by `RoadNetwork._validate_edge` and `dijkstra_sssp`), extending a path from `x` to `u` can only add nonnegative weight, so no future relaxation can produce a distance strictly smaller than `dist[u]`.

## 2. Why is Floyd-Warshall O(V^3)?
`floyd_warshall` (`src/ambulance_routing/algorithms.py`) allocates and initializes `dist` and `next_hop` in `Theta(V^2)` time, then runs three nested loops: `k` from `0` to `n - 1`, `i` from `0` to `n - 1`, and `j` from `0` to `n - 1`. Each inner iteration performs a constant-time (`O(1)`) addition, comparison, and at most two array writes. On graphs where paths exist across pairs (such as our Hamiltonian-cycle benchmark graphs), the `if math.isinf(dik): continue` guard rarely skips inner loops after early `k` rounds, yielding `Theta(V^2) + Theta(V^3) = Theta(V^3)` worst-case runtime independent of `E`.

## 3. Why does Dijkstra use lazy deletion instead of decrease-key?
Python's `heapq` module implements a binary min-heap without an indexed `decrease-key` operation. Whenever `candidate < dist[v]` succeeds in `dijkstra_sssp`, we push `(candidate, v)` as a new heap entry rather than mutating an older tuple in place. When an outdated tuple `(current_dist, u)` is later popped, `if current_dist > dist[u]: continue` discards it in `O(1)` before scanning `adj_list[u]`. At most `E + 1 <= V^2` entries enter the heap, so `log H <= log(V^2) = 2 log V = O(log V)`, preserving the `O((V + E) log V)` worst-case bound.

## 4. Why must Floyd-Warshall be recomputed after a traffic update or road closure?
Floyd-Warshall's `dist[i][j]` and `next_hop[i][j]` matrices pre-bake shortest paths over all intermediate vertices `0..V-1`. When `apply_traffic_update` increases an edge weight (congestion) or calls `close_road` to remove an edge, every precomputed entry that routed through that edge becomes stale. Because Floyd-Warshall stores only final shortest values rather than an incremental dependency graph, `recompute_floyd_after_update` must rebuild the `V x V` matrix from scratch (`O(V^3)`), taking `270.22 - 683.49 ms` at `V = 200` compared to `1.23 - 9.90 ms` for Dijkstra (`52x to 242x` slower).

## 5. How is Q* derived, and why is the measured break-even Q larger?
Equating the asymptotic work of `Q` varied-source Dijkstra runs and Floyd-Warshall preprocessing gives `Q * (V + E) * log2(V) = V^3`, so `Q* = V^3 / ((V + E) * log2(V))`. Empirical break-even `Q` (`measured Floyd prep ms / measured single Dijkstra ms`) is larger than `Q*` on almost every configuration (for example, `140.9` vs `58.45` at `V = 100` dense, `1386.9` vs `1046.59` at `V = 200` sparse, and `121.0` vs `103.11` at `V = 200` dense; `V = 50` sparse is `87.8` vs `88.59` within timer noise). In CPython 3.12, `heapq` runs in compiled C (`_heapq`), giving Dijkstra a small per-operation constant factor `c_D`, whereas Floyd-Warshall runs `V^3` pure-Python bytecode loop iterations (`c_F >> c_D`).

## 6. Why does the Floyd matrix in the Lahore demo contain INF?
`build_lahore_demo_network` (`src/ambulance_routing/city_demo.py`) models a directed road network (`27` one-way segments across `12` landmarks). Ambulance stations `0` (`Gulberg Station`) and `1` (`Model Town Station`) have outgoing roads (`0 -> 8`, `0 -> 2`, `1 -> 6`, `1 -> 8`) but zero incoming roads (`(u, 0)` and `(u, 1)` do not exist). Therefore no directed path leads into vertex `0` or vertex `1` from any other vertex, leaving columns `0` and `1` (except `(0, 0) = 0` and `(1, 1) = 0`) equal to `INF`.

## 7. Why does Floyd compute time in the UI card exclude table preparation?
`dispatch_with_floyd` (`src/ambulance_routing/dispatch.py`) operates on an already-preprocessed `FloydResult` and times only `query_distance` (`O(1)`) and `reconstruct_path` (`O(L)`), which is why single-dispatch lookup is sub-millisecond (`~0.01 ms`). The `O(V^3)` preprocessing/recomputation cost is timed separately whenever a scenario loads or a road update occurs (`last_floyd_prep_ms` in `DemoSessionState`) and is displayed directly on the UI card as `(table prep: X ms)` so lookup speed is never confused with preprocessing cost.

## 8. How are unreachable incidents and unreachable hospitals handled?
`dispatch.py` defines explicit status states via `DispatchStatus`:
- `UNREACHABLE_INCIDENT`: if `min_s dist[s][incident]` is `math.inf`, dispatch returns `feasible = False`, `total_travel_minutes = math.inf`, and `None` paths (demonstrated by `generate_unreachable_scenario(seed=99)` where incident `8` has all incoming edges removed).
- `UNREACHABLE_HOSPITAL`: when `require_hospital=True` and `min_h dist[incident][h]` is `math.inf`, dispatch returns `feasible = False` and `total_travel_minutes = math.inf` while preserving `to_incident_path` for diagnostics.
Closed roads are physically removed via `RoadNetwork.close_road` rather than given negative weights.

## 9. What are the main limits of the experimental design?
1. Synthetic random graphs with a Hamiltonian cycle do not mirror planar urban street grids (`deg <= 4`) or real OpenStreetMap topologies.
2. Benchmark scale is capped at `V <= 200`; city-scale graphs (`10^4 - 10^6` nodes) make `O(V^2)` space and `O(V^3)` Floyd preprocessing completely infeasible.
3. Timings reflect CPython 3.12 constant factors (`_heapq` in C vs Python bytecode loops); compiled languages reduce `c_F`.
4. Only full Floyd recomputation was benchmarked rather than incremental dynamic APSP algorithms.
5. Medians over 15 (Dijkstra) and 5 (Floyd) trials still exhibit OS/timer jitter on fast runs.

## 10. Why 3 Dijkstra calls for stations plus 1 for the incident, and what is the reverse-graph alternative?
Because the road graph is directed, running forward `dijkstra_sssp(adj, s)` computes distances *from* one source `s` to all targets. Without `station` specified, `dispatch_with_dijkstra` runs one forward search from each of the 3 ambulance stations (`candidate_stations`) to find `min_s dist(s, incident)`, plus 1 forward search from `incident` to find `min_h dist(incident, h)` (`4` calls total). Alternatively, building the reversed graph `G^R` (flipping every edge `(u, v)` to `(v, u)`) lets a single `dijkstra_sssp` from `incident` on `G^R` compute `dist(s, incident)` for all stations at once, cutting total dispatch searches from `4` calls to `2`. Thus our 4-call implementation is a conservative baseline that makes Dijkstra's measured speedup slightly understated rather than overstated.
