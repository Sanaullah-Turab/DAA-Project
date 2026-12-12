# Emergency Ambulance Route Optimization: Time-Complexity Analysis of Shortest-Path Algorithms

**Course:** Design and Analysis of Algorithms (BS-AI 5A)
**Project Type:** Complex Computing Problem (CCP)
**Institution:** Bahria University, Islamabad Campus  
**Submitted By:** Sanaullah Turab (`01-136242-026`), Uzair Attiq (`01-136242-029`)

---

## Executive Summary

Emergency medical dispatch requires computing fast, reliable routes across a city road network under changing traffic conditions and road closures. This project models an urban road network as a directed weighted graph `G = (V, E)` with nonnegative travel-time weights (in minutes) and evaluates two classical shortest-path algorithms: **Dijkstra's greedy single-source shortest-path algorithm** (using an adjacency list and binary min-heap) and the **Floyd-Warshall dynamic-programming all-pairs shortest-path algorithm**.

We derive worst-case time bounds mathematically, compute numerical asymptotic growth proxies across `V in {20, 50, 100, 200}` for sparse (`E = 4V`) and denser (`E = floor(V(V-1)/4)`) topologies, and benchmark median execution times across varied-source query volumes `Q in {1, 10, 100}` and dynamic road updates. Both theoretical and empirical evidence show that heap-based Dijkstra dominates single emergency calls (`9.73x to 375.82x` faster end-to-end at `Q = 1`) and dynamic traffic/closure scenarios (`3.58x to 242.25x` faster update-to-answer time), whereas Floyd-Warshall becomes competitive only on small, static networks once varied-source query volume `Q` exceeds the empirical break-even point.

---

## 1. Course Learning Outcomes (CLOs), Objectives, and WP Mapping

### 1.1 Project Objectives and Significance

1. Model a multi-station, multi-hospital city road network as a directed weighted graph with strict separation between **road-travel time (minutes)** and **algorithm computation time (milliseconds)**.
2. Implement syllabus-aligned greedy (Dijkstra) and dynamic-programming (Floyd-Warshall) shortest-path algorithms with explicit path reconstruction and route verification.
3. Derive worst-case asymptotic bounds from loop and heap operations, calculate illustrative growth proxies, and compare them against controlled empirical median timings across `V`, `E`, and `Q`.
4. Evaluate real-world dispatch trade-offs under congestion spikes, road closures, and unreachable destinations, and provide an interactive local web interface (`ambulance-sim ui`) for live demonstration.

### 1.2 CLO and Complex Problem Alignment

| CLO / WP | Official Assessment Focus | Project Evidence |
| :--- | :--- | :--- |
| **CLO 1 (C2, PLO 2)** | Explain greedy vs dynamic-programming approaches and graph modeling | Directed road-network model, representation analysis, and paradigm comparison |
| **CLO 2 (C4, PLO 3)** | Assess time complexity: derive and compare running times | Loop-level derivations, numerical growth proxy tables (`complexity.py`), and divergence analysis |
| **CLO 3 (C6, PLO 4)** | Design routing workflows, implement algorithms, and compare execution times | Heap-based Dijkstra, Floyd-Warshall, two-leg dispatch simulator, automated unit tests, and median benchmarks |
| **WP-1, WP-2, WP-3** | Depth of knowledge, conflicting requirements, and scaling analysis | Trade-off evaluation across graph size `V`, density `E`, query volume `Q`, and dynamic road updates |

---

## 2. Problem Analysis and Graph Modeling (CLO 1, CLO 3; WP-1)

### 2.1 Graph Formulation and Metric Separation

A city road network is modeled as a simple directed weighted graph `G = (V, E)`:

- **Vertices (`V`):** Intersections partitioned by semantic role into at least 3 ambulance stations, 2 hospitals, multiple emergency incident locations, and general intersections.
- **Directed Edges (`E`):** One-way road segments `(u, v)` with no self-loops (`u != v`) and at most one directed edge per ordered pair.
- **Nonnegative Weights:** Edge weights denote estimated **road-travel time in minutes** (`w >= 0`), strictly separated from **algorithm execution time in milliseconds** measured via `time.perf_counter_ns()`.
- **Reproducible Generator:** `generate_road_network()` in `src/ambulance_routing/graph.py` uses a deterministic `random.Random(seed)` instance. To ensure valid shortest-path comparisons across all pairs on synthetic benchmark graphs, a shuffled directed Hamiltonian cycle (`V` edges) establishes baseline reachability, and the remaining `E - V` distinct directed edges are sampled uniformly with travel times in `[1.0, 25.0]` minutes. A 20-vertex reproducible benchmark sample (`seed = 42`) is stored in `data/sample_city_network.json`, and an original 12-landmark Lahore Metro demonstration network is stored in `data/lahore_emergency_network.json`.

### 2.2 Graph Representation Choices and Runtime Impact

- **Adjacency List (Dijkstra):** Stored as `list[list[tuple[int, float]]]` using `O(V + E)` space. When vertex `u` is settled from the min-heap, Dijkstra inspects only the `deg+(u)` actual outgoing neighbors of `u` instead of scanning `V` columns, which is necessary to achieve `O((V + E) log V)` on sparse networks (`E = 4V`).
- **Adjacency Matrix (Floyd-Warshall):** Stored as a `V x V` float table (`0.0` on diagonal, `inf` where absent) using `O(V^2)` space. Floyd-Warshall performs `V^3` lookups of `dist[i][k]` and `dist[k][j]`, where `O(1)` random array indexing avoids neighbor-list scanning inside the inner loop.

### 2.3 Unreachable Destination Handling

Road closures or isolated districts can make an incident or hospital unreachable. Consistent rules are enforced in `src/ambulance_routing/dispatch.py`:

1. **Unreachable Incident:** If no candidate station has a finite directed path to `incident`, dispatch returns `feasible = False`, `status = "unreachable_incident"`, `total_travel_minutes = inf`, and `None` paths.
2. **Unreachable Hospital:** When hospital transport is required (`require_hospital = True`) and no hospital is reachable from `incident`, dispatch returns `feasible = False`, `status = "unreachable_hospital"`, and `total_travel_minutes = inf`, preserving the first-leg station-to-incident path for operator diagnostics.
3. **Closed Roads:** Road closures remove `(u, v)` from the active edge set (`close_road`), preserving nonnegative weights rather than assigning negative sentinels.

---

## 3. Algorithm Design, Comparison, and Verification (CLO 1, CLO 3; WP-1)

### 3.1 Greedy vs Dynamic-Programming Paradigms

- **Dijkstra (Greedy Single-Source Shortest Path):** Maintains tentative upper bounds `dist[v]` and greedily settles the unsettled vertex `u` with minimum `dist[u]` via a binary min-heap (`heapq`). Nonnegative edge weights guarantee that once `u` is popped at minimum distance, no future detour can reduce `dist[u]`. Lazy deletion (`if current_dist > dist[u]: continue`) avoids maintaining decrease-key heap pointers.
- **Floyd-Warshall (Dynamic Programming All-Pairs Shortest Path):** Computes shortest distances iteratively over allowed intermediate vertex sets `{0, ..., k}` using `dist_k[i][j] = min(dist_{k-1}[i][j], dist_{k-1}[i][k] + dist_{k-1}[k][j])`, paired with a `next_hop[i][j]` table for `O(L)` path reconstruction.
- **Dynamic Invalidation Rule:** Floyd-Warshall does **not** compute updated routes for free when an edge weight increases or a road closes; any network mutation invalidates the DP table and requires recomputation.

### 3.2 Side-by-Side Feature and Complexity Summary

| Attribute | Dijkstra (Adjacency List + Binary Min-Heap) | Floyd-Warshall (DP Matrices) |
| :--- | :--- | :--- |
| **Design Paradigm** | Greedy | Dynamic Programming |
| **Scope** | Single-source shortest paths (SSSP) | All-pairs shortest paths (APSP) |
| **Time Complexity (1 Query)** | `O((V + E) log V)` | `O(V^3)` preprocessing + `O(1)` distance lookup |
| **Time Complexity (`Q` Sources)** | `O(Q(V + E) log V)` | `O(V^3 + Q)` (distances) or `O(V^3 + Q L)` (with paths) |
| **Space Complexity** | `O(V + E)` | `O(V^2)` |
| **Road Weight Constraint** | Nonnegative weights (`w >= 0`) | No negative cycles (`w >= 0` in this model) |
| **Traffic / Closure Update** | Re-run query on updated adjacency list | Full `O(V^3)` matrix recomputation required |
| **Best Workload** | Single calls, sparse graphs, dynamic updates | Very high query volume `Q` on small static networks |

### 3.3 Path Verification and Automated Testing

Both algorithms reconstruct full vertex paths and are verified by `verify_path()` in `src/ambulance_routing/algorithms.py`, validating endpoints, edge membership, and edge-weight sums against reported travel minutes (`abs_tol = 1e-9`). All 21 unit and integration tests across `tests/` (`test_graph.py`, `test_algorithms.py`, `test_dispatch.py`, `test_complexity.py`, `test_city_demo.py`, `test_ui.py`) pass, including exhaustive all-pairs cross-checks between Dijkstra and Floyd-Warshall. Formal pseudocode is provided in `docs/PSEUDOCODE.md`.

### 3.4 Annotated Code Walkthrough

#### Heap-Based Dijkstra (`src/ambulance_routing/algorithms.py`, L75-L107)

```python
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
```

1. **L81-L90 (Bounds Check and Initialization):** Validates `source`/`target`, allocates `dist` (filled with `math.inf`, `0.0` at `source`) and `parents`, and initializes `heap` with `(0.0, source)`. Corresponds to the $\Theta(V)$ initialization term and $O(1)$ initial push in Section 4.2 step 1.
2. **L92-L95 (Heap Pop and Lazy-Deletion Skip):** Extracts the minimum pair `(current_dist, u)` in $O(\log H) = O(\log V)$ time (`L93`). If `current_dist > dist[u]` (`L94-L95`), `u` was already settled at a strictly smaller distance, so the stale heap entry is discarded without scanning `adj_list[u]`. Corresponds to the $O(E \log V)$ total heap-pop bound in Section 4.2 steps 3-4.
3. **L96-L97 (Optional Target Early Exit):** Terminates early if a single `target` was requested and `u == target` is popped at its optimal distance; worst-case asymptotic complexity remains $O((V + E)\log V)$ when `target` is `None` or settled last.
4. **L98-L101 (Neighbor Scan and Relaxation Test):** Iterates over outgoing edges `(v, weight)` of `u` once per settled vertex and validates nonnegative finite weights. Across all settled vertices, total loop executions are bounded by $\sum_{u \in V} \deg^+(u) \le E$, corresponding to Section 4.2 step 2.
5. **L102-L105 (Distance Update and Heap Push):** Whenever `candidate < dist[v]`, updates `dist[v]`, sets `parents[v] = u`, and pushes `(candidate, v)` onto the binary min-heap in $O(\log V)$ time. At most $E$ pushes occur, yielding the $O(E \log V)$ push term and combined $O((V + E)\log V)$ bound in Section 4.2 step 4.

#### Floyd-Warshall (`src/ambulance_routing/algorithms.py`, L110-L145)

```python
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
```

1. **L112-L116 (Matrix Validation and Allocation):** Verifies `adj_matrix` is `V x V`, copies `dist`, and allocates `next_hop`. Part of the $\Theta(V^2)$ initialization term in Section 4.3 step 1.
2. **L118-L128 (Base-Case Table Setup):** Double loop over `(i, j)` validates against `NaN` or negative weights, sets self-distances to `0.0` (`next_hop[i][i] = i`), and sets `next_hop[i][j] = j` for direct edges. Completes the $\Theta(V^2)$ initialization term in Section 4.3 step 1.
3. **L130-L134 (Outer `k` and Middle `i` Loops):** Iterates intermediate vertex `k` and source `i` across `0..n-1` (`V^2` outer pairs), caching row references `dist_k`, `dist_i`, and `dik`. Forms the outer two factors of the $\Theta(V^3)$ triple loop in Section 4.3 step 2.
4. **L135-L136 (`inf` Skip Guard):** Skips the inner `j` loop whenever `dik` is infinite, since `inf + dist_k[j]` cannot improve `dist_i[j]` under nonnegative weights. Saves inner iterations in early `k` rounds while remaining $\Theta(V^3)$ worst-case once pairs become finite (Section 4.3 step 2).
5. **L137-L143 (Inner `j` Relaxation and `next_hop` Update):** Iterates `j` across `0..n-1` (`V` steps), checking `dik + dist_k[j] < dist_i[j]` in $O(1)$ and updating both `dist_i[j]` and `next_i[j] = next_ik` to preserve shortest-path reconstruction. Accounts for the innermost $V$ factor of $\Theta(V^3)$ in Section 4.3 step 2.

#### Dispatch Wrapper Comparison (`src/ambulance_routing/dispatch.py`, L119-L273)

- **`dispatch_with_dijkstra` (`L119-L200`):** Loops `for s in candidate_stations` (`L142-L148`) calling `dijkstra_sssp(graph_adj, s, target=target_arg)` once per candidate station (3 calls when `station=None`) to select the closest station, then executes one more `dijkstra_sssp(graph_adj, incident, target=hospital)` (`L169`) to choose the closest hospital (`4` SSSP searches total), followed by `reconstruct_path`.
- **`dispatch_with_floyd` (`L203-L273`):** Executes no graph searches at dispatch time. It scans candidate stations via `floyd_result.query_distance(s, incident)` (`L222-L226`) and hospitals via `floyd_result.query_distance(incident, h)` (`L249-L253`), performing only $O(1)$ matrix lookups and `O(L)` `reconstruct_path` calls against the precomputed `O(V^3)` table.

---

## 4. Mathematical Time-Complexity Derivation (CLO 2; WP-3)

### 4.1 Model Assumptions

1. Simple directed graph `G = (V, E)` with `0 <= E <= V(V - 1)` and finite nonnegative edge weights `w(u, v) >= 0`.
2. Word-RAM model where arithmetic, comparisons, and array indexing execute in `O(1)` time.
3. Binary min-heap with lazy deletion (`heapq`), avoiding separate decrease-key index structures.

### 4.2 Heap-Based Dijkstra Derivation

1. **Initialization:** Allocating `dist[0..V-1]` and `parents[0..V-1]` takes $\Theta(V)$ operations; pushing `(0, source)` takes $O(1)$.
2. **Edge Relaxations:** Each vertex `u` is settled (accepted without skipping stale entries) at most once. When accepted, its outgoing list `adj_list[u]` is scanned, visiting $\deg^+(u)$ edges. Across all settled vertices, total edge inspections equal $\sum_{u \in V} \deg^+(u) \le E$.
3. **Heap Size and Operations:** Each successful relaxation inserts one `(candidate, v)` tuple, so at most $E + 1$ tuples enter the heap. Because $H \le E + 1 \le V^2$, each `heappush` and `heappop` costs $O(\log H) = O(\log(V^2)) = O(\log V)$.
4. **Total Bound:** Combining $\Theta(V)$ initialization, at most $E + 1$ pops at $O(\log V)$ each, and at most $E$ pushes at $O(\log V)$ each yields:
   $$T_{\text{Dijkstra}}(V, E) = O((V + E)\log V)$$
5. **Repeated `Q` Varied-Source Queries:** For `Q` dispatch calls originating from distinct sources (without single-source caching):
   $$T_{\text{Dijkstra}}(Q, V, E) = O(Q(V + E)\log V)$$
   - Sparse graphs ($E = 4V = \Theta(V)$): $O(Q V \log V)$.
   - Dense graphs ($E = \lfloor V(V-1)/4 \rfloor = \Theta(V^2)$): $O(Q V^2 \log V)$.

### 4.3 Floyd-Warshall Derivation

1. **Initialization:** Copying the `V x V` adjacency matrix and initializing `next_hop` requires $\Theta(V^2)$ operations.
2. **Triple Nested DP Loop:** The outer loop executes `V` iterations (`k`), the middle loop executes `V` iterations (`i`), and on connected graphs where `dist[i][k]` is finite, the inner loop executes `V` iterations (`j`) of $O(1)$ work. Thus preprocessing complexity is:
   $$T_{\text{Floyd-Prep}}(V) = \Theta(V^2) + \Theta(V^3) = \Theta(V^3)$$
3. **Query Lookups (`Q`):** Distance lookup `dist[u][v]` takes $O(1)$ time. For `Q` lookups (excluding path-output length):
   $$T_{\text{Floyd-Total}}(Q, V) = O(V^3 + Q)$$
   When reconstructing paths of average length $L \le V$, total lookup plus reconstruction takes $O(V^3 + QL)$.

### 4.4 Theoretical Break-Even Threshold

Repeated Dijkstra and Floyd-Warshall cross asymptotically when $Q(V + E)\log_2 V = V^3$, giving the crossover query count:
$$Q^* = \frac{V^3}{(V + E)\log_2 V}$$
For sparse networks ($E = 4V$), $Q^* = \Theta(V^2 / \log V)$ grows quadratically (modulo $\log V$). For dense networks ($E = \Theta(V^2)$), $Q^* = \Theta(V / \log V)$ grows much more slowly, allowing Floyd-Warshall to amortize sooner.

---

## 5. Numerical Complexity Calculations (CLO 2; WP-3)

> **Important Disclaimer:** Values in Tables 5.1 and 5.2 are **illustrative asymptotic growth proxies** (`(V + E) * log2(V)`, `V^3`, and `Q * (V + E) * log2(V)`), **not** exact CPU operation counts or measured execution times in milliseconds.

### 5.1 Single-Query and Break-Even Growth Proxies

| `V` | Density | `E` | `(V + E) log2(V)` (Dijkstra Proxy) | `V^3` (Floyd Proxy) | Theoretical Crossover `Q*` |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 20 | Sparse (`4V`) | 80 | 432.19 | 8,000 | 18.51 |
| 20 | Dense (`V(V-1)/4`) | 95 | 497.02 | 8,000 | 16.10 |
| 50 | Sparse (`4V`) | 200 | 1,410.96 | 125,000 | 88.59 |
| 50 | Dense (`floor(V(V-1)/4)`) | 612 | 3,736.23 | 125,000 | 33.46 |
| 100 | Sparse (`4V`) | 400 | 3,321.93 | 1,000,000 | 301.03 |
| 100 | Dense (`V(V-1)/4`) | 2,475 | 17,107.93 | 1,000,000 | 58.45 |
| 200 | Sparse (`4V`) | 800 | 7,643.86 | 8,000,000 | 1,046.59 |
| 200 | Dense (`V(V-1)/4`) | 9,950 | 77,585.14 | 8,000,000 | 103.11 |

### 5.2 Multi-Query Growth Proxies (`Q = 1, 10, 100`)

| `V` | Density | `Q = 1` Dijkstra | `Q = 10` Dijkstra | `Q = 100` Dijkstra | `Q = 1` Floyd (`V^3 + Q`) | `Q = 10` Floyd | `Q = 100` Floyd |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | Sparse | 432.19 | 4,321.93 | 43,219.28 | 8,001 | 8,010 | 8,100 |
| 20 | Dense | 497.02 | 4,970.22 | 49,702.17 | 8,001 | 8,010 | 8,100 |
| 50 | Sparse | 1,410.96 | 14,109.64 | 141,096.40 | 125,001 | 125,010 | 125,100 |
| 50 | Dense | 3,736.23 | 37,362.33 | 373,623.28 | 125,001 | 125,010 | 125,100 |
| 100 | Sparse | 3,321.93 | 33,219.28 | 332,192.81 | 1,000,001 | 1,000,010 | 1,000,100 |
| 100 | Dense | 17,107.93 | 171,079.30 | 1,710,792.97 | 1,000,001 | 1,000,010 | 1,000,100 |
| 200 | Sparse | 7,643.86 | 76,438.56 | 764,385.62 | 8,000,001 | 8,000,010 | 8,000,100 |
| 200 | Dense | 77,585.14 | 775,851.40 | 7,758,514.03 | 8,000,001 | 8,000,010 | 8,000,100 |

---

## 6. Empirical Execution-Time Comparison (CLO 2, CLO 3; WP-3)

All controlled experiments used `seed = 42` on identical generated networks in Python 3.12, reporting medians over 15 trials for single-query Dijkstra and 5 trials for Floyd preprocessing and end-to-end workloads (`results/raw_timings.json`). Because medians are taken over 15 trials (Dijkstra) and 5 trials (Floyd), single-digit-percent and occasional larger run-to-run variations (for example Floyd preprocessing at `V = 200` sparse measuring `310.68 ms` in the `Q = 1` row vs `251.32 ms` in the `Q = 10` row) reflect OS/timer noise rather than algorithmic differences.

### 6.1 Required Analysis Table

| Graph Size (`V`) | Sparse `E` | Dense `E` | Dijkstra Proxy (`Sparse / Dense`) | Floyd Proxy | Measured Dijkstra (ms) (`Sparse / Dense`) | Measured Floyd Prep (ms) (`Sparse / Dense`) | Empirical Break-Even `Q` (`Sparse / Dense`) |
| ---: | ---: | ---: | :--- | ---: | :--- | :--- | :--- |
| 20 | 80 | 95 | 432.19 / 497.02 | 8,000 | 0.0195 / 0.0223 | 0.4164 / 0.4518 | 21.4 / 20.3 |
| 50 | 200 | 612 | 1,410.96 / 3,736.23 | 125,000 | 0.0486 / 0.1004 | 4.2647 / 6.6929 | 87.8 / 66.7 |
| 100 | 400 | 2,475 | 3,321.93 / 17,107.93 | 1,000,000 | 0.1049 / 0.3770 | 54.4637 / 53.1081 | 519.2 / 140.9 |
| 200 | 800 | 9,950 | 7,643.86 / 77,585.14 | 8,000,000 | 0.2162 / 3.9220 | 299.8558 / 474.5327 | 1386.9 / 121.0 |

Empirical break-even `Q` is defined as measured Floyd preprocessing runtime (ms) divided by measured single-query Dijkstra runtime (ms), indicating the approximate number of varied-source queries needed to amortize Floyd preprocessing.

![Single-query Dijkstra vs Floyd-Warshall preprocessing time against V](../results/plots/runtime_vs_v_sparse_dense.png)

![Execution time against directed road segment count E](../results/plots/runtime_vs_e.png)

### 6.2 End-to-End Computational Time for `Q = 1, 10, 100` Varied-Source Queries

Each query workload cycles through **distinct source vertices** (`u_i = i mod V`, `v_i != u_i`) to exercise all-pairs utility rather than reusing a single-source cache. Reported `Prep`, `Queries`, and `Total` columns are independent medians across repeated end-to-end trials (hence `Total` can differ slightly from `median(Prep) + median(Queries)`).

| `V` | Density | `E` | `Q` | Dijkstra Prep + Queries (ms) | Dijkstra Total (ms) | Floyd Prep + Queries (ms) | Floyd Total (ms) | Faster Approach |
| ---: | :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- |
| 20 | sparse | 80 | 1 | 0.0174 + 0.0218 | 0.0392 | 0.4385 + 0.0024 | 0.4441 | Dijkstra |
| 20 | sparse | 80 | 10 | 0.0171 + 0.1922 | 0.2106 | 0.4167 + 0.0073 | 0.4244 | Dijkstra |
| 20 | sparse | 80 | 100 | 0.0180 + 2.0587 | 2.0749 | 0.4200 + 0.0664 | 0.4870 | Floyd-Warshall |
| 20 | dense | 95 | 1 | 0.0201 + 0.0242 | 0.0447 | 0.4321 + 0.0015 | 0.4348 | Dijkstra |
| 20 | dense | 95 | 10 | 0.0196 + 0.2306 | 0.2510 | 0.4296 + 0.0074 | 0.4382 | Dijkstra |
| 20 | dense | 95 | 100 | 0.0205 + 2.2717 | 2.2932 | 0.4321 + 0.0831 | 0.5197 | Floyd-Warshall |
| 50 | sparse | 200 | 1 | 0.0414 + 0.0533 | 0.0975 | 4.2902 + 0.0037 | 4.2939 | Dijkstra |
| 50 | sparse | 200 | 10 | 0.0461 + 0.5698 | 0.6207 | 4.1865 + 0.0109 | 4.1975 | Dijkstra |
| 50 | sparse | 200 | 100 | 0.0469 + 5.1701 | 5.2149 | 4.1332 + 0.0736 | 4.2070 | Floyd-Warshall |
| 50 | dense | 612 | 1 | 0.1313 + 0.1032 | 0.3634 | 6.6367 + 0.0044 | 6.6414 | Dijkstra |
| 50 | dense | 612 | 10 | 0.1128 + 1.0552 | 1.1754 | 6.8009 + 0.0102 | 6.8111 | Dijkstra |
| 50 | dense | 612 | 100 | 0.1209 + 10.5128 | 10.6379 | 6.6681 + 0.0759 | 6.7658 | Floyd-Warshall |
| 100 | sparse | 400 | 1 | 0.0845 + 0.1071 | 0.1916 | 33.9753 + 0.0061 | 33.9817 | Dijkstra |
| 100 | sparse | 400 | 10 | 0.0880 + 1.1015 | 1.1893 | 44.6494 + 0.0201 | 44.6654 | Dijkstra |
| 100 | sparse | 400 | 100 | 0.1121 + 10.8288 | 10.9521 | 39.2805 + 0.0931 | 39.3736 | Dijkstra |
| 100 | dense | 2,475 | 1 | 0.5429 + 0.3734 | 0.9146 | 52.4055 + 0.0059 | 52.4114 | Dijkstra |
| 100 | dense | 2,475 | 10 | 0.5278 + 3.8400 | 4.3609 | 53.8209 + 0.0141 | 53.8401 | Dijkstra |
| 100 | dense | 2,475 | 100 | 0.5816 + 38.0779 | 38.6131 | 54.2870 + 0.0839 | 54.3718 | Dijkstra |
| 200 | sparse | 800 | 1 | 0.3687 + 0.4353 | 0.8267 | 310.6771 + 0.0100 | 310.6871 | Dijkstra |
| 200 | sparse | 800 | 10 | 0.1792 + 2.2371 | 2.4264 | 251.3208 + 0.0276 | 251.3738 | Dijkstra |
| 200 | sparse | 800 | 100 | 0.2419 + 22.8048 | 23.0281 | 287.1900 + 0.1737 | 287.5642 | Dijkstra |
| 200 | dense | 9,950 | 1 | 4.0263 + 2.0748 | 6.1012 | 678.0215 + 0.0107 | 678.0322 | Dijkstra |
| 200 | dense | 9,950 | 10 | 3.2034 + 13.9376 | 17.0781 | 457.5266 + 0.0215 | 457.5621 | Dijkstra |
| 200 | dense | 9,950 | 100 | 3.4747 + 143.7461 | 147.2208 | 510.1740 + 0.1489 | 510.4522 | Dijkstra |

If all `Q` requests shared the same single source (e.g., all ambulances dispatched from one central station), Dijkstra would run only once followed by `O(1)` array lookups, eliminating Floyd's multi-source benefit completely.

![End-to-end computational cost across Q = 1, 10, 100](../results/plots/end_to_end_vs_q.png)

### 6.3 Explaining Disagreements with Asymptotic Predictions

1. **Higher Empirical Break-Even `Q` vs Theoretical `Q*`:** Comparing theoretical `Q*` (Section 5.1) against empirical break-even `Q` (Section 6.1) across `V`: at `V = 20`, `18.51 / 16.10` vs `21.4 / 20.3`; at `V = 50`, `88.59 / 33.46` vs `87.8 / 66.7`; at `V = 100`, `301.03 / 58.45` vs `519.2 / 140.9`; and at `V = 200`, `1046.59 / 103.11` vs `1386.9 / 121.0`. The empirical break-even `Q` is consistently larger (with `V = 50` sparse essentially tied within timer noise), which explains why Dijkstra still wins at `Q = 100` on `V = 100` dense (`38.61 ms` vs `54.37 ms`) and `V = 200` dense (`147.22 ms` vs `510.45 ms`) even though `100 > Q*` at `V = 100`. This occurs because CPython's `heapq` executes heap operations in compiled C (`_heapq`), giving Dijkstra a much smaller per-operation constant factor `c_D` than Floyd's `V^3` pure-Python bytecode loop iterations (`c_F >> c_D`).
2. **Density Dependence and Timing Noise in Floyd Preprocessing:** Although asymptotic Floyd is $\Theta(V^3)$ independent of `E`, empirical preprocessing times vary between sparse and dense graphs (`299.86 ms` vs `474.53 ms` at `V = 200`). This gap comes from the `if math.isinf(dik): continue` skip during early `k` rounds (before paths propagate across the graph) and from how many inner relaxations (`candidate < dist_i[j]`) succeed and trigger `dist` and `next_hop` writes; at `V = 100`, sparse and dense timings are nearly identical (`54.46 ms` vs `53.11 ms`), indicating that part of the observed variation across runs is timing noise.
3. **Graph Scale Sensitivity at `V = 20`:** At `V = 20`, single-query Dijkstra takes ~`20 microseconds`, where Python function-call overhead masks the small edge difference (`E = 80` vs `E = 95`).

![Theoretical proxy crossover vs empirical runtime crossover](../results/plots/proxy_vs_empirical.png)

---

## 7. Dynamic Traffic, Road Closures, and City Demonstration (CLO 2, CLO 3; WP-2, WP-3)

### 7.1 Lahore Metro Emergency Network Demonstration (`V = 12, E = 27`)

An original 12-landmark Lahore road network (`data/lahore_emergency_network.json`, 3 ambulance stations, 2 hospitals, 3 incident zones) illustrates two-leg dispatch correctness and dynamic rerouting:

- **Baseline (`Liberty Incident`, vertex `5`):** Both Dijkstra and Floyd select `Gulberg Station (0) -> Kalma Chowk (8) -> Liberty Incident (5) -> Mozang Chungi (10) -> Services Hospital (3)` in **14.0 minutes** (`7.0 min` station-to-incident + `7.0 min` incident-to-hospital).
- **Dynamic Congestion + Closure:** Applying peak congestion on `(0, 8)` (`4.0 -> 20.0 min`) and closing road `(5, 10)` forces both algorithms to switch station and hospital, selecting `Shadman Station (2) -> Kalma Chowk (8) -> Liberty Incident (5) -> Canal Bank (9) -> Barkat Market (11) -> Jinnah Hospital (4)` in **22.0 minutes** (`9.0 min` + `13.0 min`).

![Lahore baseline optimal dispatch and candidate comparison](../results/plots/demo_baseline_routes.png)

![Floyd-Warshall all-pairs shortest travel time matrix on Lahore demo](../results/plots/demo_floyd_matrix.png)

![Lahore dynamic reroute after congestion and road closure](../results/plots/demo_dynamic_reroute.png)

Additionally, running `python3 -m ambulance_routing.cli demo` on the `V = 20` synthetic sparse network (`seed = 42`) and unreachable scenario (`seed = 99`) verifies `feasible = False, status = "unreachable_incident"` when an incident is disconnected.

### 7.2 Scaling of Update-to-Answer Runtime

| `V` | Density | Update Kind | Before (min) | After (min) | Dijkstra Update-to-Answer (ms) | Floyd Recompute + Answer (ms) | Dijkstra Speedup |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 20 | sparse | congestion | 12.52 | 16.08 | 0.1165 | 0.4172 | 3.58x |
| 20 | sparse | closure | 12.52 | 16.08 | 0.1111 | 0.4376 | 3.94x |
| 20 | dense | congestion | 12.52 | 16.08 | 0.1228 | 0.4505 | 3.67x |
| 20 | dense | closure | 12.52 | 16.08 | 0.1198 | 0.4341 | 3.62x |
| 50 | sparse | congestion | 45.14 | 55.01 | 0.2784 | 4.1658 | 14.96x |
| 50 | sparse | closure | 45.14 | 55.01 | 0.2808 | 4.1601 | 14.82x |
| 50 | dense | congestion | 18.25 | 19.42 | 0.5637 | 6.7368 | 11.95x |
| 50 | dense | closure | 18.25 | 19.42 | 0.5841 | 6.7314 | 11.53x |
| 100 | sparse | congestion | 74.09 | 76.07 | 0.5885 | 35.3399 | 60.05x |
| 100 | sparse | closure | 74.09 | 76.07 | 0.5941 | 34.9785 | 58.87x |
| 100 | dense | congestion | 13.27 | 15.84 | 3.0055 | 55.2578 | 18.39x |
| 100 | dense | closure | 13.27 | 15.84 | 2.7111 | 53.9445 | 19.90x |
| 200 | sparse | congestion | 68.04 | 74.85 | 1.2327 | 298.6065 | 242.25x |
| 200 | sparse | closure | 68.04 | 74.85 | 1.3146 | 270.2150 | 205.54x |
| 200 | dense | congestion | 11.89 | 12.42 | 8.7113 | 454.3509 | 52.16x |
| 200 | dense | closure | 11.89 | 12.42 | 9.9003 | 683.4870 | 69.04x |

![Dynamic update runtime trade-off](../results/plots/dynamic_update_tradeoff.png)

**Trade-Off Analysis:** Two-leg dispatch currently evaluates each of the 3 stations individually plus 1 search from the incident (`4` Dijkstra calls total, `O((V + E) log V)`), taking `1.23 - 9.90 ms` at `V = 200`. Running a single Dijkstra on the reversed graph from the incident would find the nearest station in one pass (`2` calls total instead of `4`); thus the current implementation is a conservative baseline that makes Dijkstra slower than necessary, meaning Dijkstra's true advantage over Floyd can only grow. Recomputing Floyd-Warshall's `O(V^3)` table takes `270.22 - 683.49 ms` (`52x to 242x` slower). Unless hundreds of varied-source calls arrive before the next road update, Floyd's table is invalidated before its preprocessing cost can be amortized.

---

## 8. Algorithmic Decision, Limits, and Future Improvements (CLO 1, CLO 2, CLO 3; WP-2, WP-3)

### 8.1 Workload Recommendations

1. **(a) Single Emergency Call (`Q = 1`):** Choose **Heap-Based Dijkstra**. Both asymptotic bounds (`O((V + E) log V)` vs `O(V^3)`) and empirical medians (`9.73x to 375.82x` faster end-to-end across all tested configs) establish Dijkstra as decisively superior.
2. **(b) Many Calls on a Stable Network (`Q >> Q*`):** Choose **Floyd-Warshall** only when the graph is static, `O(V^2)` memory is acceptable, and varied-source query volume exceeds the empirical break-even point (`Q = 100` favors Floyd at `V <= 50`; at `V = 100` and `V = 200`, Floyd requires roughly `Q > 140 - 1387` queries in CPython depending on density). On city-scale sparse networks (`V >= 1000`), repeated Dijkstra (`O(Q V log V)`) remains preferable in both time and `O(V + E)` space.
3. **(c) Frequent Traffic Changes:** Choose **Heap-Based Dijkstra**. Recomputing routes on demand avoids paying `O(V^3)` preprocessing repeatedly during peak-hour congestion or sequential road closures.

### 8.2 Limits of Experimental Design

- **Synthetic vs Planar Road Topology:** Uniform random edge sampling does not capture planar street grids or bounded intersection degree (`deg <= 4`). Real cities are consistently sparse (`E = O(V)`), reinforcing Dijkstra's advantage.
- **Scale Ceiling (`V <= 200`):** Production city graphs contain `10^4 - 10^6` intersections, where `O(V^2)` space and `O(V^3)` Floyd time are infeasible.
- **Interpreter Constant Factors:** Timing ratios reflect CPython 3.12 (`_heapq` in C vs pure-Python nested loops); compiled C++/Rust implementations reduce Floyd's constant factor `c_F`, moving empirical crossovers closer to theoretical proxy ratios.
- **Full Recomputation vs Incremental Dynamic APSP:** Only full Floyd recomputation was tested; specialized incremental APSP maintenance algorithms were outside the syllabus scope.

### 8.3 Future Improvements

1. Replace the per-station forward Dijkstra loop (3 station calls + 1 incident call = 4 calls) with a single reverse-graph Dijkstra from the incident (reducing dispatch from 4 calls to 2 calls total).
2. Integrate OpenStreetMap road networks and real-time traffic feed adapters for city-scale validation.
3. Add goal-directed A* search (using geographic Euclidean/Haversine heuristics) and Contraction Hierarchies to accelerate single-pair dispatch on `V > 10^4` graphs.
4. Support ambulance fleet availability and multi-unit dispatch queueing.

---

## 9. Conclusion

This study modeled emergency ambulance routing as a directed shortest-path problem and rigorously evaluated greedy (heap-based Dijkstra) versus dynamic-programming (Floyd-Warshall) approaches. Mathematical derivations, numerical growth proxies, controlled empirical medians across `V`, `E`, and `Q`, and dynamic traffic/closure experiments consistently confirm that heap-based Dijkstra is the superior operational choice for single dispatches, sparse road networks, and dynamic traffic environments, while Floyd-Warshall is justified only when answering large batches of varied-source queries on small, static graphs.

---

## 10. References

1. Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2022). *Introduction to Algorithms* (4th ed.). MIT Press. (Chapter 22: Single-Source Shortest Paths; Chapter 23: All-Pairs Shortest Paths).
2. Kleinberg, J., & Tardos, E. (2005). *Algorithm Design*. Pearson. (Greedy Algorithms; Dynamic Programming).
3. Python Software Foundation. *heapq - Heap queue algorithm* and *time.perf_counter_ns* (Python 3.12 Standard Library Documentation).
