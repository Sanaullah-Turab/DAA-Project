# Emergency Ambulance Route Optimization: Time-Complexity Analysis of Shortest-Path Algorithms

**Course:** Design and Analysis of Algorithms (BS-AI 5A)
**Institution:** Bahria University, Islamabad Campus
**Deliverable:** Complex Computing Problem (CCP) Report

---

## 1. Course Learning Outcomes (CLOs) and Complex Problem Mapping

| CLO / WP | Assessment Focus | Project Evidence |
| :--- | :--- | :--- |
| **CLO 1 (C2, PLO 2)** | Explain greedy vs dynamic-programming paradigms and graph modeling | Directed road-network formulation, representation trade-offs, and paradigm comparison in `src/ambulance_routing/` |
| **CLO 2 (C4, PLO 3)** | Derive and compare time complexity mathematically and numerically | Loop-level derivations, numerical growth proxy tables (`complexity.py`), and divergence analysis |
| **CLO 3 (C6, PLO 4)** | Design routing workflows, implement algorithms, and benchmark empirically | Heap-based Dijkstra, Floyd-Warshall, two-leg ambulance dispatch simulator, unit tests, and median benchmarks |
| **WP-1, WP-2, WP-3** | Depth of knowledge, conflicting requirements, and scaling analysis | Trade-off evaluation across graph size `V`, density `E`, query volume `Q`, and dynamic updates |

---

## 2. Problem Analysis and Graph Modeling (CLO 1, CLO 3; WP-1)

### 2.1 Graph Formulation and Metric Separation

A city road network is modeled as a simple directed weighted graph `G = (V, E)`:
- **Vertices (`V`):** Road intersections partitioned by semantic role into at least 3 ambulance stations (`Station-1` .. `Station-3`), 2 hospitals (`Hospital-1` .. `Hospital-2`), multiple emergency incident locations (`Incident-1` .. `Incident-4`), and general intersections (`Intersection-*`).
- **Directed Edges (`E`):** One-way road segments `(u, v)` with no self-loops (`u != v`) and at most one directed edge per ordered pair.
- **Nonnegative Weights:** Edge weights represent estimated **road-travel time in minutes** (`w >= 0`), strictly separated from **algorithm execution time in milliseconds** measured via `time.perf_counter_ns()`.
- **Reproducible Generator:** `generate_road_network()` in [graph.py](file:///home/sanaullah/University-Stuff/DAA-Project/src/ambulance_routing/graph.py) uses an isolated `random.Random(seed)` instance. To ensure valid shortest-path comparisons across all pairs on benchmark graphs, a shuffled directed Hamiltonian cycle (`V` edges) establishes baseline reachability, and the remaining `E - V` distinct directed edges are sampled uniformly with travel times rounded to two decimal places in `[1.0, 25.0]` minutes. A reproducible sample city network (`V = 20, E = 80, seed = 42`) is saved in [sample_city_network.json](file:///home/sanaullah/University-Stuff/DAA-Project/data/sample_city_network.json).

### 2.2 Graph Representation Choices and Runtime Impact

- **Adjacency List (used by Dijkstra):** Implemented as `list[list[tuple[int, float]]]` occupying `O(V + E)` space. Extracting vertex `u` from the min-heap only iterates over outgoing edges of `u` in `O(deg+(u))` time rather than scanning all `V` columns, which is essential to achieve `O((V + E) log V)` on sparse road networks (`E = 4V`).
- **Adjacency Matrix (used by Floyd-Warshall):** Implemented as an `V x V` float table occupying `O(V^2)` space (`0.0` on diagonal, `inf` where absent). Floyd-Warshall performs `V^3` accesses to `dist[i][k]` and `dist[k][j]`; contiguous `O(1)` indexing avoids adjacency-list linear scans inside the inner loop.

### 2.3 Unreachable Destination Handling

Real road closures or disconnected districts can isolate an incident or hospital. Consistent rules are enforced in [dispatch.py](file:///home/sanaullah/University-Stuff/DAA-Project/src/ambulance_routing/dispatch.py):
1. **Unreachable Incident:** If no candidate station has a finite path to `incident`, dispatch returns `feasible = False`, `status = "unreachable_incident"`, `total_travel_minutes = inf`, and `None` paths.
2. **Unreachable Hospital:** When hospital transport is required (`require_hospital = True`) and no hospital is reachable from `incident`, dispatch returns `feasible = False`, `status = "unreachable_hospital"`, `total_travel_minutes = inf`, preserving the first-leg arrival time for operator visibility while rejecting complete two-leg routing.
3. **Closed Roads:** Road closures physically remove `(u, v)` from the edge map (`close_road`), keeping all remaining weights nonnegative rather than introducing negative sentinel values.

---

## 3. Algorithm Implementations and Correctness Verification (CLO 1, CLO 3; WP-1)

### 3.1 Greedy vs Dynamic Programming Paradigms

- **Dijkstra (Greedy Single-Source Shortest Path):** Maintains tentative upper bounds `dist[v]` and greedily settles the unsettled vertex `u` with minimum `dist[u]` via a binary min-heap (`heapq`). Because all edge weights are nonnegative, settling `u` guarantees `dist[u]` is final since any future detour through unsettled vertices has nonnegative additional cost. Lazy deletion (`if current_dist > dist[u]: continue`) avoids needing a decrease-key heap index map.
- **Floyd-Warshall (Dynamic Programming All-Pairs Shortest Path):** Computes `dist[i][j]` iteratively across intermediate vertex prefixes `{0, ..., k}` using the recurrence:
  `dist_k[i][j] = min(dist_{k-1}[i][j], dist_{k-1}[i][k] + dist_{k-1}[k][j])`.
  A companion `next_hop[i][j]` matrix tracks the first hop after `i` on the shortest path to `j`, enabling `O(L)` path reconstruction for a path of `L` edges.
- **Dynamic Invalidation Rule:** Floyd-Warshall does **not** automatically adapt to weight increases or road closures. Any modification to `G` invalidates the precomputed `dist` and `next_hop` matrices, requiring recomputation before answering new queries.

### 3.2 Path Verification and Automated Testing

Both algorithms reconstruct explicit vertex sequences and are validated by `verify_path()` in [algorithms.py](file:///home/sanaullah/University-Stuff/DAA-Project/src/ambulance_routing/algorithms.py), checking endpoint matching, edge existence in `G`, and edge-weight summation against reported travel minutes (`abs_tol = 1e-9`). All 15 unit tests in `tests/` (`test_graph.py`, `test_algorithms.py`, `test_dispatch.py`, `test_complexity.py`) pass, including exhaustive all-pairs cross-checks between Dijkstra and Floyd-Warshall on sparse and dense networks. Formal pseudocode is provided in [PSEUDOCODE.md](file:///home/sanaullah/University-Stuff/DAA-Project/docs/PSEUDOCODE.md).

---

## 4. Mathematical Time-Complexity Derivation (CLO 2; WP-3)

### 4.1 Assumptions

1. Simple directed graph `G = (V, E)` with `0 <= E <= V(V - 1)` and finite nonnegative edge weights `w(u, v) >= 0`.
2. Word-RAM computation model where arithmetic, comparison, and array indexing take `O(1)` time.
3. Binary min-heap implemented with lazy deletion (standard `heapq` pattern), without decrease-key pointers.

### 4.2 Heap-Based Dijkstra Derivation

1. **Initialization:** Allocating and filling `dist[0..V-1]` and `parents[0..V-1]` requires `Theta(V)` operations. Pushing `(0, source)` takes `O(1)`.
2. **Relaxation and Heap Operations:** Each vertex `u` is accepted (not skipped by `current_dist > dist[u]`) at most once. When accepted, its outgoing adjacency list `adj_list[u]` is scanned, visiting `deg+(u)` edges. Across all accepted vertices, total edge inspections equal `sum(deg+(u)) <= E`.
3. **Heap Size Bound:** Each successful relaxation pushes one `(candidate, v)` pair onto the heap, so total pushes are at most `1 + E`. Hence heap size `H <= E + 1 <= V^2`, meaning each `heappush` and `heappop` costs `O(log H) = O(log(V^2)) = O(log V)`.
4. **Total Pops:** Since every pushed item is popped at most once before termination, total `heappop` calls are at most `E + 1`, taking `O(E log V)`. Combining initialization `Theta(V)`, pops `O(E log V)`, and pushes `O(E log V)` gives worst-case single-source runtime:
   $$T_{\text{Dijkstra}}(V, E) = O((V + E) \log V)$$
5. **Multiple Different-Source Queries (`Q`):** When `Q` dispatch requests originate from distinct sources, each call executes independently (assuming no single-source cache hits):
   $$T_{\text{Dijkstra}}(Q, V, E) = O(Q(V + E) \log V)$$
6. **Density Regimes:**
   - Sparse (`E = 4V = Theta(V)`): `O(Q V log V)`.
   - Dense (`E = floor(V(V - 1)/4) = Theta(V^2)`): `O(Q V^2 log V)`.

### 4.3 Floyd-Warshall Derivation

1. **Initialization:** Copying the `V x V` adjacency matrix and initializing `next_hop[0..V-1][0..V-1]` requires `Theta(V^2)` operations.
2. **Triple Nested DP Loop:** The outer loop runs `k = 0 .. V - 1` (`V` iterations), the middle loop runs `i = 0 .. V - 1` (`V` iterations), and on connected graphs where `dist[i][k]` is finite, the inner loop runs `j = 0 .. V - 1` (`V` iterations). Each inner step performs one addition, one comparison, and at most two `O(1)` table writes. Total DP work is:
   $$T_{\text{Floyd-Prep}}(V) = \Theta(V^2) + \Theta(V^3) = \Theta(V^3)$$
3. **Query Lookup (`Q`):** Once preprocessed, distance lookup `dist[u][v]` takes `O(1)` time regardless of `u` or `v`. For `Q` distance queries (excluding path-output length):
   $$T_{\text{Floyd-Total}}(Q, V) = O(V^3 + Q)$$
   When reconstructing paths of average hop length `L <= V`, total lookup plus reconstruction takes `O(V^3 + Q L)`.

### 4.4 Theoretical Break-Even Point

Asymptotically, Floyd-Warshall becomes preferable to repeated Dijkstra when `Q * (V + E) log2 V > V^3`, giving the crossover query threshold:
$$Q^* = \frac{V^3}{(V + E) \log_2 V}$$
For sparse graphs (`E = 4V`), `Q* = Theta(V^2 / log V)`, which grows rapidly with `V`. For dense graphs (`E = Theta(V^2)`), `Q* = Theta(V / log V)`, meaning Floyd amortizes much sooner on dense networks.

---

## 5. Numerical Complexity Calculations (CLO 2; WP-3)

> **Important Note:** The numerical values below are **illustrative asymptotic growth proxies** (`(V + E) * log2(V)`, `V^3`, and `Q * (V + E) * log2(V)`), **not** exact CPU operation counts or measured execution times in milliseconds.

### 5.1 Single-Run and Break-Even Proxies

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

### 5.2 Multi-Query Proxies (`Q = 1, 10, 100`)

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

Source table: [complexity_proxies.csv](file:///home/sanaullah/University-Stuff/DAA-Project/results/complexity_proxies.csv).

---

## 6. Empirical Execution-Time Comparison (CLO 2, CLO 3; WP-3)

Benchmarks were executed with `seed = 42` in Python 3.12 on identical generated networks, recording medians over 15 repeated trials for single-query Dijkstra and 5 repeated trials for Floyd preprocessing and end-to-end workloads (raw samples stored in [raw_timings.json](file:///home/sanaullah/University-Stuff/DAA-Project/results/raw_timings.json)).

### 6.1 Required Analysis Table

| Graph Size (`V`) | Sparse `E` | Dense `E` (exact) | Dijkstra Growth Proxy (`Sparse / Dense`) | Floyd Growth Proxy | Measured Dijkstra (ms) (`Sparse / Dense`) | Measured Floyd Preprocessing (ms) (`Sparse / Dense`) |
| ---: | ---: | ---: | :--- | ---: | :--- | :--- |
| 20 | 80 | 95 | 432.19 / 497.02 | 8,000 | 0.0525 / 0.0191 | 0.4944 / 0.6150 |
| 50 | 200 | 612 | 1,410.96 / 3,736.23 | 125,000 | 0.0467 / 0.0880 | 5.4082 / 9.3927 |
| 100 | 400 | 2,475 | 3,321.93 / 17,107.93 | 1,000,000 | 0.0902 / 0.3288 | 44.3167 / 69.4798 |
| 200 | 800 | 9,950 | 7,643.86 / 77,585.14 | 8,000,000 | 0.2010 / 2.9732 | 334.9222 / 1,227.9352 |

![Single-query Dijkstra vs Floyd-Warshall preprocessing runtime](../results/plots/runtime_vs_v_sparse_dense.png)

### 6.2 End-to-End Computational Time for `Q = 1, 10, 100` Varied-Source Queries

To properly evaluate all-pairs utility, each query workload cycles through **distinct source vertices** (`u_i = i mod V`, `v_i != u_i`) so a single-source cache cannot eliminate repeated Dijkstra runs. End-to-end time includes graph structure preparation (adjacency list build for Dijkstra; adjacency matrix build + DP table for Floyd) plus executing all `Q` path queries and reconstructions.

| `V` | Density | `E` | `Q` | Dijkstra Prep + Queries (ms) | Dijkstra Total (ms) | Floyd Prep + Queries (ms) | Floyd Total (ms) | Faster Approach |
| ---: | :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- |
| 20 | sparse | 80 | 1 | 0.0171 + 0.0195 | 0.0366 | 0.5494 + 0.0049 | 0.5580 | Dijkstra |
| 20 | sparse | 80 | 10 | 0.0179 + 0.1930 | 0.2100 | 0.4685 + 0.0096 | 0.4805 | Dijkstra |
| 20 | sparse | 80 | 100 | 0.0296 + 3.2401 | 3.2948 | 0.4417 + 0.0801 | 0.5526 | Floyd-Warshall |
| 20 | dense | 95 | 1 | 0.0224 + 0.0235 | 0.0553 | 0.4496 + 0.0025 | 0.4525 | Dijkstra |
| 20 | dense | 95 | 10 | 0.0211 + 0.2101 | 0.2310 | 0.4520 + 0.0069 | 0.4582 | Dijkstra |
| 20 | dense | 95 | 100 | 0.0242 + 2.4262 | 2.4501 | 0.4536 + 0.0564 | 0.5089 | Floyd-Warshall |
| 50 | sparse | 200 | 1 | 0.0447 + 0.0492 | 0.1031 | 5.4391 + 0.0053 | 5.4490 | Dijkstra |
| 50 | sparse | 200 | 10 | 0.0423 + 0.5145 | 0.5568 | 5.0559 + 0.0136 | 5.0696 | Dijkstra |
| 50 | sparse | 200 | 100 | 0.0563 + 6.1147 | 6.1683 | 5.5805 + 0.0858 | 5.6513 | Floyd-Warshall |
| 50 | dense | 612 | 1 | 0.1659 + 0.0990 | 0.2642 | 7.7791 + 0.0053 | 7.7844 | Dijkstra |
| 50 | dense | 612 | 10 | 0.1360 + 1.1167 | 1.2733 | 9.0530 + 0.0134 | 9.0665 | Dijkstra |
| 50 | dense | 612 | 100 | 0.1513 + 11.5227 | 11.6668 | 8.0858 + 0.1775 | 8.2632 | Floyd-Warshall |
| 100 | sparse | 400 | 1 | 0.0916 + 0.0972 | 0.1888 | 45.3168 + 0.0065 | 45.3428 | Dijkstra |
| 100 | sparse | 400 | 10 | 0.1137 + 1.1994 | 1.3498 | 43.7998 + 0.0235 | 43.8414 | Dijkstra |
| 100 | sparse | 400 | 100 | 0.1308 + 11.9153 | 12.1052 | 47.0836 + 0.1022 | 47.1647 | Dijkstra |
| 100 | dense | 2,475 | 1 | 0.6382 + 0.3618 | 1.0000 | 68.5434 + 0.0068 | 68.5502 | Dijkstra |
| 100 | dense | 2,475 | 10 | 0.6583 + 3.8339 | 4.5165 | 72.7566 + 0.0164 | 72.7730 | Dijkstra |
| 100 | dense | 2,475 | 100 | 1.2760 + 95.5363 | 96.7669 | 144.1472 + 0.1847 | 144.3319 | Dijkstra |
| 200 | sparse | 800 | 1 | 0.2117 + 0.1951 | 0.4429 | 320.1394 + 0.0089 | 320.1460 | Dijkstra |
| 200 | sparse | 800 | 10 | 0.2122 + 2.2260 | 2.4307 | 378.2885 + 0.0370 | 378.3190 | Dijkstra |
| 200 | sparse | 800 | 100 | 0.4978 + 49.3113 | 49.8092 | 324.9710 + 0.1372 | 325.1019 | Dijkstra |
| 200 | dense | 9,950 | 1 | 7.4791 + 4.3543 | 11.9871 | 793.3142 + 0.0097 | 793.3208 | Dijkstra |
| 200 | dense | 9,950 | 10 | 8.3115 + 45.6698 | 52.9894 | 666.5714 + 0.0342 | 666.6130 | Dijkstra |
| 200 | dense | 9,950 | 100 | 4.4945 + 169.7167 | 174.2112 | 637.9999 + 0.1479 | 638.1195 | Dijkstra |

Note: If all `Q` requests shared the same single source (e.g., all ambulances dispatched from one central depot), Dijkstra would only execute once (`0.05 ms` to `2.97 ms`), followed by `O(1)` distance lookups into its single `dist` array, eliminating Floyd's multi-source advantage altogether.

![End-to-end runtime across query volume Q](../results/plots/end_to_end_vs_q.png)

### 6.3 Explaining Disagreements with Asymptotic Predictions

Empirical timings match the overall scaling shapes (`Theta(V^3)` steep cubic growth for Floyd vs `O((V+E) log V)` for Dijkstra), yet show three notable divergences from raw growth proxies:

1. **Higher Empirical Crossover `Q*` on Large Dense Graphs:** At `V = 100` dense, the numerical proxy ratio `V^3 / ((V + E) log2 V) = 58.45` predicts Floyd should overtake Dijkstra well before `Q = 100`. Empirically, Dijkstra still wins at `Q = 100` (`96.77 ms` vs `144.33 ms`), and similarly at `V = 200` dense (`174.21 ms` vs `638.12 ms`, despite proxy `Q* = 103.11`). This happens because CPython's `heapq` executes heap operations in compiled C (`_heapq`), giving Dijkstra a much smaller per-operation constant factor `c_D`, whereas Floyd-Warshall runs `V^3` pure-Python bytecode loop iterations and nested list lookups (`c_F >> c_D`).
2. **Density Dependence in Floyd Preprocessing:** Asymptotically, Floyd-Warshall is `Theta(V^3)` independent of `E`. Empirically, at `V = 200`, sparse Floyd takes `334.92 ms` while dense Floyd takes `1,227.94 ms`. In sparse graphs, `dist[i][k]` remains `inf` during early `k` iterations, triggering the `if math.isinf(dik): continue` skip and avoiding many inner `j` iterations and `next_hop` writes. In dense graphs (`25%` edge fill), most `(i, k)` entries are reachable immediately, executing nearly all `V^3` inner relaxations.
3. **Sub-millisecond Variance at `V = 20`:** At `V = 20`, single-query Dijkstra executes in ~`19 - 53 microseconds`, where Python function-call overhead and CPU timer/cache state slightly overshadow the small edge-count difference between `E = 80` and `E = 95`.

![Theoretical proxy crossover vs empirical crossover](../results/plots/proxy_vs_empirical.png)

---

## 7. Dynamic Traffic and Road Closures (CLO 2, CLO 3; WP-2, WP-3)

### 7.1 Concrete Dispatch Demonstration (`V = 20, E = 80, seed = 42`)

Running `python3 -m ambulance_routing.cli demo` on [sample_city_network.json](file:///home/sanaullah/University-Stuff/DAA-Project/data/sample_city_network.json) demonstrates route correctness, travel-time changes, and unreachable detection:
- **Baseline Call (`Incident 5`):** Both algorithms select `Station-3 (2)` -> `Incident 5` -> `Hospital-1 (3)` via `[2, 19, 5, 7, 2, 3]` with total road-travel time `31.22 min` (Dijkstra compute `0.3284 ms`; Floyd lookup `0.0153 ms` after preprocessing).
- **Update 1 (Congestion on `(2, 19)`):** Increasing travel time on segment `(2, 19)` (`5 * w + 10`) forces both algorithms to reroute to `39.52 min`. Dijkstra answers in `0.2455 ms`, whereas Floyd requires `0.9841 ms` full recomputation plus `0.0209 ms` lookup (`1.0050 ms`).
- **Update 2 (Road Closure on `(2, 19)`):** Removing edge `(2, 19)` without negative weights yields the identical detour `39.52 min` in `0.1952 ms` (Dijkstra) vs `0.9072 + 0.0093 = 0.9165 ms` (Floyd).
- **Unreachable Scenario (`seed = 99`):** Isolating `Incident 8` produces `feasible = False`, `status = unreachable_incident` cleanly in both approaches.

### 7.2 Scaling of Update-to-Answer Runtime

| `V` | Density | Update Kind | Before (min) | After (min) | Dijkstra Update-to-Answer (ms) | Floyd Recompute + Answer (ms) | Dijkstra Speedup |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 20 | sparse | congestion | 12.52 | 16.08 | 0.1430 | 0.4705 | 3.29x |
| 20 | sparse | closure | 12.52 | 16.08 | 0.1467 | 0.5557 | 3.79x |
| 20 | dense | congestion | 12.52 | 16.08 | 0.1152 | 0.4982 | 4.33x |
| 20 | dense | closure | 12.52 | 16.08 | 0.2725 | 0.7517 | 2.76x |
| 50 | sparse | congestion | 45.14 | 55.01 | 0.2450 | 4.9800 | 20.32x |
| 50 | sparse | closure | 45.14 | 55.01 | 0.2965 | 4.9937 | 16.84x |
| 50 | dense | congestion | 18.25 | 19.42 | 0.8211 | 8.5057 | 10.36x |
| 50 | dense | closure | 18.25 | 19.42 | 0.5957 | 8.2706 | 13.88x |
| 100 | sparse | congestion | 74.09 | 76.07 | 0.5485 | 49.3058 | 89.89x |
| 100 | sparse | closure | 74.09 | 76.07 | 0.7640 | 45.0546 | 58.98x |
| 100 | dense | congestion | 13.27 | 15.84 | 3.7137 | 67.9389 | 18.29x |
| 100 | dense | closure | 13.27 | 15.84 | 2.9222 | 76.2652 | 26.10x |
| 200 | sparse | congestion | 68.04 | 74.85 | 1.6985 | 567.3946 | 334.05x |
| 200 | sparse | closure | 68.04 | 74.85 | 2.5704 | 736.8465 | 286.67x |
| 200 | dense | congestion | 11.89 | 12.42 | 10.0748 | 691.0799 | 68.60x |
| 200 | dense | closure | 11.89 | 12.42 | 12.5515 | 613.1910 | 48.85x |

Source table: [dynamic_updates.csv](file:///home/sanaullah/University-Stuff/DAA-Project/results/dynamic_updates.csv).

![Dynamic update runtime trade-off](../results/plots/dynamic_update_tradeoff.png)

**Trade-Off Analysis:** Because full two-leg dispatch evaluates paths from all stations (`S = 3`) to the incident and from the incident to hospitals, Dijkstra executes `S + 1 = 4` SSSP runs per update (`O((V+E) log V)`), whereas Floyd recomputes all `V^2` pairs (`O(V^3)`). At `V = 200` sparse, Floyd takes `567 - 737 ms` per update vs `1.70 - 2.57 ms` for Dijkstra (a `287x - 334x` penalty). Unless at least several hundred varied-source dispatch calls occur *between* consecutive road updates, Floyd's preprocessing cost cannot be amortized.

---

## 8. Algorithmic Decision, Justification, and Limitations (CLO 1, CLO 2, CLO 3; WP-2, WP-3)

### 8.1 Workload Recommendations

1. **(a) Single Emergency Call (`Q = 1`):** Choose **Heap-Based Dijkstra**. Both asymptotic analysis (`O((V + E) log V)` vs `O(V^3)`) and empirical medians (`0.037 - 11.99 ms` vs `0.45 - 793.32 ms`) confirm Dijkstra is 12x to 723x faster end-to-end.
2. **(b) Many Calls on a Stable Network (`Q >> Q*`):** Choose **Floyd-Warshall** when the network is static (or updated very rarely), memory permits `O(V^2)` storage, and the varied-source query volume `Q` exceeds the empirical crossover (`Q > 100` for `V <= 50`; `Q > 211` for `V = 100` dense; `Q > 413` for `V = 200` dense; `Q > 1666` for `V = 200` sparse in CPython). For very large sparse road networks (`V >= 1000`), even `V` repeated Dijkstras (`O(V^2 log V)`) outperforms `O(V^3)` Floyd in both runtime and `O(V + E)` memory.
3. **(c) Frequent Traffic Changes:** Choose **Heap-Based Dijkstra**. Under rush-hour weight fluctuations or frequent road closures, precomputed all-pairs tables repeatedly expire before `Q*` queries accumulate. On-demand Dijkstra recalculates fresh dispatch routes in `0.1 - 12.6 ms` (up to `334x` faster than Floyd recomputation at `V = 200`).

### 8.2 Limits of Experimental Design

- **Synthetic vs Planar Urban Topology:** Random directed edge sampling does not capture planar street grids, turn restrictions, or bounded intersection degrees (`deg <= 4`). Real road networks are almost always sparse (`E = O(V)`), which further favors Dijkstra over Floyd-Warshall.
- **Scale Ceiling (`V <= 200`):** Real metropolitan road graphs contain `10^4 - 10^6` intersections, where `O(V^2)` space and `O(V^3)` Floyd time become completely infeasible, requiring Dijkstra, bidirectional A*, or contraction hierarchies.
- **Interpreter Constant Factors:** Timing ratios reflect CPython 3.12 (`_heapq` C extension vs pure-Python nested loops); in compiled C++/Rust or vectorized NumPy, Floyd's `c_F` drops substantially, shifting the crossover `Q*` closer to the theoretical proxy ratio.
- **Static vs Incremental Dynamic APSP:** Only full Floyd recomputation was evaluated; specialized incremental dynamic APSP algorithms (e.g., Demetrescu-Italiano) can maintain all-pairs tables under single-edge updates faster than `O(V^3)` in exchange for higher implementation complexity.

---

## 9. References

1. Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2022). *Introduction to Algorithms* (4th ed.). MIT Press. (Chapter 22: Single-Source Shortest Paths; Chapter 23: All-Pairs Shortest Paths).
2. Kleinberg, J., & Tardos, E. (2005). *Algorithm Design*. Pearson. (Greedy Algorithms and Shortest Paths; Dynamic Programming).
3. Python Software Foundation. *heapq - Heap queue algorithm* and *time.perf_counter_ns* (Python 3.12 Standard Library Documentation).
