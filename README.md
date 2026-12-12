# Emergency Ambulance Route Optimization (DAA Complex Computing Problem)

Time-complexity analysis and empirical evaluation of **heap-based Dijkstra** (greedy single-source shortest paths) versus **Floyd-Warshall** (dynamic-programming all-pairs shortest paths) for emergency ambulance dispatch across changing road networks.

## Project Structure

- `src/ambulance_routing/graph.py`: Directed weighted road network model, adjacency-list/matrix conversions, reproducible generator, and JSON serialization.
- `src/ambulance_routing/algorithms.py`: Heap-based Dijkstra (`O((V+E) log V)`) and Floyd-Warshall (`O(V^3)`) with path reconstruction and verification.
- `src/ambulance_routing/dispatch.py`: Two-leg (`station -> incident -> hospital`) dispatch simulator, unreachable destination handling, and dynamic traffic updates.
- `src/ambulance_routing/complexity.py`: Numerical asymptotic growth proxy calculator for `V in {20, 50, 100, 200}` and `Q in {1, 10, 100}`.
- `src/ambulance_routing/benchmark.py`: Controlled median timing harness for single queries, varied-source `Q` workloads, and dynamic updates.
- `src/ambulance_routing/plots.py`: Matplotlib chart generation for scaling, `Q` crossover, proxy vs empirical ratios, and dynamic update trade-offs.
- `src/ambulance_routing/cli.py`: CLI entrypoint (`demo` and `benchmark` subcommands).
- `scripts/generate_report_assets.py`: Reproducible runner generating `data/sample_city_network.json`, CSV/JSON results, and PNG plots.
- `tests/`: Unit test suite (`test_graph.py`, `test_algorithms.py`, `test_dispatch.py`, `test_complexity.py`).
- `docs/PSEUDOCODE.md`: Formal pseudocode for Dijkstra, Floyd-Warshall, and dispatch routing.
- `docs/REPORT.md`: Complete CCP report covering CLOs 1-3, mathematical derivations, completed tables, empirical interpretation, and workload recommendations.

## Quick Start

Run the unit test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Run the interactive ambulance dispatch and dynamic-update demonstration:

```bash
PYTHONPATH=src python3 -m ambulance_routing.cli demo
```

Reproduce all benchmark CSVs, raw JSON timings, and matplotlib plots:

```bash
python3 scripts/generate_report_assets.py
```

Or install in editable mode and invoke `ambulance-sim`:

```bash
pip install -e .
ambulance-sim demo
ambulance-sim benchmark --results-dir results --seed 42
```
