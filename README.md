# Emergency Ambulance Route Optimization (DAA Complex Computing Problem)

Time-complexity analysis and empirical evaluation of **heap-based Dijkstra** (greedy single-source shortest paths) versus **Floyd-Warshall** (dynamic-programming all-pairs shortest paths) for emergency ambulance dispatch across changing road networks.

**Submitted By:** Sanaullah Turab (`01-136242-026`) and Uzair Attiq (`01-136242-029`)
**Course:** Design and Analysis of Algorithms (BS-AI 5A), Bahria University, Islamabad Campus

## Project Structure

- `src/ambulance_routing/graph.py`: Directed weighted road network model, adjacency-list/matrix conversions, optional schematic coordinates, reproducible generator, and JSON serialization.
- `src/ambulance_routing/algorithms.py`: Heap-based Dijkstra (`O((V+E) log V)`) and Floyd-Warshall (`O(V^3)`) with path reconstruction and verification.
- `src/ambulance_routing/dispatch.py`: Two-leg (`station -> incident -> hospital`) dispatch simulator, unreachable destination handling, and dynamic traffic updates.
- `src/ambulance_routing/city_demo.py`: Original 12-landmark Lahore Metro demonstration network and static route/heatmap diagram renderer.
- `src/ambulance_routing/complexity.py`: Numerical asymptotic growth proxy calculator for `V in {20, 50, 100, 200}` and `Q in {1, 10, 100}`.
- `src/ambulance_routing/benchmark.py`: Controlled median timing harness for single queries, varied-source `Q` workloads, and dynamic updates.
- `src/ambulance_routing/plots.py`: Matplotlib chart generation against `V`, `E`, and `Q`, proxy vs empirical ratios, and dynamic update trade-offs.
- `src/ambulance_routing/ui.py`: Minimal modern local web UI (`http.server`) for interactive dispatch demos, live Floyd matrix inspection, and benchmark tables/plots.
- `src/ambulance_routing/cli.py`: CLI entrypoint (`demo`, `benchmark`, and `ui` subcommands).
- `scripts/generate_report_assets.py`: Reproducible runner generating `data/` JSON networks, CSV/JSON results, and PNG plots.
- `tests/`: Unit and integration test suite (`test_graph.py`, `test_algorithms.py`, `test_dispatch.py`, `test_complexity.py`, `test_city_demo.py`, `test_ui.py`).
- `docs/PSEUDOCODE.md`: Formal pseudocode for Dijkstra, Floyd-Warshall, and dispatch routing.
- `docs/VIVA_NOTES.md`: Concise viva Q and A reference grounded in the codebase and benchmark data.
- `docs/REPORT.md` & `docs/DAA_CCP_Report.pdf`: Complete CCP report covering CLOs 1-3, mathematical derivations, completed tables, Lahore demo figures, and workload recommendations.

## Quick Start

Run the full test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Launch the interactive instructor demonstration Web UI:

```bash
PYTHONPATH=src python3 -m ambulance_routing.cli ui --open
```

Run the CLI dispatch and dynamic-update demonstration:

```bash
PYTHONPATH=src python3 -m ambulance_routing.cli demo
```

Reproduce all datasets, benchmark CSVs, raw JSON timings, and plots:

```bash
python3 scripts/generate_report_assets.py
```

Or install in editable mode and invoke `ambulance-sim`:

```bash
pip install -e .
ambulance-sim ui --open
ambulance-sim demo
ambulance-sim benchmark --results-dir results --seed 42
```
