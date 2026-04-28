# GTO Poker Preflop Solver

This project contains several CFR-based poker solvers, including a configurable preflop solver for 6-max NLHE.

Current default runtime mode in `main` is `v4`.

## Build

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

On Windows (PowerShell/CMD), run:

```bash
.\build\gto_m1.exe
```

## Modes

- `v4` (default): current experimental preflop solver with diagnostics and parallel evaluation/training options.
- `v3`: previous baseline solver path kept for comparison.
- `v2`: legacy preflop implementation.
- `kuhn`, `preflop-config`, and Leduc trainer modes are also available from `main`.

## V4 CLI

```bash
gto_m1.exe v4 [hero_position] [html_path] [csv_or_hand] [hand_label] [parallel_threads] [train_sync_batch_loops]
```

Common values:

- `hero_position`: `UTG`, `HJ`, `CO`, `BTN`, `SB`, `BB`
- `parallel_threads`: worker count (default `4`)
- `train_sync_batch_loops`: currently used as combo sync chunk size in training (default `4`)

Examples:

- Default run:
  - `.\build\gto_m1.exe`
- BTN run with custom output:
  - `.\build\gto_m1.exe v4 BTN preflop_chart_v4_btn.html`
- Force single-thread baseline:
  - `.\build\gto_m1.exe v4 BTN preflop_chart_v4_btn_sync1.html "" "" 1 1`

## Output and Diagnostics

V4 prints:

- Startup config (`V4 start`)
- Phase markers (`build_preflop_matrix`, `train_begin`, `eval_begin`)
- Training progress (`train_progress it=...`)
- Timing (`train_ms`, `eval_ms`, `total_ms`)
- Plan/diagnostics (`visited_nodes_*`, topology hits/fallback, cache hits/misses)
- Summary (`overall_rfi`, key hands like `A2s`, `A2o`, `KTs`, etc.)

## Notes on Modeling Trade-offs

- The solver uses bounded tree depth and fallback terminal valuation in many HU paths for performance.
- This can diverge from full commercial GTO outputs, especially in marginal hand ordering.
- Use `v3` and `v4` side-by-side for regression checks.

## Repository Layout

- `src/v3`, `include/gto/v3`: V3 solver and config
- `src/v4`, `include/gto/v4`: V4 solver and config
- `src/preflop_equity.cpp`: preflop matrix and multiway equity cache

