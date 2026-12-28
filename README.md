# TCentreArchitecture

Monte Carlo simulations of a rotated surface-code memory built from T-centres, with three
entanglement protocols (1P, BK, 4P), unlimited retries or a retry cap, and X or Z memory. Circuits
are built and sampled with Stim and decoded with PyMatching.

From the paper *Scalable fault-tolerance in a distributed surface code*.

## Interactive figure

[interactive/XZ_half_pages.html](interactive/XZ_half_pages.html) is the paper's X and Z threshold
figure as 3D plots you can turn and zoom in on. GitHub shows the file as source, so download it
and open it in your browser.

[interactive/XZ_half_pages_cap.html](interactive/XZ_half_pages_cap.html) is the same for the
capped figure (at most 2 attempts).

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python scripts/check_environment.py --require-sim
```

## Run a scan

A scan searches the idle-error threshold at every (loss, distinguishability) column of a plan,
one task per column:

```bash
uv run python scripts/prepare_scan.py BK --run-dir runs/g30_BK --losses 0,0.1 --phases 0,0.004
uv run python scripts/run_scan_task.py runs/g30_BK
```
