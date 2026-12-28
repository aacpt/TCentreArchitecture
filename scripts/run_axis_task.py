#!/usr/bin/env python3
"""
Locate one boundary point along a chosen axis, keeping the other coordinates fixed.

The record is written to --out, and every record of its folder is added to the file 
of its surface under --data (plotting/surfaces.py), where each replaces the search on its line.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from tcenter.run import write_atomic
from tcenter.sweep.boundary import locate_boundary
from tcenter.sweep.domains import SimulationTemplate, scan_plan
from tcenter.sweep.point_cache import PointEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
import surfaces  # noqa: E402

X_MEMORY = "surface_code:rotated_memory_x"
Z_MEMORY = "surface_code:rotated_memory_z"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("BK", "1P", "4P"))
    parser.add_argument("--code-task", default=X_MEMORY, choices=(X_MEMORY, Z_MEMORY))
    parser.add_argument("--scheduler", choices=("smart", "standard"), default="smart")
    parser.add_argument("--excitation", type=float, default=1.0,
                        help="Excitation a of 1P: each centre emits with probability a/2; in (0, 2) "
                             "(default 1). Only 1P depends on it.")
    parser.add_argument("--direct-boundary", action="store_true",
                        help="BK and 1P: measure each weight-2 boundary stabiliser with one "
                             "heralded pair between its two data nodes, without an ancilla.")
    parser.add_argument("--axis", default="phase", choices=("idle", "phase", "loss"))
    parser.add_argument("--loss", type=float, default=0.0)
    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--idle", type=float, default=0.0)
    parser.add_argument("--start", type=float, default=5e-4)
    parser.add_argument("--growth", type=float, default=1.6)
    parser.add_argument("--max", dest="maximum", type=float, default=0.012)
    parser.add_argument("--tolerance", type=float, default=5e-5,
                        help="Absolute bracket-width floor at which bisection stops.")
    parser.add_argument("--tolerance-relative", type=float, default=0.10,
                        help="Relative bracket width (fraction of the midpoint) at "
                             "which bisection stops; --tolerance is the floor.")
    parser.add_argument("--min-directional-failures", type=int, default=10,
                        help="Evidence guard: failures required on the worse "
                             "distance before a directional verdict is accepted.")
    parser.add_argument("--deep-inside-probability", type=float, default=0.002,
                        help="p_L upper bound below which a point is inside without "
                             "escalating the shot ladder (0 disables).")
    parser.add_argument("--shots", default="50000,200000,1000000")
    parser.add_argument("--distances", default="7,9")
    parser.add_argument("--inner", type=int, default=200)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--z-score", type=float, default=2.0)
    parser.add_argument("--out", type=Path, required=True,
                        help="the record, <folder>/<name>.json: one folder per run of searches")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="the surface files (default: data)")
    return parser.parse_args()


def check_folder(folder, code_task, excitation, direct_boundary):
    """
    One folder holds one memory basis, one 1P excitation, and searches either with or without
    direct_boundary, so that records and resume states never get mixed. 
    """
    started = any(folder.glob("*.json"))

    basis_file = folder / "code_task.txt"
    if code_task != X_MEMORY and not basis_file.exists() and not started:
        write_atomic(basis_file, (code_task + "\n").encode("utf-8"))
    if basis_file.exists():
        folder_basis = basis_file.read_text().strip()
    else:
        folder_basis = X_MEMORY
    if folder_basis != code_task:
        raise SystemExit("%s holds %s memory, not %s" % (folder, folder_basis, code_task))

    excitation_file = folder / "excitation.txt"
    if excitation != 1.0 and not excitation_file.exists() and not started:
        write_atomic(excitation_file, ("%r\n" % excitation).encode("utf-8"))
    if excitation_file.exists():
        folder_excitation = float(excitation_file.read_text().strip())
    else:
        folder_excitation = 1.0
    if folder_excitation != excitation:
        raise SystemExit("%s holds excitation %g, not %g"
                         % (folder, folder_excitation, excitation))

    direct_file = folder / "direct_boundary.txt"
    if direct_boundary and not direct_file.exists() and not started:
        write_atomic(direct_file, b"True\n")
    if direct_file.exists() != direct_boundary:
        if direct_file.exists():
            raise SystemExit("%s holds searches with direct_boundary" % folder)
        raise SystemExit("%s holds searches without direct_boundary" % folder)


def main():
    args = parse_args()
    if not 0.0 < args.excitation < 2.0:
        raise SystemExit("--excitation must lie in (0, 2): at a = 0 1P never heralds, and at "
                         "a = 2 never correctly")
    if args.protocol != "1P" and args.excitation != 1.0:
        raise SystemExit("--excitation applies to 1P only")
    shot_targets = tuple(int(value) for value in args.shots.split(","))
    distances = tuple(int(value) for value in args.distances.split(","))

    simulation = SimulationTemplate(code_task=args.code_task, scheduler=args.scheduler,
                                    excitation=args.excitation,
                                    direct_boundary=args.direct_boundary)
    plan = scan_plan(args.protocol, max_attempts=args.max_attempts, simulation=simulation)
    plan = replace(plan,
                   distances=distances,
                   shot_targets=shot_targets,
                   inner_shots_per_circuit=args.inner,
                   idle_tolerance_relative=args.tolerance_relative,
                   min_directional_failures=args.min_directional_failures,
                   deep_inside_probability=args.deep_inside_probability)

    folder = args.out.parent
    folder.mkdir(parents=True, exist_ok=True)
    check_folder(folder, args.code_task, args.excitation, args.direct_boundary)
    if args.out.exists():
        print("%s exists - skipping (need to actually delete it to redo this point)" % args.out)
        return

    # Resume: reuse every finished batch of an interrupted run
    state_path = args.out.with_suffix(".state.json")
    state = {}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        done = 0
        for point in state.get("points", {}).values():
            done += len(point.get("batches", []))
        print("resuming from %s (%d completed batches)" % (state_path, done))

    def save_state():
        state_path.write_text(json.dumps(state))

    evaluator = PointEvaluator(plan, loss=args.loss, phase=args.phase, idle=args.idle,
                               axis=args.axis, base_seed=args.seed, z_score=args.z_score,
                               state=state, checkpoint=save_state)
    result = locate_boundary(evaluator.evaluate, axis=args.axis, start=args.start, growth=args.growth,
                             maximum=args.maximum, tolerance=args.tolerance,
                             shot_targets=shot_targets,
                             tolerance_relative=args.tolerance_relative)
    result["resolution"] = "bisected"

    record = {
        "protocol": args.protocol,
        "axis": args.axis,
        "fixed": {"loss": args.loss, "phase": args.phase, "idle": args.idle},
        "distances": distances,
        "shot_targets": shot_targets,
        "search": {"start": args.start, "growth": args.growth,
                   "maximum": args.maximum, "tolerance": args.tolerance,
                   "tolerance_relative": args.tolerance_relative,
                   "min_directional_failures": args.min_directional_failures,
                   "deep_inside_probability": args.deep_inside_probability,
                   "z_score": args.z_score, "inner": args.inner, "seed": args.seed},
    }
    for key, value in result.items():
        if key != "evaluations":
            record[key] = value
    record["evaluations"] = [dict(evaluation) for evaluation in result["evaluations"]]
    record["code_task"] = args.code_task
    record["scheduler"] = args.scheduler
    record["excitation"] = args.excitation
    if args.direct_boundary:
        record["direct_boundary"] = True

    args.out.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print("%s  status=%s  threshold=%s  bracket=[%s, %s]"
          % (args.out, record["status"], record["threshold"], record["lower"], record["upper"]))
    path = surfaces.add_searches(folder, args.protocol, args.max_attempts,
                                 {"code_task": args.code_task, "excitation": args.excitation},
                                 args.data)
    print("searches of %s written into %s" % (folder, path))


if __name__ == "__main__":
    main()
