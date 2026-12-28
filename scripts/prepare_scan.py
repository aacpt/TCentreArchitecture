"""Prepare a run directory for a loss/phase column scan."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from tcenter.run import prepare_run
from tcenter.sweep.domains import SimulationTemplate, scan_plan


def split_list(text, kind):
    try:
        return tuple(kind(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"could not parse {text!r}: {exc}") from exc


def unique_and_increasing(values):
    return tuple(sorted(set(values))) == values


def fraction_list(text):
    # For --losses and --phases
    values = split_list(text, float)
    if (len(values) == 0 or not unique_and_increasing(values)
            or not all(0.0 <= value < 1.0 for value in values)):
        raise argparse.ArgumentTypeError(f"{text!r}: unique increasing values in [0, 1)")

    return values


def distance_list(text):
    values = split_list(text, int)
    if (len(values) < 2 or not unique_and_increasing(values)
            or not all(value >= 3 and value % 2 == 1 for value in values)):
        raise argparse.ArgumentTypeError(
            f"{text!r}: at least two unique increasing odd values >= 3")

    return values


def shot_list(text):
    values = split_list(text, int)
    if (len(values) == 0 or not unique_and_increasing(values)
            or not all(value >= 1 for value in values)):
        raise argparse.ArgumentTypeError(f"{text!r}: unique increasing positive values")

    return values


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("BK", "1P", "4P"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--z-score", type=float, default=2.0)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--scheduler", choices=("standard", "smart"), default="smart")
    parser.add_argument("--code-task", default="surface_code:rotated_memory_x")
    parser.add_argument("--excitation", type=float, default=1.0,
                        help="Excitation a of 1P: each centre emits with probability a / 2; in (0, 2) "
                             "(default 1). Only 1P depends on it.")
    parser.add_argument("--direct-boundary", action="store_true",
                        help="BK and 1P: measure each weight-2 boundary stabiliser with one "
                             "heralded pair between its two data nodes, without an ancilla.")
    parser.add_argument("--losses", type=fraction_list)
    parser.add_argument("--phases", type=fraction_list)
    parser.add_argument("--distances", type=distance_list)
    parser.add_argument("--shot-targets", type=shot_list,
                        help="Cumulative shot ladder, e.g. 50000,200000,1000000.")
    parser.add_argument("--inner", type=int,
                        help="Noise samples per RUS circuit instance; the cluster-robust "
                             "error bars account for the reuse.")
    parser.add_argument("--idle-initial", type=float,
                        help="First non-zero idle value of the geometric search.")
    parser.add_argument("--idle-max", type=float)
    parser.add_argument("--idle-tolerance", type=float,
                        help="Absolute bracket width at which bisection stops.")
    parser.add_argument("--idle-tolerance-relative", type=float,
                        help="Bracket width as a fraction of its midpoint at which "
                             "bisection stops; --idle-tolerance is the floor.")
    parser.add_argument("--min-directional-failures", type=int,
                        help="Failures the worse distance of every pair must show before "
                             "a correctable/uncorrectable verdict is accepted.")
    parser.add_argument("--deep-inside-probability", type=float,
                        help="p_L upper bound below which a point is inside without "
                             "more shots (0 disables).")

    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 < args.excitation < 2.0:
        raise SystemExit("--excitation must lie in (0, 2): at a = 0, 1P never heralds, and at "
                         "a = 2 never correctly")
    if args.protocol != "1P" and args.excitation != 1.0:
        raise SystemExit("--excitation applies to 1P only")

    simulation = SimulationTemplate(scheduler=args.scheduler, code_task=args.code_task,
                                    excitation=args.excitation,
                                    direct_boundary=args.direct_boundary)
    plan = scan_plan(args.protocol, max_attempts=args.max_attempts, simulation=simulation)

    options = {
        "distances": args.distances,
        "losses": args.losses,
        "phases": args.phases,
        "shot_targets": args.shot_targets,
        "inner_shots_per_circuit": args.inner,
        "idle_initial": args.idle_initial,
        "idle_max": args.idle_max,
        "idle_tolerance": args.idle_tolerance,
        "idle_tolerance_relative": args.idle_tolerance_relative,
        "min_directional_failures": args.min_directional_failures,
        "deep_inside_probability": args.deep_inside_probability,
    }
    changes = {}
    for key, value in options.items():
        if value is not None:
            changes[key] = value
    plan = replace(plan, **changes)

    if plan.idle_initial <= plan.idle_tolerance:
        print("Uh oh: idle_initial (%g) <= idle_tolerance (%g). Columns whose "
              "boundary falls below idle_initial will be pinned at %g with an "
              "unrefined [0, %g] bracket. Pass --idle-initial / --idle-tolerance "
              "to resolve them."
              % (plan.idle_initial, plan.idle_tolerance, plan.idle_initial / 2.0,
                 plan.idle_initial),
              file=sys.stderr)

    manifest = prepare_run(plan, args.run_dir, base_seed=args.seed, z_score=args.z_score)
    print(Path(args.run_dir).resolve())
    print(f"columns: {manifest['task_count']}")
    print(f"plan digest: {manifest['plan_digest']}")
    print("search: distances=%s shots=%s inner=%d z=%g guard=%d failures "
          "deep_inside<%g idle_initial=%g idle_tolerance=%g (abs floor) relative=%g%%"
          % (plan.distances, plan.shot_targets, plan.inner_shots_per_circuit, args.z_score,
             plan.min_directional_failures, plan.deep_inside_probability, plan.idle_initial,
             plan.idle_tolerance, 100.0 * plan.idle_tolerance_relative))
    print("Next: python scripts/run_scan_task.py %s" % args.run_dir)


if __name__ == "__main__":
    main()
