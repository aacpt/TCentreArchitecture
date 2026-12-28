"""
Run or resume the column tasks of a prepared run, and add each finished column to the file of
its surface under --data (plotting/surfaces.py), where it replaces the column at its place.
"""

import argparse
import signal
import sys
from pathlib import Path
from tcenter.run import load_tasks, run_column_task
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
import surfaces  # noqa: E402

stop_requested = False


def handle_signal(signum, frame):
    global stop_requested
    stop_requested = True
    print(f"got signal {signum}; will checkpoint and stop before the next "
          "simulation call", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--task-id", type=int, help="one task only (default is every task in turn)")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="the surface files (default: data)")
    parser.add_argument("--allow-code-drift", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.task_id is not None:
        tasks = [args.task_id]
    else:
        tasks = [task["task_id"] for task in load_tasks(args.run_dir)]
    for task_id in tasks:
        record = run_column_task(args.run_dir, task_id, should_stop=lambda: stop_requested,
                                 allow_code_drift=args.allow_code_drift)
        print(f"task {task_id}: {record['status']}", flush=True)
        if record["status"] == "interrupted":
            raise SystemExit(99)
        print(f"columns of the run written into {surfaces.add_run(args.run_dir, args.data)}",
              flush=True)


if __name__ == "__main__":
    main()
