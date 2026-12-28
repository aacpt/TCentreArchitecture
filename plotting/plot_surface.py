"""
Plot one threshold surface from its data table.

A surface table has one "column" row for every (photon loss, distinguishability) pair that was
simulated. The search of a column ends with a bracket: the code is correctable at the idle
error `lower` and not correctable at `upper`. The threshold lies between the two.
"""

import argparse
import csv
import json
import matplotlib.pyplot as plt

COLOURS = {"1P": "#2a78d6", "BK": "#eb6834", "4P": "#1baf7a"}
GREY = "#8a8985"


def read_surface(path):
    """Read a surface table. Returns its facts (a dictionary) and its columns (a list)."""
    facts = {}
    columns = []

    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["record"] == "surface":
                facts[row["name"]] = json.loads(row["value"])
            if row["record"] == "column" and row["role"] == "drawn":
                column = {"loss": float(row["loss"]), "phase": float(row["phase"])}
                if row["kind"] in ("measured", "wide"):
                    # A bracket on both sides (threshold is drawn at its middle)
                    column["lower"] = float(row["lower"])
                    column["upper"] = float(row["upper"])
                    column["threshold"] = (column["lower"] + column["upper"]) / 2
                    column["alive"] = True
                elif row["kind"] in ("dead", "edge"):
                    # Not correctable (or not resolved) at zero idle error, so no threshold
                    column["threshold"] = 0.0
                    column["alive"] = False
                else:
                    continue
                columns.append(column)

    return facts, columns


def lines_along(columns, fixed, moving):
    """Join neighbouring columns that share the same value of `fixed`."""
    lines = []

    for value in sorted({column[fixed] for column in columns}):
        on_line = [column for column in columns if column[fixed] == value]
        on_line.sort(key=lambda column: column[moving])
        line = []

        for column in on_line:
            if column["alive"]:
                line.append(column)
            else:
                if len(line) > 1:
                    lines.append(line)
                line = []
        if len(line) > 1:
            lines.append(line)

    return lines


def title_of(facts):
    if facts["arm"] == "unlimited":
        attempts = "unlimited attempts"
    else:
        attempts = "at most " + facts["arm"] + " attempts"
    basis = facts["code_tasks"][0][-1].upper()

    return facts["protocol"] + ", " + attempts + ", " + basis + " memory"


def main():
    parser = argparse.ArgumentParser(description="Plot one threshold surface from its table.")
    parser.add_argument("table", help="a surface table, such as data/X/BK_unlimited.csv")
    parser.add_argument("--max-loss", type=float, help="leave out columns above this loss (%%)")
    parser.add_argument("--max-phase", type=float, help="leave out columns above this distinguishability (%%)")
    parser.add_argument("--out", help="save the plot to this file instead of showing it")
    args = parser.parse_args()

    facts, columns = read_surface(args.table)
    if args.max_loss is not None:
        columns = [c for c in columns if 100 * c["loss"] <= args.max_loss]
    if args.max_phase is not None:
        columns = [c for c in columns if 100 * c["phase"] <= args.max_phase]
    alive = [c for c in columns if c["alive"]]
    dead = [c for c in columns if not c["alive"]]
    colour = COLOURS[facts["protocol"]]

    figure = plt.figure(figsize=(8, 6.5))
    axes = figure.add_subplot(projection="3d")
    axes.view_init(elev=24, azim=38)
    axes.set_box_aspect((4, 4, 3), zoom=0.85)

    # Everything is in percentages
    for line in lines_along(columns, "loss", "phase") + lines_along(columns, "phase", "loss"):
        axes.plot([100 * c["loss"] for c in line], [100 * c["phase"] for c in line],
                  [100 * c["threshold"] for c in line], color=colour, linewidth=0.8, alpha=0.6)
    for c in alive:
        axes.plot([100 * c["loss"]] * 2, [100 * c["phase"]] * 2, [100 * c["lower"], 100 * c["upper"]], color="black", linewidth=1.0)
    axes.scatter([100 * c["loss"] for c in alive], [100 * c["phase"] for c in alive], [100 * c["threshold"] for c in alive], color=colour, s=14, depthshade=False,
                 label="threshold (middle of its bracket, bar: the bracket)")
    if dead:
        axes.scatter([100 * c["loss"] for c in dead], [100 * c["phase"] for c in dead], [0.0] * len(dead), color=GREY, marker="x", s=14, depthshade=False,
                     label="no threshold: not correctable without idle error")

    axes.set_xlabel("photon loss (%)")
    axes.set_ylabel("distinguishability (%)")
    axes.set_zlabel("idle error per time step (%)", labelpad=10)
    axes.set_zlim(bottom=0)
    axes.set_title(title_of(facts))
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False)

    if args.out:
        figure.savefig(args.out, dpi=200, bbox_inches="tight")
        print("saved", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
