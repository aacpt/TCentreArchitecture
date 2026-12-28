"""
The data tables, with one CSV file per threshold surface. We need to interpret the results,
merge into tables, and read + write the CSVs.

A threshold surface belongs to one protocol (1P, BK or 4P), one retry arm (unlimited retries, or
at most a number of attempts), and one memory basis (X or Z). Its table, such as
data/X/BK_unlimited.csv, has four kinds of rows (the "record" field):

    surface -> a surface's settings, its model, notes, etc
    column -> the search for the idle-error threshold at one (loss, distinguishability)
    search -> a search at zero idle error along loss or distinguishability (where the
              surface meets the floor)
    rate -> a logical error rate for a column or a search
"""

import csv
import json
import pickle
from dataclasses import dataclass, field, fields
from pathlib import Path
from tcenter.statistics import merge_estimate_rows
from tcenter.sweep.classification import classify_distance_scaling


LIVE = ("measured", "wide")
WAITING = ("pending", "stopped", "flagged", "at_least") 

INSIDE = ("correctable", "inside_low_error", "inside_negligible_error")
OUTSIDE = ("uncorrectable", "saturated")
NOT_BY_ORDERING = ("inside_negligible_error", "inside_low_error")

FIELDS = ("record", "role", "id", "loss", "phase", "idle", "axis", "kind", "lower", "upper",
          "status", "run", "lower_state", "upper_state", "dropped", "stored_lower",
          "stored_upper", "search", "ordering_seen", "walked_at", "settings", "d", "at", "rate",
          "stderr", "name", "value")
NUMBERS = {"loss", "phase", "idle", "lower", "upper", "dropped", "stored_lower", "stored_upper",
           "walked_at", "d", "at", "rate", "stderr"}
FACTS = ("protocol", "arm", "code_tasks", "models", "schedulers", "tolerances", "settings",
         "rerun_settings", "notes")


@dataclass
class Column:
    """
    Search for the idle-error threshold at one (loss, phase).

    The threshold lies between lower (still correctable) and upper (not correctable any more).
    """
    loss: float
    phase: float
    kind: str
    idle: float 
    lower: float
    upper: float
    status: str
    run: str
    settings: tuple = ()
    lower_state: str = None
    upper_state: str = None
    dropped: float = None 
    stored_lower: float = None 
    stored_upper: float = None
    search: str = "finished"
    ordering_seen: bool = None
    # {(distance, idle): (logical error rate, its standard error)} of every simulated point
    rates: dict = field(default_factory=dict, repr=False)


@dataclass
class Search:
    """
    Search at a fixed idle error (zero, except for some 4P searches) along "phase" or
    "loss": where the surface meets the floor. The field "search" says whether it finished.
    """
    loss: float
    phase: float
    idle: float
    axis: str
    kind: str
    lower: float
    upper: float
    status: str
    run: str
    settings: tuple = ()
    lower_state: str = None
    upper_state: str = None
    stored_lower: float = None
    stored_upper: float = None
    search: str = "finished"
    # {(distance, value along the axis): (logical error rate, its standard error)}
    rates: dict = field(default_factory=dict, repr=False)
    ordering_seen: bool = None
    # 4P never fails at zero idle error, so its floor was searched at a small idle error
    walked_at: float = None


@dataclass
class Surface:
    protocol: str
    arm: str # "unlimited", or the retry cap, such as "2"
    code_tasks: set = field(default_factory=set) # such as {"surface_code:rotated_memory_x"}
    columns: dict = field(default_factory=dict) # {(loss, phase): Column}
    searches: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    settings: dict = field(default_factory=dict) # {settings: [runs]}
    # The settings of the runs that searched columns again, as for settings
    rerun_settings: dict = field(default_factory=dict)
    # A column searched again keeps the column it replaced here: {(loss, phase): Column}
    # If it was searched more than twice, the ones in between go to "earlier", the latest first
    replaced: dict = field(default_factory=dict)
    earlier: dict = field(default_factory=dict) # {(loss, phase): [Column, ...]}
    waiting: list = field(default_factory=list) # Searches again that found nothing yet
    replaced_searches: list = field(default_factory=list)
    tolerances: set = field(default_factory=set) # Relative tolerances of the column runs
    models: set = field(default_factory=set) # Simulated models of the column runs
    schedulers: set = field(default_factory=set)


def rounded(value):
    """A loss, phase, or idle value rounded so that equal values compare equal."""
    return round(float(value), 12)


# Reading the results of a search 

def classify(status, lower, upper, tol, rel):
    """The kind of column (or search) a stored status gives, and its height."""
    if status in ("bracketed", "statistically_limited"):
        if lower is None or upper is None:
            return "flagged", None
        if not float(upper) > float(lower) >= 0.0:
            return "flagged", None
        lower = float(lower)
        upper = float(upper)
        middle = 0.5 * (lower + upper)
        narrow = (upper - lower) <= max(tol, rel*middle)*(1.0 + 1e-9)
        if status == "bracketed" and narrow:
            return "measured", middle
        return "wide", middle
    
    if status == "closed_at_idle_zero":
        return "dead", 0.0
    if status == "unresolved_at_idle_zero":
        return "edge", 0.0
    if status == "clipped_above_idle_max":
        if lower is None:
            return "lower_bound", None
        return "lower_bound", float(lower)
    if status == "nonmonotonic_column":
        return "flagged", None
    
    return "pending", None


def last_verdicts(evaluations):
    verdicts = {}

    if evaluations:
        for evaluation in evaluations:
            verdicts[float(evaluation["coord"])] = evaluation.get("state")
    
    return verdicts


def consistent_bracket(evaluations):
    """
    The bracket that nothing else in the same search contradicts.

    The lower end is the largest value that ended inside with only inside verdicts below it,
    the upper end the smallest value that ended outside with only outside verdicts above it.
    """
    verdicts = last_verdicts(evaluations)
    values = sorted(verdicts)
    lower = None

    for value in values:
        if verdicts[value] not in INSIDE:
            break
        lower = value
    upper = None

    for value in reversed(values):
        if verdicts[value] not in OUTSIDE:
            break
        upper = value

    return lower, upper, verdicts.get(lower), verdicts.get(upper)


def resolve_bracket(status, lower, upper, evaluations, tol, rel):
    """
    What one finished search contributes, i.e. a dictionary with its kind, height, bracket,
    the verdicts at the two ends of the bracket, and the bracket as the search stored it.
    """
    kind, height = classify(status, lower, upper, tol, rel)
    stored_lower = None if lower is None else float(lower)
    stored_upper = None if upper is None else float(upper)
    lower = stored_lower
    upper = stored_upper
    verdicts = last_verdicts(evaluations)
    lower_state = verdicts.get(lower)
    upper_state = verdicts.get(upper)

    if kind in LIVE:
        c_lower, c_upper, c_lower_state, c_upper_state = consistent_bracket(evaluations)
        slack = 1e-12 * max(1.0, abs(upper))

        if (c_lower is not None and c_upper is not None and c_upper > c_lower
                and c_lower <= lower + slack and c_upper >= upper - slack):
            lower, upper = c_lower, c_upper
            lower_state, upper_state = c_lower_state, c_upper_state
            kind, height = classify(status, lower, upper, tol, rel)

    if kind in LIVE and lower_state in NOT_BY_ORDERING:
        height = upper

    return {"kind": kind, "height": height, "lower": lower, "upper": upper,
            "lower_state": lower_state, "upper_state": upper_state,
            "stored_lower": stored_lower, "stored_upper": stored_upper}


def ordering_seen(evaluations, z_score, min_directional_failures):
    """Checks if any stored point shows the larger distance doing significantly better."""
    verdicts = {}

    if evaluations:
        for evaluation in evaluations:
            if evaluation.get("rows"):
                # A record read from a JSON file has the distances as text
                rows = {}
                for distance, row in evaluation["rows"].items():
                    rows[int(distance)] = row
                verdict = classify_distance_scaling(
                    rows, z_score=float(z_score),
                    min_directional_failures=int(min_directional_failures),
                    deep_inside_probability=0.0)
                verdicts[float(evaluation["coord"])] = verdict.state 

    if not verdicts:
        return None

    return "correctable" in verdicts.values()


def dropped_checks(evaluations, protocol):
    """
    With a retry cap: the share of checks the cap dropped, from the last stored row.

    The sim stores fraction_pairs_failed_due_to_cap - one count per dropped check, divided
    by the number of two-qubit gates. For BK and 1P, a distance-d code has 4d/(d+1) gates per
    check on average, so the share of dropped checks is the stored value times that. For 4P the
    retried unit is the check itself, so the stored value is already the share.
    """
    if not evaluations:
        return None

    for evaluation in reversed(list(evaluations)):
        rows = evaluation.get("rows")
        if rows:
            distance = min(rows)
            if protocol == "4P":
                factor = 1.0
            else:
                factor = 4.0 * distance / (distance + 1.0)
            share = float(rows[distance]["fraction_pairs_failed_due_to_cap"])*factor

            return max(0.0, min(1.0, share))

    return None


def point_rates(points, axis="idle"):
    """
    {(distance, value along axis): (logical error rate, its standard error)} of every stored
    point, with its batches merged as the search merged them.
    """
    rates = {}
    if not points:
        return rates

    for point in points.values():
        if point.get("batches"):
            row = merge_estimate_rows(point["batches"])
            key = (int(point["distance"]), rounded(point[axis]))
            rates[key] = (float(row["p_experiment"]), float(row["p_experiment_stderr"]))

    return rates


# Reading run folders 

def read_column_run(run_dir):
    """Read the finished columns of a run."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    plan = manifest["plan"]
    tol = float(plan["idle_tolerance"])
    rel = float(plan["idle_tolerance_relative"] or 0.0)
    settings = (
        ("seed", manifest["base_seed"]),
        ("z", manifest["z_score"]),
        ("distances", tuple(plan["distances"])),
        ("shots", tuple(plan["shot_targets"])),
        ("inner", plan["inner_shots_per_circuit"]),
        ("guard", plan["min_directional_failures"]),
        ("deep", plan["deep_inside_probability"]),
    )

    name = run_dir.name
    capped = plan["max_attempts"] is not None
    notes = []
    columns = []

    for path in sorted((run_dir / "columns").glob("task_*.pkl")):
        with open(path, "rb") as file:
            record = pickle.load(file)
        found = record.get("column")

        if record.get("status") != "complete" or not found:
            continue
        loss = rounded(found["loss"])
        phase = rounded(found["phase"])
        evaluations = found.get("evaluations")
        bracket = resolve_bracket(str(found.get("status")), found.get("lower_idle"),
                                  found.get("upper_idle"), evaluations, tol, rel)
        kind = bracket["kind"]
        height = bracket["height"]

        if kind == "pending":
            kind = "flagged"
            notes.append("column (loss=%g, phase=%g) of %s has the unknown status %r: not "
                         "drawn" % (loss, phase, name, found.get("status")))
        ordering = None

        if kind in LIVE and bracket["lower_state"] in NOT_BY_ORDERING:
            ordering = ordering_seen(evaluations, manifest["z_score"],
                                     plan["min_directional_failures"])
            if ordering is False:
                # Nothing in the column shows error correction at all
                kind = "dead"
                height = 0.0
                
        if kind == "measured" and bracket["lower"] == 0.0:
            # Bracketed between zero and the tolerance - threshold is too small to resolve,
            #   and the surface meets the floor here.
            kind = "edge"
            height = 0.0
        dropped = None
        if capped:
            dropped = dropped_checks(evaluations, plan["protocol"])
        points = None
        if record.get("state"):
            points = record["state"].get("points")
        columns.append(Column(
            loss=loss, phase=phase, kind=kind, idle=height,
            lower=bracket["lower"], upper=bracket["upper"],
            status=str(found.get("status")), run=name, settings=settings,
            lower_state=bracket["lower_state"], upper_state=bracket["upper_state"],
            dropped=dropped, stored_lower=bracket["stored_lower"],
            stored_upper=bracket["stored_upper"], search="finished",
            ordering_seen=ordering, rates=point_rates(points)))
    columns.sort(key=lambda column: (column.loss, column.phase))

    simulation = plan["simulation"] or {}
    code_tasks = set()

    if simulation.get("code_task"):
        code_tasks.add(simulation["code_task"])

    info = {
        "protocols": {plan["protocol"]: name},
        "caps": {plan["max_attempts"]: name},
        "settings": {settings: name},
        "unverified_caps": {},
        "notes": sorted(set(notes)),
        "tolerance": rel,
        "model": json.dumps(simulation, sort_keys=True),
        "schedulers": {simulation.get("scheduler")},
        "code_tasks": code_tasks,
    }

    return info, columns


def retry_cap_of(path):
    state = path.with_name(path.stem + ".state.json")
    if state.exists():
        points = json.loads(state.read_text(encoding="utf-8")).get("points", {})

        for point in points.values():
            for batch in point.get("batches", []):
                if "max_attempts" in batch:
                    if batch["max_attempts"] is None:
                        return None

                    return int(batch["max_attempts"])

    return "unknown"


def read_search_folder(folder):
    """Read the zero-idle search records."""
    folder = Path(folder)
    run = folder.name
    info = {"protocols": {}, "caps": {}, "settings": {}, "unverified_caps": {},
            "code_tasks": {}, "schedulers": set(), "notes": []}
    # The memory basis of the folder, written when it was started (X memory without it)
    folder_task = None
    if (folder / "code_task.txt").is_file():
        folder_task = (folder / "code_task.txt").read_text(encoding="utf-8").strip()
    searches = []

    for path in sorted(folder.glob("*.json"), key=str):
        if path.name.endswith(".state.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        search = record.get("search", {})
        settings = (
            ("seed", search.get("seed")),
            ("z", search.get("z_score")),
            ("distances", tuple(record.get("distances", ()))),
            ("shots", tuple(record.get("shot_targets", ()))),
            ("inner", search.get("inner")),
            ("guard", search.get("min_directional_failures")),
            ("deep", search.get("deep_inside_probability")),
        )

        for task in (record.get("code_task"), folder_task):
            if task and task not in info["code_tasks"]:
                info["code_tasks"][task] = run
        info["schedulers"].add(record.get("scheduler", "smart"))
        if record.get("protocol") not in info["protocols"]:
            info["protocols"][record.get("protocol")] = run
        if settings not in info["settings"]:
            info["settings"][settings] = run
        cap = retry_cap_of(path)
        if cap == "unknown":
            info["unverified_caps"][run] = info["unverified_caps"].get(run, 0) + 1
        elif cap not in info["caps"]:
            info["caps"][cap] = run

        fixed = record.get("fixed", {})
        loss = float(fixed.get("loss", 0.0))
        phase = float(fixed.get("phase", 0.0))
        idle = float(fixed.get("idle", 0.0))
        axis = record.get("axis")
        walked_at = None

        if record.get("protocol") == "4P" and axis == "phase" and idle > 0.0:
            walked_at = idle
            idle = 0.0

        bracket = resolve_bracket(record.get("status"), record.get("lower"),
                                  record.get("upper"), record.get("evaluations"),
                                  float(search.get("tolerance", 0.0)),
                                  float(search.get("tolerance_relative", 0.0)))

        if bracket["kind"] == "pending":
            info["notes"].append("frontier record with the unknown status %r, not used: %s/%s"
                                 % (record.get("status"), run, path.name))
            continue
        where = bracket["height"]
        if where is None:
            where = 0.0
        if axis == "phase":
            loss = rounded(loss)
            phase = where
        elif axis == "loss":
            loss = where
            phase = rounded(phase)
        else:
            raise SystemExit("%s/%s: a frontier record along %r is not read here"
                             % (run, path.name, axis))

        state = path.with_name(path.stem + ".state.json")
        points = {}

        if state.is_file():
            points = json.loads(state.read_text(encoding="utf-8"))["points"]
        ordering = None
        if bracket["kind"] == "lower_bound" and bracket["lower_state"] in NOT_BY_ORDERING:
            ordering = ordering_seen(record.get("evaluations"), float(search["z_score"]),
                                     int(search["min_directional_failures"]))
        searches.append(Search(
            loss=loss, phase=phase, idle=idle, axis=axis, kind=bracket["kind"],
            lower=bracket["lower"], upper=bracket["upper"],
            status=str(record.get("status")), run=run, settings=settings,
            lower_state=bracket["lower_state"], upper_state=bracket["upper_state"],
            stored_lower=bracket["stored_lower"], stored_upper=bracket["stored_upper"],
            search="finished", rates=point_rates(points, axis), ordering_seen=ordering,
            walked_at=walked_at))

    return info, searches


# Adding runs to a surface 

def add_run_info(surface, info):
    """
    Refuse a run of another protocol or retry arm, and keep its settings, model, memory
    basis, and scheduler with the surface.
    """
    if surface.arm == "unlimited":
        expected_cap = None
    else:
        expected_cap = int(surface.arm)
    for protocol, run in info["protocols"].items():
        if protocol is not None and protocol != surface.protocol:
            raise SystemExit("%s: protocol %s is not %s" % (run, protocol, surface.protocol))
    for cap, run in info["caps"].items():
        if cap != expected_cap:
            raise SystemExit("%s: max_attempts=%s does not match arm %r"
                             % (run, cap, surface.arm))

    listed = set()
    for runs in surface.settings.values():
        listed.update(runs)
    for runs in surface.rerun_settings.values():
        listed.update(runs)
    if surface.settings:
        target = surface.rerun_settings
    else:
        target = surface.settings
    for settings, run in info["settings"].items():
        if run not in listed:
            if settings not in target:
                target[settings] = []
            target[settings].append(run)

    notes = list(info["notes"])
    for run, count in info["unverified_caps"].items():
        notes.append("retry cap of %d frontier records in %s could not be verified (no state "
                     "file beside them)" % (count, run))

    for note in notes:
        if note not in surface.notes:
            surface.notes.append(note)
    if info.get("tolerance") is not None:
        surface.tolerances.add(info["tolerance"])
    if info.get("model"):
        surface.models.add(info["model"])
    surface.code_tasks.update(info["code_tasks"])
    surface.schedulers.update(info["schedulers"])


def rerun_names(surface):
    """The names of the runs that searched columns or searches of the surface again."""
    names = set()
    for runs in surface.rerun_settings.values():
        names.update(runs)
    return names


def add_columns(surface, run_dir):
    """Add the finished columns of a run to a surface - returns how many were added."""
    info, columns = read_column_run(run_dir)
    again = rerun_names(surface)
    add_run_info(surface, info)
    name = Path(run_dir).name

    # The places this run has given a column before
    given = set()
    held = list(surface.columns.values()) + list(surface.replaced.values()) + surface.waiting
    for earlier_columns in surface.earlier.values():
        held += earlier_columns
    for column in held:
        if column.run == name:
            given.add((column.loss, column.phase))

    added = 0
    for column in columns:
        place = (column.loss, column.phase)
        if place in given:
            continue

        added += 1
        if column.kind in WAITING:
            surface.waiting.append(column)
            continue

        old = surface.columns.get(place)
        if old is not None and old.run != name:
            if old.run in again:
                if place not in surface.earlier:
                    surface.earlier[place] = []
                surface.earlier[place].insert(0, old)
            elif place not in surface.replaced:
                surface.replaced[place] = old
        surface.columns[place] = column

    return added


def line_of(search):
    """The line a search runs along: its axis, the fixed value of the other one, its idle."""
    if search.axis == "phase":
        fixed = search.loss
    else:
        fixed = search.phase

    return search.axis, rounded(fixed), rounded(search.idle)


def add_search_folder(surface, folder):
    """Add the zero-idle searches of one folder to a surface - returns how many were added."""
    info, searches = read_search_folder(folder)
    add_run_info(surface, info)
    name = Path(folder).name

    given = set()
    for search in surface.searches + surface.replaced_searches:
        if search.run == name:
            given.add(line_of(search))

    added = 0
    for search in searches:
        if line_of(search) in given:
            continue
        added += 1
        place = None
        for index in range(len(surface.searches)):
            if line_of(surface.searches[index]) == line_of(search):
                place = index
                break
        if place is None:
            surface.searches.append(search)
        else:
            surface.replaced_searches.append(surface.searches[place])
            surface.searches[place] = search

    return added


def ladder_continues(shots, campaign):
    for start in range(len(campaign)):
        tail = campaign[start:]
        if shots[:len(tail)] == tail:
            return True

    return False


def same_as_campaign(settings, campaign):
    ours = dict(settings)
    theirs = dict(campaign)

    for key in set(ours) | set(theirs):
        if key == "shots":
            if not ladder_continues(tuple(ours.get(key) or ()), tuple(theirs.get(key) or ())):
                return False
        elif key != "deep" and ours.get(key) != theirs.get(key):
            return False

    return True


def is_mixed(surface):
    """The reasons why the runs of a surface may not be drawn together."""
    reasons = []

    if len(surface.settings) > 1:
        reasons.append("different seeds or statistical settings")

    for settings, runs in surface.rerun_settings.items():
        fits = False
        for campaign in surface.settings:
            if same_as_campaign(settings, campaign):
                fits = True
        if not fits:
            reasons.append("%s searched columns again with settings that differ from the "
                           "campaign in more than the low-error shortcut and the ends of "
                           "the shot ladder" % ", ".join(sorted(set(runs))))

    if len(surface.models) > 1:
        reasons.append("different simulated models (scheduler, noise or code task)")
    if len(surface.schedulers) > 1:
        reasons.append("different schedulers")
    if len(surface.code_tasks) > 1:
        reasons.append("different memory bases")

    return reasons


# The table files 

def table_path(root, basis, protocol, arm, alpha=0.5):
    name = protocol
    if protocol == "1P":
        name = name + "_alpha%g" % alpha
    if arm == "unlimited":
        name = name + "_unlimited"
    else:
        name = name + "_cap" + arm

    return Path(root) / basis.upper() / (name + ".csv")


def arm_of(max_attempts):
    if max_attempts is None:
        return "unlimited"

    return str(max_attempts)


def table_path_of_run(root, protocol, max_attempts, simulation):
    basis = simulation.get("code_task", "surface_code:rotated_memory_x")[-1]
    alpha = float(simulation.get("excitation", 1.0))/2

    return table_path(root, basis, protocol, arm_of(max_attempts), alpha)


def read_or_start(path, protocol, max_attempts):
    """The surface in a table, or a new, empty one if the table doesn't exist yet."""
    if path.exists():
        return read(path)

    return Surface(protocol=protocol, arm=arm_of(max_attempts))


def write_unless_mixed(surface, path):
    reasons = is_mixed(surface)
    if reasons:
        raise SystemExit("%s is left as it was: %s" % (path, "; ".join(reasons)))
    write(surface, path)


def add_run(run_dir, root):
    """Add the finished columns of a run to the table of its surface under root."""
    plan = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))["plan"]
    path = table_path_of_run(root, plan["protocol"], plan["max_attempts"], plan["simulation"])
    surface = read_or_start(path, plan["protocol"], plan["max_attempts"])
    add_columns(surface, run_dir)
    write_unless_mixed(surface, path)

    return path


def add_searches(folder, protocol, max_attempts, simulation, root):
    """Add the zero-idle searches of one folder to the table of their surface under root."""
    path = table_path_of_run(root, protocol, max_attempts, simulation)
    surface = read_or_start(path, protocol, max_attempts)
    add_search_folder(surface, folder)
    write_unless_mixed(surface, path)

    return path


def cell(value):
    """A value as it's written into a table."""
    if value is None:
        return ""

    if isinstance(value, float):
        return repr(float(value))

    return str(value)


def number(text):
    """A number read from a table."""
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return float(text)


def value_of(name, text):
    """The value of one field of a column or search row."""
    if name in NUMBERS:
        return number(text)
    if name == "ordering_seen":
        if text == "True":
            return True
        if text == "False":
            return False
        if text == "":
            return None
        raise KeyError(text)
    if text == "":
        return None

    return text


def settings_tuple(found):
    """Settings read from JSON."""
    pairs = []
    for name, value in found:
        if isinstance(value, list):
            value = tuple(value)
        pairs.append((name, value))

    return tuple(pairs)


def write(surface, path):
    """Write a surface into a table."""
    rows = []
    for name in FACTS:
        value = getattr(surface, name)
        if isinstance(value, set):
            value = sorted(value, key=str)
        elif isinstance(value, dict):
            value = [[list(settings), runs] for settings, runs in value.items()]
        rows.append({"record": "surface", "name": name, "value": json.dumps(value)})

    items = [] 
    for place, column in surface.columns.items():
        assert place == (column.loss, column.phase)
        items.append(("column", "drawn", column))
    for column in surface.replaced.values():
        items.append(("column", "replaced", column))
    for columns in surface.earlier.values():
        for column in columns:
            items.append(("column", "earlier", column))
    for column in surface.waiting:
        items.append(("column", "waiting", column))
    for search in surface.searches:
        items.append(("search", "drawn", search))
    for search in surface.replaced_searches:
        items.append(("search", "replaced", search))

    # Every column and search gets a number ("id"), which the rows of its rates share
    for item_id, (record, role, item) in enumerate(items):
        row = {"record": record, "role": role, "id": item_id,
               "settings": json.dumps([list(pair) for pair in item.settings])}
        for f in fields(item):
            if f.name not in ("settings", "rates"):
                row[f.name] = cell(getattr(item, f.name))
        rows.append(row)
        for (d, at), (rate, stderr) in item.rates.items():
            rows.append({"record": "rate", "id": item_id, "d": d, "at": cell(at),
                         "rate": cell(rate), "stderr": cell(stderr)})

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    """Read a surface from a table."""
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    facts = {}
    for row in rows:
        if row["record"] == "surface":
            facts[row["name"]] = json.loads(row["value"])
    surface = Surface(protocol=facts["protocol"], arm=facts["arm"])
    surface.code_tasks = set(facts["code_tasks"])
    surface.models = set(facts["models"])
    surface.schedulers = set(facts["schedulers"])
    surface.tolerances = set(facts["tolerances"])
    surface.notes = facts["notes"]
    for settings, runs in facts["settings"]:
        surface.settings[settings_tuple(settings)] = runs
    for settings, runs in facts["rerun_settings"]:
        surface.rerun_settings[settings_tuple(settings)] = runs

    rates = {} 
    for row in rows:
        if row["record"] == "rate":
            if row["id"] not in rates:
                rates[row["id"]] = {}
            key = (int(row["d"]), number(row["at"]))
            rates[row["id"]][key] = (number(row["rate"]), number(row["stderr"]))

    for row in rows:
        if row["record"] == "column":
            kind = Column
        elif row["record"] == "search":
            kind = Search
        else:
            continue
        values = {}
        for f in fields(kind):
            if f.name not in ("settings", "rates"):
                values[f.name] = value_of(f.name, row[f.name])
        values["settings"] = settings_tuple(json.loads(row["settings"]))
        values["rates"] = rates.get(row["id"], {})
        item = kind(**values)

        place = (item.loss, item.phase)
        if row["record"] == "search":
            if row["role"] == "drawn":
                surface.searches.append(item)
            else:
                surface.replaced_searches.append(item)
        elif row["role"] == "drawn":
            surface.columns[place] = item
        elif row["role"] == "replaced":
            surface.replaced[place] = item
        elif row["role"] == "earlier":
            if place not in surface.earlier:
                surface.earlier[place] = []
            surface.earlier[place].append(item)
        else:
            surface.waiting.append(item)

    return surface
