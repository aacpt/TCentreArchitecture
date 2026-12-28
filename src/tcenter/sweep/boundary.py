"""The search for a threshold along one axis."""

# The fields of a result row kept with every look at a point
ROW_FIELDS = (
    "shots",
    "circuits_built",
    "logical_failures",
    "p_experiment",
    "p_experiment_stderr",
    "p_experiment_ci95_low",
    "p_experiment_ci95_high",
    "p_round",
    "p_round_stderr",
    "avg_ticks_per_round",
    "avg_pairs_per_round",
    "avg_attempts_spent_per_round",
    "avg_attempts_spent_per_cnot",
    "avg_wall_time_per_cnot_pair_in_layers_ticks",
    "avg_wall_time_per_cnot_pair_whole_round_ticks",
    "fraction_pairs_failed_due_to_cap",
    "uncertainty_method",
    "batch_count",
    "batch_shots",
    "batch_seeds",
)


class ScanInterrupted(RuntimeError):
    """Raised between two simulations when a stop was asked for."""

def bracket_converged(lower, upper, tolerance, tolerance_relative=0.0):
    """True when [lower, upper] isn't wider than max(tolerance, relative * its middle)."""
    middle = 0.5 * (float(lower) + float(upper))
    limit = max(float(tolerance), float(tolerance_relative) * middle)
    return float(upper) - float(lower) <= limit * (1.0 + 1e-9)


def look_at(evaluate, coord, axis, shot_targets, evaluations, should_stop):
    """Simulate one point, with more shots while it is unresolved, and keep every look in evaluations."""
    for target_shots in shot_targets:
        if should_stop is not None and should_stop():
            raise ScanInterrupted("scheduler stop requested between simulation calls")
        assessment, rows = evaluate(float(coord), int(target_shots))
        kept_rows = {}

        for distance, row in rows.items():
            kept = {}
            for key in ROW_FIELDS:
                if key in row:
                    kept[key] = row[key]
            kept_rows[int(distance)] = kept

        evaluations.append({
            "coord": float(coord),
            axis: float(coord),
            "target_shots": int(target_shots),
            "state": assessment.state,
            "probabilities": assessment.probabilities,
            "standard_errors": assessment.standard_errors,
            "failures": assessment.failures,
            "adjacent_deltas": assessment.adjacent_deltas,
            "adjacent_z_scores": assessment.adjacent_z_scores,
            "guard": assessment.guard,
            "rows": kept_rows,
        })

        if assessment.state not in ("unresolved", "inside_low_error"):
            break

    return assessment


def search_result(status, evaluations, lower=None, upper=None, threshold=None):
    return {"threshold": threshold, "lower": lower, "upper": upper, "status": status, "evaluations": tuple(evaluations)}


def locate_boundary(evaluate, axis, start, growth, maximum, tolerance, shot_targets,
                    should_stop=None, tolerance_relative=0.0):
    """Bracket the threshold along one axis, using nothing but direct simulations."""
    evaluations = []

    floor = look_at(evaluate, 0.0, axis, shot_targets, evaluations, should_stop)
    if floor.is_outside:
        return search_result("closed_at_idle_zero", evaluations, 0.0, 0.0, 0.0)
    if not floor.is_inside:
        return search_result("unresolved_at_idle_zero", evaluations)

    # Grow until a point is outside
    # An unresolved point (expected near the threshold) is given to neither side
    lower = 0.0
    upper = None
    candidate = float(start)
    while candidate <= maximum * (1.0 + 1e-12):
        assessment = look_at(evaluate, candidate, axis, shot_targets, evaluations, should_stop)
        if assessment.is_outside:
            upper = candidate
            break
        if assessment.is_inside:
            lower = candidate
        candidate = candidate*growth

    if upper is None:
        return search_result("clipped_above_idle_max", evaluations, lower)

    # Bisect
    while not bracket_converged(lower, upper, tolerance, tolerance_relative):
        middle = (lower + upper) / 2.0
        assessment = look_at(evaluate, middle, axis, shot_targets, evaluations, should_stop)
        if assessment.is_inside:
            lower = middle
        elif assessment.is_outside:
            upper = middle
        else:
            # An unresolved middle may be the threshold itself
            left = (lower + middle) / 2.0
            right = (middle + upper) / 2.0
            left_verdict = look_at(evaluate, left, axis, shot_targets, evaluations, should_stop)
            right_verdict = look_at(evaluate, right, axis, shot_targets, evaluations,
                                    should_stop)
            if left_verdict.is_outside and right_verdict.is_inside:
                return search_result("nonmonotonic_column", evaluations, lower, upper)
            progressed = False
            if left_verdict.is_inside:
                lower = left
                progressed = True
            elif left_verdict.is_outside:
                upper = left
                progressed = True
            if right_verdict.is_outside:
                upper = min(upper, right)
                progressed = True
            elif right_verdict.is_inside:
                lower = max(lower, right)
                progressed = True
            if not progressed or lower >= upper:
                return search_result("statistically_limited", evaluations, lower, upper)

    return search_result("bracketed", evaluations, lower, upper, (lower + upper) / 2.0)


def locate_idle_boundary(evaluate, plan, loss, phase, should_stop=None):
    """Bracket the idle-error threshold of one (loss, phase) column of a plan."""
    found = locate_boundary(
        evaluate,
        axis="idle",
        start=float(plan.idle_initial),
        growth=float(plan.idle_growth),
        maximum=float(plan.idle_max),
        tolerance=float(plan.idle_tolerance),
        shot_targets=tuple(plan.shot_targets),
        should_stop=should_stop,
        tolerance_relative=float(plan.idle_tolerance_relative),
    )
    
    return {
        "loss": float(loss),
        "phase": float(phase),
        "threshold_idle": found["threshold"],
        "lower_idle": found["lower"],
        "upper_idle": found["upper"],
        "status": found["status"],
        "evaluations": found["evaluations"],
    }
