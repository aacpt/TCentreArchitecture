"""Does the logical error rate fall as the code distance grows? The verdict at one point."""

import math
from dataclasses import dataclass

# At or above this logical error rate, at every distance, the output is random - this keeps
#   fluctuations around p_L = 1/2 from looking like crossings
SATURATION_PROBABILITY = 0.45
# Below this many failures in total the order of the distances is no evidence
LOW_ERROR_FAILURES = 5


@dataclass(frozen=True)
class ScalingAssessment:
    """The verdict at one point, with the numbers it was made from."""
    state: str
    probabilities: tuple
    standard_errors: tuple
    failures: tuple
    adjacent_deltas: tuple
    adjacent_z_scores: tuple
    guard: str = None # Why a correctable/uncorrectable verdict became "unresolved", if it did

    @property
    def is_inside(self):
        return self.state in ("correctable", "inside_low_error", "inside_negligible_error")

    @property
    def is_outside(self):
        return self.state in ("uncorrectable", "saturated")


def classify_distance_scaling(rows_by_distance, z_score=1.0, min_directional_failures=0,
                              deep_inside_probability=0.0):
    """Classify one point from its result rows at two or more distances."""
    distances = sorted(int(distance) for distance in rows_by_distance)
    if len(distances) < 2:
        raise ValueError("at least two code distances are required")
    if z_score < 0.0:
        raise ValueError("z_score must be non-negative")
    if min_directional_failures < 0:
        raise ValueError("min_directional_failures must be non-negative")
    if not 0.0 <= deep_inside_probability < 1.0:
        raise ValueError("deep_inside_probability must lie in [0, 1)")

    probabilities = []
    standard_errors = []
    failures = []
    upper_bounds = []
    for distance in distances:
        row = rows_by_distance[distance]
        p = float(row["p_experiment"])
        se = float(row["p_experiment_stderr"])
        probabilities.append(p)
        standard_errors.append(se)
        failures.append(int(round(float(row["logical_failures"]))))
        upper_bounds.append(max(p + 2.0*se, 3.0 / int(round(float(row["shots"])))))

    # How much each larger distance differs from the one below it, in standard errors
    deltas = []
    z_values = []
    for i in range(len(distances) - 1):
        delta = probabilities[i + 1] - probabilities[i]
        combined = math.hypot(standard_errors[i], standard_errors[i + 1])
        deltas.append(delta)
        if combined == 0.0:
            if delta:
                z_values.append(math.copysign(math.inf, delta))
            else:
                z_values.append(0.0)
        else:
            z_values.append(delta/combined)

    guard = None
    if min(probabilities) >= SATURATION_PROBABILITY:
        state = "saturated"
    elif deep_inside_probability > 0.0 and all(b < deep_inside_probability for b in upper_bounds):
        state = "inside_negligible_error"
    elif sum(failures) < LOW_ERROR_FAILURES:
        state = "inside_low_error"
    elif all(z < -z_score for z in z_values):
        state = "correctable"
        weakest = min(failures[:-1])
        if weakest < min_directional_failures:
            state = "unresolved"
            guard = (f"correctable demoted: only {weakest} failures on the worse "
                     f"(smaller-distance) side, need {min_directional_failures}")
    elif all(z > z_score for z in z_values):
        state = "uncorrectable"
        weakest = min(failures[1:])
        if weakest < min_directional_failures:
            state = "unresolved"
            guard = (f"uncorrectable demoted: only {weakest} failures on the worse "
                     f"(larger-distance) side, need {min_directional_failures}")
    else:
        state = "unresolved"

    return ScalingAssessment(state=state, probabilities=tuple(probabilities), standard_errors=tuple(standard_errors), failures=tuple(failures),
                             adjacent_deltas=tuple(deltas), adjacent_z_scores=tuple(z_values), guard=guard)
