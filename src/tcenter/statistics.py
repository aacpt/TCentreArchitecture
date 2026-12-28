"""Merging Monte Carlo batches of one point, and the error bars of a failure rate."""

import math
import sys
from collections import Counter
from statistics import NormalDist

Z68 = NormalDist().inv_cdf(0.5 + 0.6827 / 2.0) # One standard deviation (68.27%)
Z95 = NormalDist().inv_cdf(0.975) # 95%
EPSILON = sys.float_info.epsilon

# Fields that must agree between batches that are merged
MUST_AGREE = ("distance", "rounds", "inner_shots_per_circuit", "protocol", "loss", "phase", "idle", "max_attempts", "one_photon_model", "simulator_model_version", "direct_boundary")
# Timing totals of a row, added up over the batches
TIMING_TOTALS = ("total_ticks_weighted", "total_pairs_weighted", "total_fusion_ticks_weighted", "total_attempts_weighted", "total_cap_failed_pairs_weighted", "total_rounds_weighted")


def as_int(row, key):
    if key not in row:
        raise ValueError(f"estimate row has no {key!r} field")

    return int(round(float(row[key])))


def ratio(numerator, denominator):
    if denominator > 0:
        return float(numerator/denominator)

    return 0.0


def wilson_interval(failures, shots, z=Z95):
    """The Wilson score interval of a failure rate."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    if not 0 <= failures <= shots:
        raise ValueError("failures must lie between zero and shots")
    p = failures / shots
    denominator = 1.0 + z*z / shots
    centre = (p + z*z / (2.0*shots)) / denominator
    half_width = z*math.sqrt(p*(1.0 - p) / shots + z*z / (4.0*shots*shots)) / denominator

    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def full_experiment_to_per_round(probability, rounds):
    """The failure rate of a whole memory experiment as an equivalent rate per round."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    probability = min(max(float(probability), 0.0), 1.0 - EPSILON)

    return -math.expm1(math.log1p(-probability) / float(rounds))


def binomial_standard_error(probability, shots):
    adjusted = min(max(probability, 0.5 / shots), 1.0 - 0.5 / shots)

    return math.sqrt(adjusted * (1.0 - adjusted) / shots)


def cluster_standard_error(histogram, probability, shots):
    """The standard error when the shots come in clusters (the shots of one circuit share its schedule)."""
    clusters = sum(histogram.values())
    if clusters <= 1:
        return binomial_standard_error(probability, shots)

    residual_square_sum = sum(count*(fails - size*probability)**2 for (size, fails), count in histogram.items())
    variance = (clusters / (clusters - 1.0))*residual_square_sum / (shots*shots)

    return math.sqrt(max(variance, 0.0))


def interval(probability, standard_error, z):
    return (max(0.0, probability - z*standard_error), min(1.0, probability + z*standard_error))


def merge_estimate_rows(rows):
    """Combine the result rows of independent Monte Carlo batches of one point."""
    if not rows:
        raise ValueError("at least one estimate row is required")
    first = rows[0]
    for index in range(1, len(rows)):
        for key in MUST_AGREE:
            if key in first or key in rows[index]:
                if first.get(key) != rows[index].get(key):
                    raise ValueError(f"cannot merge batch {index}: field {key!r} differs "
                                     f"({first.get(key)!r} != {rows[index].get(key)!r})")

    total_shots = sum(as_int(row, "shots") for row in rows)
    total_failures = sum(as_int(row, "logical_failures") for row in rows)
    total_circuits = sum(as_int(row, "circuits_built") for row in rows)
    if total_shots <= 0:
        raise ValueError("combined shot count must be positive")

    histogram = Counter()
    for row in rows:
        entries = row.get("cluster_failure_histogram")
        if entries is None:
            raise ValueError("estimate row has no cluster_failure_histogram")
        for entry in entries:
            if len(entry) != 3:
                raise ValueError(f"invalid cluster histogram entry {entry!r}")
            size, fails, count = int(entry[0]), int(entry[1]), int(entry[2])
            if size < 1 or fails < 0 or fails > size or count < 1:
                raise ValueError(f"invalid cluster histogram entry {entry!r}")
            histogram[(size, fails)] += count

    if sum(size*count for (size, fails), count in histogram.items()) != total_shots:
        raise ValueError("cluster histogram shot total does not match row shot total")
    if sum(fails*count for (size, fails), count in histogram.items()) != total_failures:
        raise ValueError("cluster histogram failure total does not match row failure total")

    p = total_failures / total_shots
    stderr_binomial = binomial_standard_error(p, total_shots)
    stderr_cluster = cluster_standard_error(histogram, p, total_shots)
    if total_circuits > 1:
        stderr = stderr_cluster
        method = "cluster_robust_se_with_normal_ci_after_independent_batch_merge"
    else:
        stderr = stderr_binomial
        method = "binomial_se_with_wilson_ci_after_independent_batch_merge"
    ci68_low, ci68_high = interval(p, stderr, Z68)
    ci95_low, ci95_high = interval(p, stderr, Z95)
    bin68_low, bin68_high = wilson_interval(total_failures, total_shots, Z68)
    bin95_low, bin95_high = wilson_interval(total_failures, total_shots, Z95)

    rounds = as_int(first, "rounds")
    derivative = (1.0 / rounds)*(1.0 - min(p, 1.0 - EPSILON))**(1.0 / rounds - 1.0)
    round68_low = full_experiment_to_per_round(ci68_low, rounds)
    round68_high = full_experiment_to_per_round(ci68_high, rounds)

    totals = {}
    for name in TIMING_TOTALS:
        totals[name] = 0.0
    for row in rows:
        for name in TIMING_TOTALS:
            totals[name] += float(row[name])
    total_rounds = totals["total_rounds_weighted"]
    total_pairs = totals["total_pairs_weighted"]

    merged = dict(rows[-1])
    merged.update({
        "shots": float(total_shots),
        "circuits_built": float(total_circuits),
        "logical_failures": float(total_failures),
        "p_experiment": float(p),
        "p_experiment_stderr": float(stderr),
        "p_experiment_ci68_low": float(ci68_low),
        "p_experiment_ci68_high": float(ci68_high),
        "p_experiment_ci95_low": float(ci95_low),
        "p_experiment_ci95_high": float(ci95_high),
        "p_cycle": float(p),
        "p_cycle_stderr": float(stderr),
        "p_cycle_lower": float(ci68_low),
        "p_cycle_upper": float(ci68_high),
        "p_cycle_ci68_low": float(ci68_low),
        "p_cycle_ci68_high": float(ci68_high),
        "p_cycle_ci95_low": float(ci95_low),
        "p_cycle_ci95_high": float(ci95_high),
        "p_cycle_stderr_binomial": float(stderr_binomial),
        "p_cycle_ci68_low_binomial": float(bin68_low),
        "p_cycle_ci68_high_binomial": float(bin68_high),
        "p_cycle_ci95_low_binomial": float(bin95_low),
        "p_cycle_ci95_high_binomial": float(bin95_high),
        "p_cycle_stderr_cluster": float(stderr_cluster),
        "p_round": float(full_experiment_to_per_round(p, rounds)),
        "p_round_stderr": float(abs(derivative) * stderr),
        "p_round_lower": float(round68_low),
        "p_round_upper": float(round68_high),
        "p_round_ci68_low": float(round68_low),
        "p_round_ci68_high": float(round68_high),
        "p_round_ci95_low": float(full_experiment_to_per_round(ci95_low, rounds)),
        "p_round_ci95_high": float(full_experiment_to_per_round(ci95_high, rounds)),
        "uncertainty_method": method,
        "cluster_failure_histogram": [[int(size), int(fails), int(count)] for (size, fails), count in sorted(histogram.items())],
        "batch_count": len(rows),
        "batch_shots": [as_int(row, "shots") for row in rows],
        "batch_seeds": [row.get("seed") for row in rows],
    })

    merged.update(totals)
    merged.update({
        "avg_ticks_per_round": ratio(totals["total_ticks_weighted"], total_rounds),
        "avg_pairs_per_round": ratio(totals["total_pairs_weighted"], total_rounds),
        "avg_attempts_spent_per_round": ratio(totals["total_attempts_weighted"], total_rounds),
        "avg_attempts_spent_per_cnot": ratio(totals["total_attempts_weighted"], total_pairs),
        "avg_wall_time_per_cnot_pair_in_layers_ticks":
            ratio(totals["total_fusion_ticks_weighted"], total_pairs),
        "avg_wall_time_per_cnot_pair_whole_round_ticks":
            ratio(totals["total_ticks_weighted"], total_pairs),
        "fraction_pairs_failed_due_to_cap":
            ratio(totals["total_cap_failed_pairs_weighted"], total_pairs),
    })
    
    return merged
