"""Scan plans! The (loss, phase) columns of a scan and the settings of its searches."""

from dataclasses import dataclass
from math import sqrt
from tcenter.physics.one_photon import ONE_PHOTON_MODEL


@dataclass(frozen=True)
class SimulationTemplate:
    """The physics and circuit settings held fixed throughout one scan."""
    scheduler: str = "smart"
    code_task: str = "surface_code:rotated_memory_x"
    excitation: float = 1.0
    one_photon_model: str = ONE_PHOTON_MODEL
    # BK and 1P: measure each weight-2 boundary stabiliser with one pair between its data nodes
    direct_boundary: bool = False

    def __post_init__(self):
        if not 0.0 <= float(self.excitation) <= 2.0:
            raise ValueError(f"excitation must lie in [0, 2], got {self.excitation}")


def increasing_and_unique(values):
    return tuple(sorted(set(values))) == values


@dataclass(frozen=True)
class AdaptiveScanPlan:
    """The columns of one scan and the settings of the search along idle error in each."""
    protocol: str
    stage: str          # always "survey"
    distances: tuple
    losses: tuple
    phases: tuple
    shot_targets: tuple
    inner_shots_per_circuit: int
    idle_initial: float
    idle_growth: float
    idle_max: float
    idle_tolerance: float
    max_attempts: int = None
    simulation: SimulationTemplate = SimulationTemplate()
    # The search stops once its bracket is narrower than max(idle_tolerance, idle_tolerance_relative * the middle of the bracket)
    idle_tolerance_relative: float = 0.0
    # The failures the worse distance must show before a verdict is accepted (0: no guard)
    min_directional_failures: int = 0
    # A point whose p_L upper bound is below this at every distance is inside without more shots (0: never)
    deep_inside_probability: float = 0.0

    def __post_init__(self):
        if len(self.distances) < 2:
            raise ValueError("at least two code distances are required")
        if not increasing_and_unique(self.distances):
            raise ValueError("distances must be strictly increasing and unique")
        if min(self.distances) < 1:
            raise ValueError("distances must be positive")
        if not self.losses or not increasing_and_unique(self.losses):
            raise ValueError("losses must be non-empty, increasing and unique")
        if not self.phases or not increasing_and_unique(self.phases):
            raise ValueError("phases must be non-empty, increasing and unique")
        for value in self.losses:
            if not 0.0 <= value < 1.0:
                raise ValueError("loss values must lie in [0, 1)")
        for value in self.phases:
            if not 0.0 <= value <= 1.0:
                raise ValueError("phase values must lie in [0, 1]")
        if not self.shot_targets or not increasing_and_unique(self.shot_targets):
            raise ValueError("shot_targets must be positive, increasing and unique")
        if min(self.shot_targets) < 1:
            raise ValueError("shot targets must be positive")
        if self.inner_shots_per_circuit < 1:
            raise ValueError("inner_shots_per_circuit must be positive")
        if self.idle_initial <= 0.0:
            raise ValueError("idle_initial must be positive")
        if self.idle_growth <= 1.0:
            raise ValueError("idle_growth must exceed one")
        if self.idle_max < self.idle_initial:
            raise ValueError("idle_max must not be smaller than idle_initial")
        if self.idle_tolerance <= 0.0:
            raise ValueError("idle_tolerance must be positive")
        if not 0.0 <= self.idle_tolerance_relative < 1.0:
            raise ValueError("idle_tolerance_relative must lie in [0, 1)")
        if int(self.min_directional_failures) < 0:
            raise ValueError("min_directional_failures must be non-negative")
        if not 0.0 <= self.deep_inside_probability < 1.0:
            raise ValueError("deep_inside_probability must lie in [0, 1)")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts must be positive or None")
        if self.simulation.direct_boundary and self.protocol == "4P":
            raise ValueError("4P already measures its boundary stabilisers directly")
        if self.protocol == "1P" and self.simulation.one_photon_model != ONE_PHOTON_MODEL:
            raise ValueError(f"the implemented 1P circuit model is {ONE_PHOTON_MODEL!r}, "
                             f"not {self.simulation.one_photon_model!r}")


def has_open_loss_tail(plan):
    """
    With unlimited retries, loss only costs BK and 4P time - at zero idle error and zero
    distinguishability they stay correctable at every loss below 1.
    """
    return plan.max_attempts is None and plan.protocol in ("BK", "4P")


# The default (loss, phase) values of a scan
# The BK losses are spread evenly in the log of the expected number of attempts, 2/(1 - loss)^2
BK_ATTEMPTS = (2, 2.5, 3, 4, 5, 7, 10, 15, 25, 40, 70, 120, 200, 350, 600, 1000)
DEFAULT_LOSSES = {
    "1P": (0.0, 0.0025, 0.005, 0.0075, 0.010, 0.0125, 0.015, 0.0175, 0.020, 0.0225, 0.025, 0.030, 0.040, 0.050, 0.060),
    "BK": tuple(1.0 - sqrt(2.0/attempts) for attempts in BK_ATTEMPTS),
    "4P": (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95),
}
DEFAULT_PHASES = {
    "1P": (0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.012, 0.015, 0.020, 0.025),
    "BK": (0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.016, 0.020, 0.025),
    # 4P's phase is the distinguishability D itself
    # It takes BK's values, so that the two compare directly (BK's dephasing is D - D^2/2)
    "4P": (0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.016, 0.020, 0.025),
}


def scan_plan(protocol, max_attempts=None, simulation=None):
    """The default plan of a protocol. The scripts replace what is given on the command line."""
    if protocol not in DEFAULT_LOSSES:
        raise ValueError(f"unknown protocol {protocol!r}")
    if simulation is None:
        simulation = SimulationTemplate()
    if protocol == "1P":
        idle_max = 0.012
    else:
        idle_max = 0.020
    return AdaptiveScanPlan(
        protocol=protocol,
        stage="survey",
        distances=(7, 9, 11),
        losses=DEFAULT_LOSSES[protocol],
        phases=DEFAULT_PHASES[protocol],
        shot_targets=(50_000, 200_000, 1_000_000),
        inner_shots_per_circuit=200,
        idle_initial=1.0e-5,
        idle_growth=1.8,
        idle_max=idle_max,
        idle_tolerance=1.0e-6,
        max_attempts=max_attempts,
        simulation=simulation,
        idle_tolerance_relative=0.10,
        min_directional_failures=10,
        deep_inside_probability=0.002, # 10x below the lowest crossing level seen (p_L ~ 0.02)
    )
