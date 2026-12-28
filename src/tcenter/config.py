"""The settings of one simulated point."""

from dataclasses import dataclass
from .physics.one_photon import ONE_PHOTON_MODEL


@dataclass(frozen=True)
class SimulationConfig:
    protocol: str = "BK" # "BK", "1P" or "4P"
    distance: int = 5
    rounds: int = None # None: as many rounds as the distance
    loss: float = 0.0 # Photon loss
    phase: float = 0.0 # Distinguishability 
    idle_global: float = 0.0 # Idle error per time step
    a: float = 1.0 # 1P: mean number of photons the two centres emit per attempt
    scheduler: str = "smart" # "smart" or "standard"
    code_task: str = "surface_code:rotated_memory_x"
    max_attempts: int = None # The retry cap; None: unlimited retries
    one_photon_model: str = ONE_PHOTON_MODEL
    # BK and 1P: measure each weight-2 boundary stabiliser with one pair between its data nodes
    direct_boundary: bool = False

    def __post_init__(self):
        if self.distance < 1:
            raise ValueError("distance must be positive")
        if self.rounds is not None and self.rounds < 1:
            raise ValueError("rounds must be positive")
        for name in ("loss", "phase", "idle_global"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        if not 0.0 <= float(self.a) <= 2.0:
            raise ValueError(f"a must lie in [0, 2], got {self.a}")
        if self.direct_boundary and self.protocol == "4P":
            raise ValueError("4P already measures its boundary stabilisers directly")
        if self.protocol == "1P" and self.one_photon_model != ONE_PHOTON_MODEL:
            raise ValueError(f"unsupported one-photon model {self.one_photon_model!r}; "
                             f"the only derived implementation is {ONE_PHOTON_MODEL!r}")

    def number_of_rounds(self):
        if self.rounds is None:
            return self.distance
            
        return int(self.rounds)
