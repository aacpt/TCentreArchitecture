"""Simulating the points of one search, with every batch kept so that a search can resume."""

import hashlib
import json
from tcenter.config import SimulationConfig
from tcenter.circuit_backend import estimate
from tcenter.statistics import merge_estimate_rows
from .classification import classify_distance_scaling

ADAPTIVE_SCAN_SCHEMA = "tcenter-adaptive-boundary-v2" 


def stable_batch_seed(base_seed, protocol, distance, loss, phase, idle, cumulative_start, batch_shots):
    text = json.dumps([int(base_seed), str(protocol), int(distance), float(loss).hex(),
                       float(phase).hex(), float(idle).hex(), int(cumulative_start),
                       int(batch_shots)], separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).digest()

    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def point_key(distance, loss, phase, idle):
    """The exact name of one simulated point (all its coordinates, so axes can't clash)."""
    return (f"d={int(distance)}|loss={float(loss).hex()}|phase={float(phase).hex()}"
            f"|idle={float(idle).hex()}")


class PointEvaluator:
    """Simulates the points along one search line, at every distance of the plan."""

    def __init__(self, plan, loss, phase, base_seed, z_score, state, checkpoint, idle=0.0,
                 axis="idle"):
        if axis not in ("idle", "phase", "loss"):
            raise ValueError(f"unknown scan axis {axis!r}")
            
        self.plan = plan
        self.axis = axis
        self.loss = float(loss)
        self.phase = float(phase)
        self.idle = float(idle)
        self.base_seed = int(base_seed)
        self.z_score = float(z_score)
        self.checkpoint = checkpoint # Called after every new batch, to save the state
        if "points" not in state:
            state["points"] = {}
        self.points = state["points"]

    def evaluate(self, value, target_shots):
        """Simulate the point at `value` along the axis up to target_shots shots at every distance."""
        loss, phase, idle = self.loss, self.phase, self.idle
        if self.axis == "idle":
            idle = float(value)
        elif self.axis == "phase":
            phase = float(value)
        else:
            loss = float(value)
        target_shots = int(target_shots)
        plan = self.plan

        rows_by_distance = {}
        for distance in plan.distances:
            distance = int(distance)
            point = self.point_record(distance, loss, phase, idle)
            batches = point["batches"]
            current_shots = sum(int(round(float(row["shots"]))) for row in batches)
            # A resumed point may already have more shots than asked for - they're all used
            if current_shots < target_shots:
                batch_shots = target_shots - current_shots
                seed = stable_batch_seed(self.base_seed, plan.protocol, distance, loss, phase, idle, current_shots, batch_shots)
                config = SimulationConfig(
                    protocol=plan.protocol,
                    distance=distance,
                    loss=loss,
                    phase=phase,
                    idle_global=idle,
                    a=plan.simulation.excitation,
                    scheduler=plan.simulation.scheduler,
                    code_task=plan.simulation.code_task,
                    max_attempts=plan.max_attempts,
                    one_photon_model=plan.simulation.one_photon_model,
                    direct_boundary=plan.simulation.direct_boundary,
                )
                row = estimate(config, shots=batch_shots, inner=plan.inner_shots_per_circuit, seed=seed)
                row["distance"] = distance
                row["loss"] = loss
                row["phase"] = phase
                row["idle"] = idle
                row["protocol"] = plan.protocol
                row["max_attempts"] = plan.max_attempts
                row["one_photon_model"] = plan.simulation.one_photon_model
                if plan.simulation.direct_boundary:
                    row["direct_boundary"] = True
                row["scan_schema"] = ADAPTIVE_SCAN_SCHEMA
                row["batch_start_shot"] = current_shots
                row["batch_target_shots"] = target_shots
                row["requested_batch_shots"] = batch_shots
                batches.append(row)
                point["completed_shots"] = current_shots + batch_shots
                self.checkpoint()
            rows_by_distance[distance] = merge_estimate_rows(batches)

        assessment = classify_distance_scaling(
            rows_by_distance,
            z_score=self.z_score,
            min_directional_failures=int(plan.min_directional_failures),
            deep_inside_probability=float(plan.deep_inside_probability),
        )

        return assessment, rows_by_distance

    def point_record(self, distance, loss, phase, idle):
        """The stored record of one point (a new one if there is none yet)."""
        key = point_key(distance, loss, phase, idle)
        expected = {"distance": distance, "idle": float(idle), "loss": float(loss),
                    "phase": float(phase)}
        if key not in self.points:
            self.points[key] = {"distance": distance, "idle": float(idle), "loss": float(loss),
                                "phase": float(phase), "completed_shots": 0, "batches": []}
        point = self.points[key]
        for name, value in expected.items():
            if point.get(name) != value:
                raise ValueError(f"cached point {key!r} has incompatible {name}: "
                                 f"{point.get(name)!r} != {value!r}")
                                 
        return point
