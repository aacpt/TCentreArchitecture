"""Check the Python and simulation environment, then print a JSON report."""

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path


def get_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def smoke_test():
    # Decode a few shots of a small surface code, just to see that Stim and PyMatching work
    import pymatching
    import stim

    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                     after_clifford_depolarization=1e-3)
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler()
    detectors, observables = sampler.sample(shots=8, separate_observables=True)
    predictions = matching.decode_batch(detectors)
    if predictions.shape != observables.shape:
        raise RuntimeError(f"prediction shape {predictions.shape} != observable shape "
                           f"{observables.shape}")
    return {
        "circuit_qubits": int(circuit.num_qubits),
        "detectors": int(circuit.num_detectors),
        "observables": int(circuit.num_observables),
        "sample_shape": list(detectors.shape),
        "prediction_shape": list(predictions.shape),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-sim", action="store_true", help="Fail unless Stim and PyMatching pass the very helpful smoke test.")
    args = parser.parse_args()

    packages = {}
    for name in ["numpy", "scipy", "matplotlib", "stim", "pymatching"]:
        packages[name] = get_version(name)

    report = {
        "python": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).resolve()),
        "python_supported": sys.version_info >= (3, 11),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "simulation_dependencies_present": bool(packages["stim"] and packages["pymatching"]),
    }

    errors = []
    if not report["python_supported"]:
        errors.append("Python 3.11 or newer is required")
    if report["simulation_dependencies_present"]:
        try:
            report["simulation_api_smoke"] = smoke_test()
        except Exception as exc:
            report["simulation_api_smoke_error"] = f"{type(exc).__name__}: {exc}"
            errors.append("Oh no... Stim/PyMatching imported, but failed the API smoke test")
    elif args.require_sim:
        errors.append("Oh no... Stim and PyMatching are required, but are not both installed")

    report["ok"] = len(errors) == 0
    report["errors"] = errors
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["ok"]:
        sys.exit(0)
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
