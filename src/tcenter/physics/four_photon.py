"""Repeat-until-success model of the 4P protocol."""

import itertools
import math
from fractions import Fraction
import numpy as np

ERROR_LABELS = ("Z_1", "X_2X_4", "Z_1X_2X_4", "X_2X_3", "Z_1X_2X_3", "X_3X_4", "Z_1X_3X_4")

# q_k for k = 0, 1, 2, 3, 4 distinguishable photons
SUCCESS = (Fraction(9, 32), Fraction(15, 16), Fraction(21, 16), Fraction(27, 32), Fraction(27, 128))
Z1 = (Fraction(0, 1), Fraction(9, 32), Fraction(9, 32), Fraction(9, 64), Fraction(9, 256))
XX = (Fraction(0, 1), Fraction(1, 16), Fraction(1, 8), Fraction(3, 32), Fraction(3, 128))
COEFFICIENTS = {"Success": SUCCESS, "Z_1": Z1}

for _label in ERROR_LABELS[1:]:
    COEFFICIENTS[_label] = XX


def check_distinguishability(D):
    D = float(D)
    if not 0.0 <= D <= 1.0:
        raise ValueError(f"distinguishability must lie in [0, 1], got {D}")

    return D


def quartic(q, D):
    return sum(float(c) * D**k * (1.0 - D) ** (4 - k) for k, c in enumerate(q))


def accept_probability(D):
    """P(accepted) per attempt, without loss."""
    return quartic(SUCCESS, check_distinguishability(D))


def errors_per_attempt(D):
    """{label: P(accepted and this error)} per attempt."""
    D = check_distinguishability(D)
    errors = {}

    for label in ERROR_LABELS:
        errors[label] = quartic(COEFFICIENTS[label], D)

    return errors


def errors_per_measurement(D):
    """[(label, P(this error | accepted))]: the errors to apply after an accepted measurement."""
    D = check_distinguishability(D)
    if D == 0.0:
        return []

    success = accept_probability(D)
    errors = []

    for label, p in errors_per_attempt(D).items():
        if p > 0.0:
            errors.append((label, p / success))

    return errors


# The derivation from scratch 

H4 = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)
SPINS = list(itertools.product((0, 1), repeat=4)) # Spin i = the rail of photon i


def heralded_states(distinguishable):
    """
    {accepted click pattern: unnormalised 16x16 density matrix of the four electrons}, when
    the photons in `distinguishable` each have a mode of their own and the others share one.
    """
    modes = []
    for i in range(4):
        if i in distinguishable:
            modes.append(("own", i))
        else:
            modes.append(("common",))

    vectors = {}
    for index, spins in enumerate(SPINS):
        for ports in itertools.product(range(4), repeat=4):
            amplitude = math.prod(H4[i, j] for i, j in enumerate(ports))
            occupation = {} 
            for i, j in enumerate(ports):
                key = (j, spins[i], modes[i])
                occupation[key] = occupation.get(key, 0) + 1
            norm = math.sqrt(math.prod(math.factorial(n) for n in occupation.values()))
            fock = tuple(sorted(occupation.items()))
            if fock not in vectors:
                vectors[fock] = np.zeros(16)
            vectors[fock][index] += 0.25*amplitude*norm # 0.25: the electrons start in |+>^4

    # The detectors do not see the internal modes - add up the states of each click pattern
    states = {}
    for fock, vector in vectors.items():
        clicks = {}
        for (port, rail, mode), n in fock:
            clicks[(port, rail)] = clicks.get((port, rail), 0) + n
        counts = [[clicks.get((port, rail), 0) for port in range(4)] for rail in (0, 1)]
        two_each = sum(counts[0]) == 2 and sum(counts[1]) == 2
        if two_each and min(max(c) for c in counts) == 1: # At least one pair anti-bunched
            pattern = tuple(sorted(clicks.items()))
            if pattern not in states:
                states[pattern] = np.zeros((16, 16))
            states[pattern] += np.outer(vector, vector)

    return states


def pauli_matrix(label):
    """The 16x16 matrix of a label such as "Z_1X_2X_4"."""
    identity = np.eye(2)
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    ops = [identity, identity, identity, identity]

    for t in range(0, len(label), 3): # Pieces like "Z_1"
        qubit = int(label[t + 2]) - 1
        if label[t] == "X":
            ops[qubit] = ops[qubit]@x
        else:
            ops[qubit] = ops[qubit]@z

    return np.kron(np.kron(ops[0], ops[1]), np.kron(ops[2], ops[3]))


def derive_coefficients():
    ideal = {}
    for pattern, m in heralded_states(set()).items():
        if np.trace(m) > 1e-12: # A pattern identical photons give
            ideal[pattern] = np.linalg.eigh(m)[1][:, -1] # Its (pure) heralded state
    q = {"Success": [0.0]*5}
    for label in ERROR_LABELS:
        q[label] = [0.0]*5

    for k in range(5):
        for group in itertools.combinations(range(4), k):
            for pattern, m in heralded_states(set(group)).items():
                if pattern not in ideal: # Impossible with identical photons
                    continue
                g = ideal[pattern]
                q["Success"][k] += float(np.trace(m))
                for label in ERROR_LABELS:
                    e = pauli_matrix(label)@g
                    q[label][k] += float(e@m@e)

    return q
