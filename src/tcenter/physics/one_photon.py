"""
Repeat-until-success model of the 1P protocol.

The excitation a is the mean number of photons the two centres emit in one attempt: each emits
with probability a/2, so a lies in [0, 2].
"""

import math

ONE_PHOTON_MODEL = "single_click_rus_v1"

STIM_PAULI_CHANNEL_2_ORDER = ("IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ")


def check_distribution(probabilities):
    """Every probability must lie in [0, 1], and together they have to sum to 1."""
    total = 0.0
    for name, value in probabilities.items():
        value = float(value)
        if value < -1e-12 or value > 1.0 + 1e-12:
            raise ValueError(f"invalid probability {name}={value}")
        total += value
    if not math.isclose(total, 1.0, abs_tol=1e-12):
        raise ValueError(f"probabilities sum to {total}, not 1")


class OnePhotonModel:
    def __init__(self, excitation=1.0, loss=0.0, phase_flip=0.0):
        if not 0.0 <= float(excitation) <= 2.0:
            raise ValueError(f"excitation must lie in [0, 2], got {excitation!r}")
        if not 0.0 <= float(loss) <= 1.0:
            raise ValueError(f"loss must lie in [0, 1], got {loss!r}")
        if not 0.0 <= float(phase_flip) <= 1.0:
            raise ValueError(f"phase_flip must lie in [0, 1], got {phase_flip!r}")
        self.excitation = excitation
        self.loss = loss
        self.phase_flip = phase_flip

    def six_outcomes(self):
        """The emission and detection probabilities of one attempt."""
        a = float(self.excitation)
        loss = float(self.loss)
        outcomes = {
            "one_emit_one_click": a*(1.0 - a / 2.0)*(1.0 - loss),
            "one_emit_zero_click": a*(1.0 - a / 2.0)*loss,
            "two_emit_two_click": (a**2 / 4.0)*(1.0 - loss)**2,
            "two_emit_one_click": (a**2 / 2.0)*loss*(1.0 - loss),
            "two_emit_zero_click": (a**2 / 4.0)*loss**2,
            "zero_emit_zero_click": (1.0 - a / 2.0)**2,
        }
        check_distribution(outcomes)

        return outcomes

    def attempt_buckets(self):
        """The probabilities that one attempt is a true herald, a false herald, or rejected."""
        outcomes = self.six_outcomes()
        true_accepted = outcomes["one_emit_one_click"]
        false_accepted = outcomes["two_emit_one_click"]
        buckets = {
            "true_accepted": true_accepted,
            "false_accepted": false_accepted,
            "rejected": 1.0 - true_accepted - false_accepted,
        }
        check_distribution(buckets)

        return buckets

    def accept_probability(self):
        buckets = self.attempt_buckets()

        return buckets["true_accepted"] + buckets["false_accepted"]

    def accepted_pauli_distribution(self):
        """
        The two-qubit Pauli error after an accepted attempt.

        A true herald gives no error, or with probability phase_flip a phase error, ZI or IZ
        with equal probability. A false herald flips the ZZ parity with certainty and leaves XX
        random: XI or IX with probability 1/4 each, YI, IY, XZ or ZX with 1/8 each.
        """
        buckets = self.attempt_buckets()
        accepted = buckets["true_accepted"] + buckets["false_accepted"]

        if accepted == 0.0:
            raise ValueError("the one-click acceptance probability is zero")
            
        w_true = buckets["true_accepted"] / accepted
        w_false = buckets["false_accepted"] / accepted
        phase = float(self.phase_flip)
        distribution = {
            "II": w_true * (1.0 - phase),
            "ZI": w_true * phase / 2.0,
            "IZ": w_true * phase / 2.0,
            "XI": w_false * 0.25,
            "IX": w_false * 0.25,
            "YI": w_false * 0.125,
            "IY": w_false * 0.125,
            "XZ": w_false * 0.125,
            "ZX": w_false * 0.125,
        }
        check_distribution(distribution)

        return distribution

    def stim_pauli_channel_2(self):
        """The 15 non-identity error probabilities, in Stim's PAULI_CHANNEL_2 order."""
        distribution = self.accepted_pauli_distribution()
        channel = []

        for label in STIM_PAULI_CHANNEL_2_ORDER:
            channel.append(float(distribution.get(label, 0.0)))

        return channel
