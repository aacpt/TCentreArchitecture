"""
Stim circuits of the T-centre surface-code memory with repeat-until-success entanglement.

One shot is a rotated surface-code memory experiment (X or Z basis) written out as one Stim
circuit. The repeat-until-success (RUS) schedule of the entangling attempts is sampled in Python,
one attempt per tick; Stim then samples the Pauli noise of that circuit and PyMatching decodes it.

BK and 1P make each CNOT of a stabiliser measurement with a heralded entangling attempt. An
accepted attempt leaves the pair's Pauli error, mapped through the teleported CNOT, after its
CNOT. With unlimited retries, each CNOT is applied in the tick its pair arrives. With a retry cap,
a stabiliser keeps its pairs until it has all of them and then spends them together - their stored
halves idle in the meantime.

4P measures a whole stabiliser in one attempt, in the tick it succeeds (its value is copied onto
a bookkeeping qubit): a weight-4 stabiliser with a four-photon GHZ measurement, which leaves
distinguishability errors, and a weight-2 boundary stabiliser with one BK fusion, whose 
distinguishability error can only flip its value.

In every tick, the qubits that do not take part in a successful operation get idle depolarizing
noise, except a BK/1P measurement qubit whose pairs have all succeeded (it is read out immediately).

With direct_boundary a weight-2 boundary stabiliser is measured like 4P's, with one heralded pair 
between its two data nodes and no ancilla - one attempt, one success, in the tick of which its two 
CNOTs and the pair's errors are applied. Its measurement qubit is then only for bookkeeping and gets
no idle noise.

Measurements and resets are noiseless. A stabiliser whose attempts run out (max_attempts) is
dropped for the round. It has no detector in that round, and its next measurement is compared with
its last kept one.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
import pymatching
import stim
from scipy import stats
from .physics import four_photon
from .physics.one_photon import STIM_PAULI_CHANNEL_2_ORDER as PAULI_ORDER
from .physics.one_photon import OnePhotonModel

EPS = np.finfo(float).eps

# Does a single-qubit Pauli have an X part, a Z part?
X_PART = {"I": 0, "X": 1, "Y": 1, "Z": 0}
Z_PART = {"I": 0, "X": 0, "Y": 1, "Z": 1}


# The entangling attempts 

def accept_probability(protocol, a, loss):
    """The probability that one attempt is accepted."""
    if protocol == "1P":
        # Only one-click outcomes are accepted: true heralds and false (two-emission) heralds
        p = OnePhotonModel(excitation=float(a), loss=float(loss)).accept_probability()
    else:
        # BK fuses 2 photons and succeeds with probability 1/2
        # 4P fuses 4 and succeeds with 9/32
        # The outcomes: accepted, rejected without loss, rejected with loss
        if protocol == "BK":
            success = 0.5
            photons = 2
        else:
            success = 9.0/32.0
            photons = 4

        no_loss = (1.0 - float(loss))**photons
        accepted = success*no_loss
        rejected = (1.0 - success)*no_loss
        outcomes = np.clip(np.array([accepted, rejected, 1.0 - accepted - rejected]), 0.0, None)
        p = float(outcomes[0] / outcomes.sum())

    return min(max(p, 0.0), 1.0)


def pair_channel(protocol, a, loss, phase):
    """The Pauli error of an accepted BK or 1P pair, in Stim's PAULI_CHANNEL_2 order."""
    phase = min(max(float(phase), 0.0), 1.0)
    if protocol == "BK":
        # Bell-phase instability - Z on one of the two electrons, each with probability phase/2
        channel = []
        for label in PAULI_ORDER:
            if label in ("IZ", "ZI"):
                channel.append(0.5*phase)
            else:
                channel.append(0.0)
        return channel

    model = OnePhotonModel(excitation=float(a), loss=float(loss), phase_flip=phase)

    return list(model.stim_pauli_channel_2())


def through_tcnot(channel):
    """
    Map a Pauli error of the heralded electron pair onto the CNOT the pair makes.

    The teleported CNOT uses the pair with one local CNOT per node (the control's nuclear spin
    onto its electron, the target's electron onto its nuclear spin), then measures the
    electrons in Z and X and corrects with X on the target and Z on the control. An X on either
    electron flips the X correction and so ends up as an X on the target; a Z on either electron
    ends up as a Z on the control. XX and ZZ on the pair are its stabilisers and do nothing.
    Both lists are in Stim's PAULI_CHANNEL_2 order; the result acts on (control, target).
    """
    mapped = {}
    for label in PAULI_ORDER:
        mapped[label] = 0.0
    for label, p in zip(PAULI_ORDER, channel):
        z = Z_PART[label[0]] ^ Z_PART[label[1]]
        x = X_PART[label[0]] ^ X_PART[label[1]]
        if p > 0.0 and (x or z):
            new_label = ("Z" if z else "I") + ("X" if x else "I")
            mapped[new_label] += p

    return [mapped[label] for label in PAULI_ORDER]


def direct_boundary_errors(channel):
    """
    What a pair's error on (electron 1, electron 2) does to a weight-2 stabiliser it measures
    directly.

    Each electron couples to its data nucleus and is measured - the parity of the two outcomes is
    the value. An X part on electron i puts the stabiliser's own Pauli on data qubit i, an odd
    number of Z parts flips the value, and the own Pauli on both data qubits is the stabiliser
    itself, which does nothing.
    """
    merged = {}
    for label, p in zip(PAULI_ORDER, channel):
        data = tuple(i + 1 for i in range(2) if X_PART[label[i]])
        flip = (Z_PART[label[0]] + Z_PART[label[1]]) % 2 == 1
        if len(data) == 2:
            data = ()
        if p > 0.0 and (data or flip):
            merged[(data, flip)] = merged.get((data, flip), 0.0) + p

    return merged


class RUSModel:
    """
    The entangling attempts of one protocol (BK, 1P, or 4P) at one point.

    Each attempt takes one tick and is accepted with probability p_accept (p_accept_boundary for
    a 4P weight-2 boundary stabiliser, which is measured with one BK fusion). A rejected attempt
    is repeated, at most max_attempts times.
    """

    def __init__(self, protocol, a, loss, phase, idle, max_attempts):
        if protocol not in ("BK", "1P", "4P"):
            raise ValueError(f"Tragedy! Unknown entanglement protocol: {protocol}")
        if max_attempts is not None and max_attempts < 1:
            raise ValueError(f"No no - max_attempts must be >=1 or None, got {max_attempts}")
        self.protocol = protocol
        self.idle = idle
        self.max_attempts = max_attempts
        self.p_accept = accept_probability(protocol, a, loss)
        if protocol == "4P":
            self.p_accept_boundary = accept_probability("BK", a, loss)
        else:
            self.p_accept_boundary = self.p_accept
        if min(self.p_accept, self.p_accept_boundary) <= 0.0 and max_attempts is None:
            raise ValueError("P(success)=0 for the chosen (a,l), but max_attempts=None "
                             "(unlimited): the schedule would never finish and you'll be here for eternity...")

        # BK and 1P: the PAULI_CHANNEL_2 on (control, target) after the CNOT of an accepted
        #   pair (None when there is no error), and what the pair's error does to a weight-2
        #   stabiliser it measures directly (direct_boundary)
        self.pauli_channel = None
        self.boundary_errors = {}
        if protocol != "4P":
            error = pair_channel(protocol, a, loss, phase)
            channel = through_tcnot(error)
            if any(p > 0.0 for p in channel):
                self.pauli_channel = channel
            self.boundary_errors = direct_boundary_errors(error)

        if protocol == "4P":
            # The errors of an accepted weight-4 measurement
            self.errors_4p = four_photon.errors_per_measurement(phase)
            # A weight-2 stabiliser is one BK fusion: BK's dephasing for photons of
            #   distinguishability D = phase, D - D^2/2, flips its value
            self.flip_boundary = phase - phase**2 / 2
        else:
            self.errors_4p = []
            self.flip_boundary = 0.0

    def attempt(self, rng, boundary=False):
        """One attempt: True if it is accepted. boundary: a 4P weight-2 stabiliser."""
        if boundary:
            accepted = rng.random() < self.p_accept_boundary
        else:
            accepted = rng.random() < self.p_accept
        if self.protocol == "1P":
            if accepted:
                rng.random() 
        elif not accepted:
            rng.random()

        return accepted


# The layout of the code 

@dataclass(frozen=True)
class Stabiliser:
    kind: str # "X" or "Z"
    meas: int # Its measurement qubit (just bookkeeping for 4P)
    datas: tuple # Its data qubits, in the numbering of the 4P error table
    colour: int # 4P standard schedule: stabilisers of one colour share no qubit


class Pair(NamedTuple):
    """
    One heralded pair of a BK/1P round.

    A pair usually makes one CNOT of its stabiliser's measurement, between the measurement
    qubit and one data qubit. With direct_boundary, a weight-2 stabiliser has one pair between
    its two data nodes instead, which measures the whole stabiliser - it makes both CNOTs.
    """
    stab: Stabiliser
    cnots: tuple # The CNOTs it makes, each (control, target)
    slots: tuple # (data qubit, layer) of each CNOT: its place in the zigzag order
    layer: int # The layer it is attempted in (standard schedule)
    direct: bool # Does it measure its weight-2 stabiliser directly?

    @property
    def meas(self):
        return self.stab.meas


@dataclass(frozen=True)
class Layout:
    """
    The rotated surface code of one distance. Qubit i sits at coords[i] (a complex number):
    data qubits at odd, measurement qubits at even coordinates.
    """
    coords: list
    data: list
    x_measure: list
    z_measure: list
    measure: list
    stabilisers: list # X stabilisers, then Z, each by position
    stabiliser_of: dict # {measurement qubit: Stabiliser}
    layers: list # the four layers of a BK/1P round, lists of Pairs
    x_observable: list
    z_observable: list


def make_layout(distance, direct_boundary=False):
    data_coords = set()
    x_obs = []
    z_obs = []

    for x in [i + 0.5 for i in range(distance)]:
        for y in [i + 0.5 for i in range(distance)]:
            q = x*2 + y*2*1j
            data_coords.add(q)
            if y == 0.5:
                z_obs.append(q)
            if x == 0.5:
                x_obs.append(q)

    x_coords = set()
    z_coords = set()

    for x in range(distance + 1):
        for y in range(distance + 1):
            parity = (x % 2) != (y % 2)
            if parity and x in (0, distance) or not parity and y in (0, distance):
                continue
            if parity:
                x_coords.add(x*2 + y*2j)
            else:
                z_coords.add(x*2 + y*2j)

    coords = sorted(data_coords | x_coords | z_coords, key=lambda c: (c.real, c.imag))
    index = {}
    for i, c in enumerate(coords):
        index[c] = i
    x_measure = sorted(index[c] for c in x_coords)
    z_measure = sorted(index[c] for c in z_coords)

    # The stabilisers. The order of a stabiliser's data qubits only numbers them for the 4P
    #   error table (clockwise from the north-east). The colour of the 4P standard schedule
    #   follows the position (2i, 2j) of the measurement qubit
    stabilisers = []
    for kind, measure in (("X", x_measure), ("Z", z_measure)):
        for m in measure:
            c = coords[m]
            datas = []
            for step in (1 - 1j, 1 + 1j, -1 + 1j, -1 - 1j):
                if c + step in index:
                    datas.append(index[c + step])
            i = int(c.real)//2
            j = int(c.imag)//2
            stabilisers.append(Stabiliser(kind, m, tuple(datas), colour=(i % 2)*2 + j%2))

    stabiliser_of = {}
    for s in stabilisers:
        stabiliser_of[s.meas] = s

    # The pairs of a BK/1P round, one per CNOT, in Stim's zigzag order, which is hook-error aware
    # X stabilisers: CNOT(meas -> data); Z stabilisers: CNOT(data -> meas)
    x_order = [1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]
    z_order = [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]
    layers = []
    for k in range(4):
        layer = []
        for m in x_measure:
            q = index.get(coords[m] + x_order[k])
            if q is not None:
                layer.append(Pair(stabiliser_of[m], cnots=((m, q),), slots=((q, k),), layer=k,
                                  direct=False))
        for m in z_measure:
            q = index.get(coords[m] + z_order[k])
            if q is not None:
                layer.append(Pair(stabiliser_of[m], cnots=((q, m),), slots=((q, k),), layer=k,
                                  direct=False))
        layers.append(layer)
    if direct_boundary:
        layers = join_boundary_pairs(layers)

    return Layout(coords=coords, data=sorted(index[c] for c in data_coords), x_measure=x_measure, z_measure=z_measure, measure=sorted(x_measure + z_measure),
                  stabilisers=stabilisers, stabiliser_of=stabiliser_of, layers=layers, x_observable=[index[c] for c in x_obs], z_observable=[index[c] for c in z_obs])


def join_boundary_pairs(layers):
    """
    direct_boundary: replace the two pairs of each weight-2 stabiliser by one pair between
    its two data nodes, which makes both CNOTs. It is attempted in layer 0 if the CNOTs were in
    layers 0 and 1, in layer 3 if they were in 2 and 3: the data qubit that moves has no other
    CNOT in that layer, so every data qubit keeps its order.
    """
    pairs_of = {}

    for layer in layers:
        for p in layer:
            if p.meas not in pairs_of:
                pairs_of[p.meas] = []
            pairs_of[p.meas].append(p)
    new_layers = []
    for layer in layers:
        new_layers.append([p for p in layer if len(pairs_of[p.meas]) == 4])

    for m, pairs in pairs_of.items():
        if len(pairs) != 2:
            continue
        first, second = sorted(pairs, key=lambda p: p.layer)
        assert (first.layer, second.layer) in ((0, 1), (2, 3)), "Eep, unexpected boundary layers"
        if first.layer == 0:
            k = 0
        else:
            k = 3
        for p in (first, second):
            data = p.slots[0][0]
            assert p.layer == k or all(q.slots[0][0] != data for q in layers[k]), \
                f"layer {k} is not free on data qubit {data}"
        new_layers[k].append(Pair(first.stab, cnots=first.cnots + second.cnots, slots=first.slots + second.slots, layer=k, direct=True))
    
    return new_layers


# Errors 

def depolarize(circ, qubits, p):
    if p > 0 and qubits:
        circ.append("DEPOLARIZE1", qubits, [float(p)])


def append_exclusive_errors(circ, stab, merged, flip_target):
    """
    Exclusive errors on one stabiliser. merged: {(data qubits, value flipped): probability};
    each is the stabiliser's own Pauli on those data qubits and, with a flip, flip_target.
    Written as one CORRELATED_ERROR, then ELSE_CORRELATED_ERRORs with conditional probabilities.
    """
    if stab.kind == "X":
        pauli = stim.target_x
    else:
        pauli = stim.target_z
    total = 0.0
    first = True

    for key in sorted(merged):
        datas, flip = key
        p = merged[key]
        remaining = 1.0 - total
        if remaining <= 1e-15:
            break

        p_conditional = min(p / remaining, 1.0)
        if p_conditional > 1e-15:
            targets = [pauli(q) for q in datas]
            if flip:
                targets.append(flip_target)
            if first:
                circ.append("CORRELATED_ERROR", targets, [p_conditional])
            else:
                circ.append("ELSE_CORRELATED_ERROR", targets, [p_conditional])
            first = False
        total += p


def ghz_error_on_check(label):
    """
    What an error of the 4P table does to the check it is used on.

    The table lists Paulis on the heralded four-electron GHZ state (|0000> + |1111>), with
    labels reduced modulo its stabilisers (so Z_1 stands for a Z on any one electron). Each data
    node couples its electron to its nuclear spin and measures the electron - the parity of the
    four outcomes is the check's value. A bit flip (X or Y) on electron i becomes the check's
    own Pauli on data qubit i, and an odd number of phase flips (Z or Y) flips the measured
    value.
    """
    data = set()
    phase_flips = 0

    for t in range(0, len(label), 3): # Pieces like "Z_1"
        pauli = label[t]
        position = int(label[t + 2])
        if pauli in "XY":
            data.add(position)
        if pauli in "ZY":
            phase_flips += 1

    return data, phase_flips % 2 == 1


def append_4p_errors(circ, stab, errors):
    """The distinguishability errors after an accepted 4P measurement of a weight-4 stabiliser."""
    assert len(stab.datas) == 4, "a weight-2 stabiliser is measured with one BK fusion"
    qubit_at = {1: stab.datas[0], 2: stab.datas[1], 3: stab.datas[2], 4: stab.datas[3]}
    merged = {}

    for label, p in errors:
        data, flip = ghz_error_on_check(label)
        if len(data) == 4:
            data = set() # The stabiliser itself does nothing
        if not data and not flip:
            continue
        key = (tuple(sorted(qubit_at[position] for position in data)), flip)
        merged[key] = merged.get(key, 0.0) + p

    append_exclusive_errors(circ, stab, merged, stim.target_x(stab.meas))


# The schedules 

def qubits_of(p):
    """The qubits a pair's CNOTs act on."""
    qubits = []

    for control, target in p.cnots:
        for q in (control, target):
            if q not in qubits:
                qubits.append(q)

    return qubits


def count_per_measurement(pairs):
    counts = {}

    for p in pairs:
        counts[p.meas] = counts.get(p.meas, 0) + 1

    return counts


def spend(circ, p, model, waited=0):
    """
    Use one heralded pair - its CNOTs, then its errors.

    A pair that makes one CNOT (a teleported CNOT) leaves the pair's error mapped through that
    CNOT on (control, target). A pair that waited ticks for the rest of its stabiliser
    (retry cap) also brings the idle noise of its two halves, each kept in a spare nuclear spin
    that idles like any other qubit. The teleported CNOT maps that onto (control, target) too.

    A pair that measures a weight-2 stabiliser directly (direct_boundary) leaves the errors of
    direct_boundary_errors. The value stays on the measurement qubit until the last H of the
    round: an X stabiliser's in the X basis, so its value flip is a Z; a Z stabiliser's is an X.
    """
    for control, target in p.cnots:
        circ.append("CNOT", [control, target])

    if p.direct:
        qubit_at = {1: p.slots[0][0], 2: p.slots[1][0]}
        merged = {}

        for (data, flip), probability in model.boundary_errors.items():
            merged[(tuple(sorted(qubit_at[position] for position in data)), flip)] = probability
        if p.stab.kind == "X":
            flip_target = stim.target_z(p.meas)
        else:
            flip_target = stim.target_x(p.meas)
        append_exclusive_errors(circ, p.stab, merged, flip_target)

        return

    control, target = p.cnots[0]
    if model.pauli_channel:
        circ.append("PAULI_CHANNEL_2", [control, target], model.pauli_channel)
    if waited > 0 and model.idle > 0.0:
        # Depolarizing noise over the whole wait
        q = 0.75 * (1.0 - (1.0 - 4.0 * model.idle / 3.0) ** waited)
        one_half = []
        for label in PAULI_ORDER:
            if label in ("XI", "YI", "ZI"):
                one_half.append(q / 3.0)
            else:
                one_half.append(0.0)
        half = through_tcnot(one_half)
        circ.append("PAULI_CHANNEL_2", [control, target], half)    # the first half
        circ.append("PAULI_CHANNEL_2", [control, target], half)    # the second half


def spend_complete(circ, held, complete, model, tick):
    """Retry cap: use the pairs of the stabilisers completed in this tick, in layer order."""
    for m in complete:
        pairs = sorted(held.pop(m), key=lambda item: item[0].layer)
        for p, arrived in pairs:
            spend(circ, p, model, waited=tick - arrived)


def arrived(circ, p, model, held, tick):
    """
    A pair has succeeded. It is used immediately, except with a retry cap, where a stabiliser
    keeps its pairs until it has all of them (held). A pair that measures its stabiliser
    directly is a whole measurement, so it is always used at once.
    """
    if p.direct or model.max_attempts is None:
        spend(circ, p, model)
    else:
        if p.meas not in held:
            held[p.meas] = []
        held[p.meas].append((p, tick))


def fusions_standard(circ, layout, model, rng):
    """
    The standard BK/1P schedule: the four layers one after another.

    In each tick every unfinished pair of the layer is attempted; the layer ends when all have
    succeeded, or after max_attempts ticks. A pair is spent when it arrives (see arrived). With
    a cap, a stabiliser with a pair that failed is dropped - its later pairs are skipped (counted
    as failed) and none of its CNOTs is applied.
    """
    all_pairs = [p for layer in layout.layers for p in layer]
    # The measurement qubits of the stabilisers measured directly are just bookkeeping
    bookkeeping = set(p.meas for p in all_pairs if p.direct)
    ticks = 0
    attempts = 0
    failed = 0
    erased = set()
    left = count_per_measurement(all_pairs) # Pairs still to succeed, per measurement qubit
    finished = set() # Measurement qubits that are read out
    held = {} # Retry cap: {meas: [(pair, tick it arrived)]}

    for pairs in layout.layers:
        todo = [p for p in pairs if p.meas not in erased]
        failed += len(pairs) - len(todo)
        layer_ticks = 0

        while todo and (model.max_attempts is None or layer_ticks < model.max_attempts):
            layer_ticks += 1
            ticks += 1
            circ.append("TICK")
            attempts += len(todo)
            succeeded = []
            rest = []
            for p in todo:
                if model.attempt(rng):
                    succeeded.append(p)
                else:
                    rest.append(p)
            complete = []
            for p in succeeded:
                left[p.meas] -= 1
                arrived(circ, p, model, held, ticks)
                if left[p.meas] == 0:
                    finished.add(p.meas)
                    if model.max_attempts is not None and not p.direct:
                        complete.append(p.meas)
            busy = set()
            for p in succeeded:
                busy.update(qubits_of(p))
            idle = [q for q in range(len(layout.coords))
                    if q not in busy and q not in finished and q not in bookkeeping]
            depolarize(circ, idle, model.idle)
            spend_complete(circ, held, complete, model, ticks)
            todo = rest
        failed += len(todo)

        for p in todo:
            erased.add(p.meas)

    return ticks, attempts, failed, erased


def fusions_smart(circ, layout, model, rng):
    """
    The smart (greedy) BK/1P schedule.

    In each tick, attempt as many enabled pairs as possible that share no qubit. A pair is
    enabled when its layer is the next unfinished one of its data qubit (so every data qubit
    keeps the zigzag order). Candidates are taken by layer, then by data qubit. A pair that
    measures its stabiliser directly has a slot on each of its two data qubits and is enabled
    when it is next on both. Pairs are used as in the standard schedule. When a pair fails
    max_attempts times its stabiliser is dropped. Its other pairs finish without an attempt and
    none of its CNOTs is applied.
    """
    pairs = [p for layer in layout.layers for p in layer]
    # The measurement qubits of the stabilisers measured directly are just bookkeeping
    bookkeeping = set(p.meas for p in pairs if p.direct)

    def first_slot(i):
        return min((layer, data) for data, layer in pairs[i].slots)

    done = [False] * len(pairs)
    tries = [0] * len(pairs)
    left = count_per_measurement(pairs) # Unfinished pairs per measurement qubit
    finished = set() # Measurement qubits with no unfinished pair
    erased = set()
    held = {} # Retry cap: {meas: [(pair, tick it arrived)]}
    ticks = 0
    attempts = 0
    failed = 0

    while not all(done):
        # The next unfinished (layer, pair) of each data qubit
        first = {}
        for i in range(len(pairs)):
            if not done[i]:
                for data, layer in pairs[i].slots:
                    if data not in first or layer < first[data][0]:
                        first[data] = (layer, i)

        # A pair is enabled when it is the next one on all its data qubits
        enabled = set()
        for layer, i in first.values():
            if all(first[data][1] == i for data, _ in pairs[i].slots):
                enabled.add(i)

        # Take the enabled pairs by layer, then by data qubit, as long as they share no qubit
        used = set()
        selected = []

        for i in sorted(enabled, key=first_slot):
            qubits = qubits_of(pairs[i])
            if used.isdisjoint(qubits):
                used.update(qubits)
                selected.append(i)

        ticks += 1
        circ.append("TICK")
        busy = set()
        complete = []

        for i in selected:
            p = pairs[i]
            if p.meas not in erased:
                tries[i] += 1
                attempts += 1
                if model.attempt(rng):
                    busy.update(qubits_of(p))
                    arrived(circ, p, model, held, ticks)
                elif model.max_attempts is not None and tries[i] >= model.max_attempts:
                    failed += 1
                    erased.add(p.meas)
                else:
                    continue # Failed, but may try again
            done[i] = True
            left[p.meas] -= 1
            if left[p.meas] == 0:
                finished.add(p.meas)
                if (model.max_attempts is not None and p.meas not in erased
                        and not p.direct):
                    complete.append(p.meas)
        idle = [q for q in range(len(layout.coords)) if q not in busy and q not in finished and q not in bookkeeping]
        depolarize(circ, idle, model.idle)
        spend_complete(circ, held, complete, model, ticks)

    return ticks, attempts, failed, erased


def copy_parity(circ, stab):
    """
    Measure a 4P stabiliser in the tick it succeeds by copying its value onto its bookkeeping
    qubit (in |0>), which is read out at the end of the round. Nothing but a 4P error flip acts
    on that qubit in between, so this is the same as measuring the stabiliser right then.
    """
    m = stab.meas
    targets = []
    if stab.kind == "X":
        for d in stab.datas:
            targets += [m, d]
        circ.append("H", [m])
        circ.append("CNOT", targets)
        circ.append("H", [m])
    else:
        for d in stab.datas:
            targets += [d, m]
        circ.append("CNOT", targets)


def attempt_4p(circ, layout, model, rng, selected, done, tries, erased):
    """One tick of 4P attempts on the stabilisers `selected` (their indices)."""
    stabs = layout.stabilisers
    circ.append("TICK")
    busy = set()
    succeeded = []

    for i in selected:
        tries[i] += 1
        if model.attempt(rng, boundary=len(stabs[i].datas) == 2):
            done[i] = True
            succeeded.append(stabs[i])
            busy.update(stabs[i].datas)
        elif model.max_attempts is not None and tries[i] >= model.max_attempts:
            done[i] = True
            erased.add(stabs[i].meas)
    depolarize(circ, [q for q in layout.data if q not in busy], model.idle)

    for stab in succeeded:
        copy_parity(circ, stab) # Measured in the tick it succeeds
        if len(stab.datas) == 4:
            append_4p_errors(circ, stab, model.errors_4p)
        elif model.flip_boundary > 0.0:
            # A BK fusion: its error only flips the value
            circ.append("X_ERROR", [stab.meas], [model.flip_boundary])


def fusions_4p(circ, layout, model, rng, smart):
    """
    The 4P schedule. Each attempt measures one whole stabiliser.

    Standard: the four colours one after another, every unfinished stabiliser of the colour
    attempted in each tick. Smart: in each tick, as many unfinished stabilisers as possible that
    share no qubit, starting at a place that moves on with every tick (so no stabiliser waits
    for ever). Idle noise on the data qubits not in a stabiliser that succeeds in the tick.
    """
    stabs = layout.stabilisers
    done = [False]*len(stabs)
    tries = [0] * len(stabs)
    erased = set()
    ticks = 0

    if smart:
        while not all(done):
            pending = [i for i in range(len(stabs)) if not done[i]]
            k = ticks % len(pending)
            used = set()
            selected = []
            for i in pending[k:] + pending[:k]:
                qubits = (stabs[i].meas,) + stabs[i].datas
                if not used.intersection(qubits):
                    used.update(qubits)
                    selected.append(i)
            ticks += 1
            attempt_4p(circ, layout, model, rng, selected, done, tries, erased)
    else:
        for colour in range(4):
            group = [i for i in range(len(stabs)) if stabs[i].colour == colour]
            while not all(done[i] for i in group):
                ticks += 1
                attempt_4p(circ, layout, model, rng, [i for i in group if not done[i]], done, tries, erased)

    return ticks, sum(tries), erased


# The circuit 

def measure_round(circ, layout, model, scheduler, rng):
    """One round of stabiliser measurements."""
    circ.append("TICK")
    if model.protocol == "4P":
        ticks, attempts, erased = fusions_4p(circ, layout, model, rng, smart=scheduler == "smart")
        # Each stabiliser's value was copied onto its bookkeeping qubit in the tick it
        #   succeeded (copy_parity); read them all out, one record per measurement qubit as in
        #   BK/1P. A dropped stabiliser reads its untouched bookkeeping qubit (always 0)
        circ.append("TICK")
        circ.append("MR", layout.measure)
        circ.append("TICK")

        return ticks, attempts, len(erased), erased

    circ.append("H", layout.x_measure)
    # Each stabiliser's CNOTs are applied during the attempts, when its pairs are spent
    if scheduler == "standard":
        ticks, attempts, failed, erased = fusions_standard(circ, layout, model, rng)
    else:
        ticks, attempts, failed, erased = fusions_smart(circ, layout, model, rng)
    circ.append("TICK")
    circ.append("H", layout.x_measure)
    circ.append("TICK")
    circ.append("MRZ", layout.measure)

    return ticks, attempts, failed, erased


def append_detectors(circ, layout, memory_x, erased):
    """
    The detectors and the observable. A dropped stabiliser has no detector in that round - its
    next measurement is compared with its last kept one. The first measurement of a stabiliser
    of the other basis is random and only sets the reference.
    """
    rounds = len(erased)
    n_meas = len(layout.measure)
    total = rounds*n_meas + len(layout.data)
    meas_position = {q: i for i, q in enumerate(layout.measure)}
    data_position = {q: i for i, q in enumerate(layout.data)}

    def meas_record(r, q): # The record of measurement qubit q in round r
        return r * n_meas + meas_position[q] - total

    def data_record(q): # The record of data qubit q at the end
        return rounds*n_meas + data_position[q] - total

    if memory_x:
        basis = set(layout.x_measure)
    else:
        basis = set(layout.z_measure)
    last = {} # The last round in which each stabiliser was kept
    for q in layout.measure:
        last[q] = -1
    for r in range(rounds):
        for q in layout.measure:
            if q in erased[r]:
                continue
            previous = last[q]
            last[q] = r
            if previous < 0 and q not in basis:
                continue
            targets = [stim.target_rec(meas_record(r, q))]
            if previous >= 0:
                targets.append(stim.target_rec(meas_record(previous, q)))
            c = layout.coords[q]
            circ.append("DETECTOR", targets, [c.real, c.imag, float(r)])

    # The final detectors: each stabiliser of the basis against the final data measurement
    for q in sorted(basis):
        records = [data_record(d) for d in layout.stabiliser_of[q].datas]
        if last[q] >= 0:
            records.append(meas_record(last[q], q))
        records.sort(reverse=True)
        c = layout.coords[q]
        circ.append("DETECTOR", [stim.target_rec(x) for x in records],
                    [c.real, c.imag, float(rounds)])
    if memory_x:
        observable_qubits = layout.x_observable
    else:
        observable_qubits = layout.z_observable
        
    records = sorted((data_record(q) for q in observable_qubits), reverse=True)
    circ.append("OBSERVABLE_INCLUDE", [stim.target_rec(x) for x in records], 0.0)


def build_circuit(layout, model, memory_x, rounds, scheduler, rng):
    """One shot: the memory experiment with its sampled RUS schedule."""
    if memory_x:
        basis = "X"
    else:
        basis = "Z"
    circ = stim.Circuit()
    for q, c in enumerate(layout.coords):
        circ.append("QUBIT_COORDS", [q], [c.real, c.imag])

    circ.append("R" + basis, layout.data)
    circ.append("RZ", layout.measure)
    ticks = 0
    attempts = 0
    failed = 0
    erased = []

    for _ in range(rounds):
        t, a, f, e = measure_round(circ, layout, model, scheduler, rng)
        ticks += t
        attempts += a
        failed += f
        erased.append(e)

    circ.append("M" + basis, layout.data)
    append_detectors(circ, layout, memory_x, erased)

    return circ, ticks, attempts, failed


# Monte Carlo 

def wilson_interval(failures, shots, confidence):
    """The Wilson score interval. The exact end when no shot or every shot fails."""
    p = failures/shots

    if failures == 0:
        alpha = 1 - confidence
        return 0.0, 1 - (alpha/2)**(1/shots)

    if failures == shots:
        alpha = 1 - confidence
        return (alpha/2)**(1/shots), 1.0

    z = stats.norm.ppf((1 + confidence)/2)
    denominator = 1 + z**2/shots
    center = (p + z**2/(2*shots))/denominator
    spread = z*math.sqrt(p*(1 - p)/shots + z**2/(4*shots**2))/denominator

    return max(0.0, center - spread), min(1.0, center + spread)


def binomial_stderr(p, n):
    """sqrt(p(1-p)/n), with p moved 0.5/n into (0, 1) when it is 0 or 1."""
    if p <= 0 or p >= 1:
        p = max(0.5/n, min(p, 1 - 0.5/n))

    return math.sqrt(p*(1 - p) / n)


def per_round(p_all, rounds):
    """The failure rate of the whole experiment as an equivalent rate per round."""
    p_all = min(max(float(p_all), 0.0), 1.0 - EPS)
    return -math.expm1(math.log1p(-p_all) / float(rounds))


def estimate_logical_error_rates(code_task, distance, rounds, shots, inner, seed, protocol, a,
                                 loss, phase, idle, max_attempts, scheduler, direct_boundary=False):
    """
    The logical failure probability of the memory experiment at one point.

    Each circuit (one sampled RUS schedule) is turned into a detector error model and a matcher
    once, then sampled for `inner` shots (fewer for the last circuit), until `shots` shots are
    decoded. The shots of one circuit share its schedule, so the main standard error and
    intervals treat each circuit as a cluster.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if inner < 1:
        raise ValueError(f"inner must be >= 1, got {inner}")
    if scheduler not in ("standard", "smart"):
        raise ValueError(f"Unknown cnot_scheduler: {scheduler}")
    code, task = code_task.split(":")
    if task not in ("rotated_memory_x", "rotated_memory_z"):
        raise ValueError(f"Unrecognised task: {task}")
    memory_x = task == "rotated_memory_x"
    if protocol == "4P" and direct_boundary:
        raise ValueError("4P already measures its boundary stabilisers directly")
    model = RUSModel(protocol, a, loss, phase, idle, max_attempts)
    layout = make_layout(distance, direct_boundary)
    if protocol == "4P":
        pairs_per_round = len(layout.stabilisers)
    else:
        pairs_per_round = sum(len(layer) for layer in layout.layers)

    rng = np.random.default_rng(seed)
    if seed is None:
        stim_seeds = np.random.default_rng(None)
    else:
        stim_seeds = np.random.default_rng(int(seed) ^ 0x5EED5EED)

    failures = 0
    clusters = [] # (shots, failures) of each circuit
    # Totals weighted by the shots of each circuit
    ticks = 0
    fusion_ticks = 0
    attempts = 0
    cap_failed = 0
    remaining = shots

    while remaining > 0:
        n = min(inner, remaining)
        circuit, c_ticks, c_attempts, c_failed = build_circuit(layout, model, memory_x, rounds, scheduler, rng)
        dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        matching = pymatching.Matching.from_detector_error_model(dem)
        stim_seed = None

        if seed is not None:
            stim_seed = int(stim_seeds.integers(0, 2**63, dtype=np.uint64))

        sampler = circuit.compile_detector_sampler(seed=stim_seed)
        detections, observed = sampler.sample(n, separate_observables=True)
        predicted = matching.decode_batch(detections.astype(np.uint8))
        fails = int(np.count_nonzero(predicted[:, 0] != observed[:, 0]))
        failures += fails
        clusters.append((n, fails))
        ticks += (3*rounds + c_ticks)*n # Three fixed ticks per round
        fusion_ticks += c_ticks*n
        attempts += c_attempts*n
        cap_failed += c_failed*n
        remaining -= n
    tot_ticks = float(ticks)
    tot_fusion_ticks = float(fusion_ticks)
    tot_attempts = float(attempts)
    tot_cap_failed = float(cap_failed)
    tot_pairs = float(rounds * pairs_per_round*shots)
    tot_rounds = float(rounds * shots)

    p = failures / shots
    stderr_binomial = binomial_stderr(p, shots)
    ci68_binomial = wilson_interval(failures, shots, 0.6827)
    ci95_binomial = wilson_interval(failures, shots, 0.95)

    n_clusters = len(clusters)
    if n_clusters > 1:
        residuals = np.asarray([f - size * p for size, f in clusters], dtype=float)
        variance = (n_clusters / (n_clusters - 1.0)) * float(
            np.dot(residuals, residuals)) / float(shots * shots)
        stderr_cluster = math.sqrt(max(variance, 0.0))
    else:
        stderr_cluster = stderr_binomial
    counts = {}
    for cluster in clusters:
        counts[cluster] = counts.get(cluster, 0) + 1
    histogram = sorted(counts.items()) # [((shots, failures), number of circuits)]

    if n_clusters > 1 and inner > 1:
        weights = np.asarray([count for _key, count in histogram], dtype=float) / n_clusters
        sizes = np.asarray([key[0] for key, _count in histogram], dtype=float)
        fails = np.asarray([key[1] for key, _count in histogram], dtype=float)
        if seed is None:
            boot_rng = np.random.default_rng(None)
        else:
            boot_rng = np.random.default_rng(int(seed) ^ 0xC1A55EED)
        picks = boot_rng.multinomial(n_clusters, weights, size=2000)
        boot_shots = picks @ sizes
        boot_fails = picks @ fails
        rates = np.divide(boot_fails, boot_shots, out=np.zeros_like(boot_fails),
                          where=boot_shots > 0)
        ci68_low, ci68_high = np.quantile(rates, [(1.0 - 0.6827)/2.0, 1.0 - (1.0 - 0.6827)/2.0])
        ci95_low, ci95_high = np.quantile(rates, [0.025, 0.975])
        method = "cluster_robust_se_with_whole_circuit_bootstrap_ci"
        stderr = stderr_cluster
    else:
        ci68_low, ci68_high = ci68_binomial
        ci95_low, ci95_high = ci95_binomial
        method = "binomial_se_with_wilson_or_exact_ci"
        stderr = stderr_binomial

    derivative = (1.0 / float(rounds))*(1.0 - min(p, 1.0 - EPS))**(1.0/float(rounds) - 1.0)
    round68_low = per_round(ci68_low, rounds)
    round68_high = per_round(ci68_high, rounds)

    def per_pair(x):
        if tot_pairs > 0:
            return x / tot_pairs

        return 0.0

    return {
        "distance": float(distance),
        "rounds": float(rounds),
        "shots": float(shots),
        "inner_shots_per_circuit": float(inner),
        "circuits_built": float(n_clusters),
        "logical_failures": float(failures),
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
        "p_cycle_ci68_low_binomial": float(ci68_binomial[0]),
        "p_cycle_ci68_high_binomial": float(ci68_binomial[1]),
        "p_cycle_ci95_low_binomial": float(ci95_binomial[0]),
        "p_cycle_ci95_high_binomial": float(ci95_binomial[1]),
        "p_cycle_stderr_cluster": float(stderr_cluster),
        "p_round": float(per_round(p, rounds)),
        "p_round_stderr": float(abs(derivative) * stderr),
        "p_round_lower": float(round68_low),
        "p_round_upper": float(round68_high),
        "p_round_ci68_low": float(round68_low),
        "p_round_ci68_high": float(round68_high),
        "p_round_ci95_low": float(per_round(ci95_low, rounds)),
        "p_round_ci95_high": float(per_round(ci95_high, rounds)),
        "uncertainty_method": method,
        "cluster_failure_histogram": [[int(size), int(f), int(count)] for (size, f), count in histogram],
        "seed": None if seed is None else int(seed),
        "diagnostics_enabled": False,
        "total_ticks_weighted": tot_ticks,
        "total_pairs_weighted": tot_pairs,
        "total_fusion_ticks_weighted": tot_fusion_ticks,
        "total_attempts_weighted": tot_attempts,
        "total_cap_failed_pairs_weighted": tot_cap_failed,
        "total_rounds_weighted": tot_rounds,
        "avg_ticks_per_round": tot_ticks / tot_rounds,
        "avg_pairs_per_round": tot_pairs / tot_rounds,
        "avg_attempts_spent_per_round": tot_attempts / tot_rounds,
        "avg_attempts_spent_per_cnot": per_pair(tot_attempts),
        "avg_wall_time_per_cnot_pair_in_layers_ticks": per_pair(tot_fusion_ticks),
        "avg_wall_time_per_cnot_pair_whole_round_ticks": per_pair(tot_ticks),
        "fraction_pairs_failed_due_to_cap": per_pair(tot_cap_failed),
    }


# One point 

SIMULATOR_MODEL_VERSION = "tcenter-circuit-model-2026-12-v9"


def estimate(config, shots, inner=20, seed=None):
    row = estimate_logical_error_rates(
        config.code_task,
        distance=config.distance,
        rounds=config.number_of_rounds(),
        shots=int(shots),
        inner=int(inner),
        seed=seed,
        protocol=config.protocol,
        a=config.a,
        loss=config.loss,
        phase=config.phase,
        idle=config.idle_global,
        max_attempts=config.max_attempts,
        scheduler=config.scheduler,
        direct_boundary=config.direct_boundary,
    )

    row["simulator_model_version"] = SIMULATOR_MODEL_VERSION
    row["one_photon_model"] = config.one_photon_model

    if config.direct_boundary:
        # Only then, so that rows without the option stay as they were
        row["direct_boundary"] = True

    return row
