# Quantum_Unistochastic_Dynamics 



# ======================================================================
# Quantum_Unistochastic_Dynamics_V1.py
# ======================================================================
#
# Quantum Unistochastic Dynamics V1
#
# Adaptive Unitary Evolution
# Generalized Quantum Amplitude Amplification
# Coherent Multi-Step Transition Dynamics
# Qiskit Three-Qubit Local Operators
# Exact Cyclic Transfer Normalization
# Exact Constrained Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez Ridge.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import re

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

QUBITS = 3

DIM = 1 << QUBITS

TOTAL = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

COHERENCE_LENGTHS = (
    2,
    3,
    5,
    8
)

LEARNING_PHASES = (
    0.08,
    0.16,
    0.28
)

STRENGTHS = (
    0.04,
    0.12,
    0.30
)

BATCH_SIZE = 256

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# PARAMETRI MODELA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    learning_phase: float

    coherence: int

    strength: float


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def dagger(matrix):

    return np.swapaxes(
        matrix.conj(),
        -1,
        -2
    )


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    values = tuple(
        sorted(int(x) for x in numbers)
    )

    if not values:
        return 0

    maximum = 1
    current = 1

    for a, b in zip(
        values,
        values[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        maximum = max(
            maximum,
            current
        )

    return maximum


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenih granica."
    )

    return value


# ======================================================================
# UCITAVANJE CSV
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(
    draws,
    n
):

    result = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    result[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            result.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica istorijskih kombinacija."
    )

    return result


# ======================================================================
# LOKALNA KVANTNA GEOMETRIJA
# ======================================================================
#
# Brojevi 1..39 posmatraju se kao ciklicni graf.
#
# Za svaku poziciju i postoji lokalno stanje
# tri uzastopna cvora:
#
# (i, i+1, i+2)
#
# Indeksi se racunaju modulo N.
#
# Svaka trojka ima 8 mogucih konfiguracija:
#
# 000, 001, 010, 011,
# 100, 101, 110, 111
#
# Svaka istorijska sedmorka istovremeno
# odredjuje svih 39 lokalnih konfiguracija.
#
# ======================================================================

def local_codes(
    incidence
):

    incidence = np.asarray(
        incidence,
        dtype=np.int16
    )

    first = incidence

    second = np.roll(
        incidence,
        -1,
        axis=1
    )

    third = np.roll(
        incidence,
        -2,
        axis=1
    )

    codes = (
        4 * first
        + 2 * second
        + third
    )

    require(
        np.all(codes >= 0)
        and np.all(codes < DIM),
        "Neispravan lokalni kvantni kod."
    )

    return codes.astype(
        np.int16
    )


# ======================================================================
# QISKIT POCETNI UNITARNI OPERATOR
# ======================================================================
#
# Tri kubita.
#
# Rotacije pripremaju pocetnu amplitudnu dinamiku.
# Kontrolisane faze povezuju lokalne dogadjaje.
#
# Matrica operatora se direktno koristi
# za istorijsko ucenje i NEXT predikciju.
#
# ======================================================================

@lru_cache(maxsize=1)
def initial_quantum_operator():

    circuit = QuantumCircuit(
        QUBITS
    )

    circuit.h(0)
    circuit.h(1)
    circuit.h(2)

    circuit.rz(
        math.pi / 7.0,
        0
    )

    circuit.rz(
        -math.pi / 5.0,
        1
    )

    circuit.rz(
        math.pi / 9.0,
        2
    )

    circuit.cp(
        math.pi / 3.0,
        0,
        1
    )

    circuit.cp(
        -math.pi / 4.0,
        1,
        2
    )

    circuit.cp(
        math.pi / 6.0,
        0,
        2
    )

    circuit.ry(
        math.pi / 17.0,
        0
    )

    circuit.ry(
        -math.pi / 19.0,
        1
    )

    circuit.ry(
        math.pi / 23.0,
        2
    )

    matrix = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            dagger(matrix) @ matrix,
            np.eye(DIM),
            atol=TOL,
            rtol=0.0
        ),
        "Pocetni Qiskit operator nije unitaran."
    )

    matrix.setflags(
        write=False
    )

    return matrix


# ======================================================================
# QISKIT PHASE ORACLE
# ======================================================================
#
# S_x(phi) =
#
# I + (exp(i*phi)-1) |x><x|
#
# Oracle oznacava jednu od osam baznih
# konfiguracija lokalne trojke.
#
# ======================================================================

@lru_cache(maxsize=None)
def phase_oracle(
    state,
    phase
):

    state = int(state)
    phase = float(phase)

    require(
        0 <= state < DIM,
        "Neispravno stanje faznog orakla."
    )

    circuit = QuantumCircuit(
        QUBITS
    )

    inverted = []

    for qubit in range(QUBITS):

        bit = (
            state >> qubit
        ) & 1

        if bit == 0:

            circuit.x(
                qubit
            )

            inverted.append(
                qubit
            )

    circuit.mcp(
        phase,
        [0, 1],
        2
    )

    for qubit in reversed(
        inverted
    ):

        circuit.x(
            qubit
        )

    matrix = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    expected = np.eye(
        DIM,
        dtype=np.complex128
    )

    expected[
        state,
        state
    ] = np.exp(
        1j * phase
    )

    require(
        np.allclose(
            matrix,
            expected,
            atol=TOL,
            rtol=0.0
        ),
        "Qiskit fazni oracle nije dosledan."
    )

    matrix.setflags(
        write=False
    )

    return matrix


@lru_cache(maxsize=None)
def phase_oracle_table(
    phase
):

    table = np.stack(
        [
            phase_oracle(
                state,
                phase
            )
            for state in range(DIM)
        ]
    )

    diagonal = np.diagonal(
        table,
        axis1=1,
        axis2=2
    ).copy()

    diagonal.setflags(
        write=False
    )

    return diagonal


# ======================================================================
# UNITARNA PROVERA
# ======================================================================

def check_unitary_bank(
    bank
):

    require(
        bank.ndim == 3
        and bank.shape[1:] == (DIM, DIM),
        "Pogresna dimenzija unitarne memorije."
    )

    require(
        np.all(np.isfinite(bank)),
        "Unitarna memorija sadrzi NaN ili Inf."
    )

    identity = np.eye(
        DIM,
        dtype=np.complex128
    )

    error = float(
        np.max(
            np.abs(
                dagger(bank)
                @ bank
                - identity
            )
        )
    )

    require(
        error < 1.0e-7,
        "Unitarna memorija izgubila je unitarnost."
    )


def check_unistochastic(
    probabilities
):

    require(
        np.all(np.isfinite(probabilities)),
        "Unistohasticka matrica nije konacna."
    )

    require(
        np.all(probabilities >= -TOL),
        "Negativna unistohasticka verovatnoca."
    )

    require(
        np.allclose(
            probabilities.sum(axis=-1),
            1.0,
            atol=1.0e-7,
            rtol=0.0
        ),
        "Redovi unistohasticke matrice nisu normalizovani."
    )

    require(
        np.allclose(
            probabilities.sum(axis=-2),
            1.0,
            atol=1.0e-7,
            rtol=0.0
        ),
        "Kolone unistohasticke matrice nisu normalizovane."
    )


# ======================================================================
# ADAPTIVNO KVANTNO UCENJE
# ======================================================================
#
# Poznati lokalni prelaz:
#
# x -> y
#
# Trenutni operator:
#
# U
#
# Generalizovana amplifikacija:
#
# U_new = U S_x U^dagger S_y U
#
# S_x i S_y su Qiskit fazni orakli.
#
# Ova konstrukcija cuva unitarnost.
#
# Za efikasno izvrsavanje koristimo:
#
# v = U|x>
#
# U S_x U^dagger =
#
# I + (exp(i*phi)-1) |v><v|
#
# Ucenje se izvrsava tek nakon poznatog
# rezultata prethodne predikcije.
#
# ======================================================================

class AdaptiveUnitaryMemory:

    def __init__(
        self,
        n,
        learning_phase
    ):

        self.n = int(n)

        self.learning_phase = float(
            learning_phase
        )

        self.bank = np.broadcast_to(
            initial_quantum_operator(),
            (
                self.n,
                DIM,
                DIM
            )
        ).copy()

        self.oracle = phase_oracle_table(
            self.learning_phase
        )

        self.rows = np.arange(
            self.n
        )

        self.transitions = 0

        check_unitary_bank(
            self.bank
        )

    def update(
        self,
        source,
        target
    ):

        source = np.asarray(
            source,
            dtype=np.int64
        )

        target = np.asarray(
            target,
            dtype=np.int64
        )

        require(
            source.shape == (self.n,)
            and target.shape == (self.n,),
            "Neispravna velicina lokalnog prelaza."
        )

        require(
            np.all(source >= 0)
            and np.all(source < DIM)
            and np.all(target >= 0)
            and np.all(target < DIM),
            "Lokalni prelaz izvan opsega."
        )

        # v_i = U_i |source_i>

        amplitude = self.bank[
            self.rows,
            :,
            source
        ].copy()

        # S_target U

        target_phase = self.oracle[
            target
        ]

        marked = (
            target_phase[:, :, None]
            * self.bank
        )

        # Koeficijent faznog orakla izvora.

        alpha = (
            self.oracle[
                source,
                source
            ]
            - 1.0
        )

        # <v| S_target U

        contraction = np.einsum(
            "bi,bij->bj",
            amplitude.conj(),
            marked
        )

        # U S_source U^dagger S_target U

        updated = (
            marked
            +
            alpha[:, None, None]
            * amplitude[:, :, None]
            * contraction[:, None, :]
        )

        # ==========================================================
        # NUMERICKA STABILIZACIJA UNITARNIH OPERATORA
        # ==========================================================
        #
        # Polarna dekompozicija preko SVD.
        #
        # U = L Sigma R^dagger
        #
        # Najblizi unitarni operator:
        #
        # U_stable = L R^dagger
        #
        # Cuva kompleksne faze i sprecava
        # akumulaciju numericke greske.
        #
        # ==========================================================

        require(
            np.all(np.isfinite(updated)),
            "Adaptivni operator sadrzi NaN ili Inf."
        )

        left, singular_values, right_h = np.linalg.svd(
            updated,
            full_matrices=False
        )

        require(
            np.all(singular_values > 1.0e-12),
            "Degeneracija adaptivnog operatora."
        )

        self.bank = (
            left @ right_h
        )

        self.transitions += 1

        if self.transitions % 256 == 0:

            check_unitary_bank(
                self.bank
            )


# ======================================================================
# KOHERENTNA VISEKORACNA DINAMIKA
# ======================================================================
#
# U_total = U_t U_(t-1) ... U_(t-L+1)
#
# P_coherent = |U_total|^2
#
# Kontrolni model:
#
# P_incoherent =
#
# |U_t|^2 |U_(t-1)|^2 ... |U_(t-L+1)|^2
#
# Koherentna dinamika zadrzava kompleksne faze.
#
# Kontrolna dinamika uklanja faze nakon
# svakog pojedinacnog koraka.
#
# ======================================================================

def transition_amplitudes(
    operators,
    source,
    coherent=True
):

    n = len(source)

    rows = np.arange(n)

    if coherent:

        amplitude = np.zeros(
            (n, DIM),
            dtype=np.complex128
        )

        amplitude[
            rows,
            source
        ] = 1.0

        for operator in operators:

            amplitude = np.einsum(
                "bij,bj->bi",
                operator,
                amplitude
            )

        probabilities = (
            np.abs(amplitude) ** 2
        )

    else:

        probabilities = np.zeros(
            (n, DIM),
            dtype=np.float64
        )

        probabilities[
            rows,
            source
        ] = 1.0

        for operator in operators:

            transition = (
                np.abs(operator) ** 2
            )

            probabilities = np.einsum(
                "bij,bj->bi",
                transition,
                probabilities
            )

    normalization = (
        probabilities.sum(
            axis=1,
            keepdims=True
        )
    )

    require(
        np.all(
            np.abs(normalization - 1.0)
            < 1.0e-6
        ),
        "Visekoracna evolucija nije normalizovana."
    )

    probabilities = (
        probabilities / normalization
    )

    require(
        np.all(np.isfinite(probabilities)),
        "Neispravna visekoracna raspodela."
    )

    return probabilities


# ======================================================================
# HRONOLOSKA EVOLUCIJA
# ======================================================================
#
# Za predikciju t:
#
# - raspoloziva su kola 0 ... t-1
# - operator je naucen do prelaza t-2 -> t-1
# - koriste se poslednjih L raspolozivih operatora
# - pocetno stanje je konfiguracija kola t-L
#
# Tek posle predikcije t:
#
# - poznati rezultat t azurira operator
#
# Istorijski operatori predstavljaju memoriju
# celokupnog dotadasnjeg ucenja.
#
# ======================================================================

@dataclass
class EvolutionResult:

    coherent: dict

    incoherent: dict

    transitions: int

    final_bank: np.ndarray


def evolve_history(
    codes,
    learning_phase,
    lengths,
    start,
    stop,
    include_control=False
):

    count, n = codes.shape

    lengths = tuple(
        sorted(
            set(
                int(x)
                for x in lengths
            )
        )
    )

    require(
        len(lengths) > 0,
        "Nisu zadate duzine koherencije."
    )

    require(
        min(lengths) >= 1,
        "Neispravna duzina koherencije."
    )

    require(
        max(lengths) <= start,
        "Nedovoljna istorija za koherentni prozor."
    )

    require(
        1 <= start < stop <= count + 1,
        "Neispravne granice evolucije."
    )

    memory = AdaptiveUnitaryMemory(
        n,
        learning_phase
    )

    operator_history = deque(
        maxlen=max(lengths)
    )

    shape = (
        stop - start,
        n,
        DIM
    )

    coherent = {
        length: np.empty(
            shape,
            dtype=np.float64
        )
        for length in lengths
    }

    incoherent = {}

    if include_control:

        incoherent = {
            length: np.empty(
                shape,
                dtype=np.float64
            )
            for length in lengths
        }

    for t in range(
        1,
        stop
    ):

        # Operator dostupan pre rezultata t.
        #
        # Memorija pri update operaciji dobija
        # novi niz, pa raniji operator ostaje sacuvan.

        operator_history.append(
            memory.bank
        )

        if t >= start:

            available = tuple(
                operator_history
            )

            for length in lengths:

                require(
                    len(available) >= length,
                    "Nepotpuna memorija koherencije."
                )

                recent_operators = (
                    available[-length:]
                )

                source = codes[
                    t - length
                ]

                coherent[length][t - start] = (
                    transition_amplitudes(
                        recent_operators,
                        source,
                        coherent=True
                    )
                )

                if include_control:

                    incoherent[length][t - start] = (
                        transition_amplitudes(
                            recent_operators,
                            source,
                            coherent=False
                        )
                    )

        # Ako je t == count, radi se o NEXT.
        # Stvarni rezultat tada ne postoji.

        if t < count:

            memory.update(
                codes[t - 1],
                codes[t]
            )

    check_unitary_bank(
        memory.bank
    )

    expected_transitions = min(
        count - 1,
        stop - 1
    )

    require(
        memory.transitions == expected_transitions,
        "Nisu obradjeni svi dostupni istorijski prelazi."
    )

    return EvolutionResult(
        coherent=coherent,
        incoherent=incoherent,
        transitions=memory.transitions,
        final_bank=memory.bank.copy()
    )


# ======================================================================
# LOKALNI KVANTNI FAKTORI
# ======================================================================
#
# P_i(c) je Qiskit verovatnoca lokalnog
# trokubitskog izlaza c.
#
# Pozitivna potencijalna funkcija:
#
# F_i(c) = 1 + strength * (8 P_i(c) - 1)
#
# strength < 1 cuva pozitivnost faktora.
#
# Zavrsna raspodela sedmorki dobija se preko
# proizvoda 39 medjusobno preklopljenih faktora.
#
# ======================================================================

def quantum_factors(
    probabilities,
    strength
):

    require(
        0.0 < strength < 1.0,
        "Neispravna jacina kvantnih faktora."
    )

    require(
        np.all(np.isfinite(probabilities)),
        "Kvantne verovatnoce nisu konacne."
    )

    require(
        np.all(probabilities >= -TOL),
        "Negativna lokalna verovatnoca."
    )

    require(
        np.allclose(
            probabilities.sum(axis=-1),
            1.0,
            atol=1.0e-8,
            rtol=0.0
        ),
        "Lokalne verovatnoce nisu normalizovane."
    )

    factors = (
        1.0
        + strength
        * (
            DIM * probabilities
            - 1.0
        )
    )

    require(
        np.all(factors > 0.0),
        "Nepozitivna lokalna masa."
    )

    return factors


# ======================================================================
# EXACT CYCLIC TRANSFER NORMALIZATION
# ======================================================================
#
# Binarna konfiguracija sedmorke:
#
# x_0, x_1, ..., x_38
#
# Lokalni faktor:
#
# F_i(x_i, x_(i+1), x_(i+2))
#
# Ukupna masa:
#
# W(x) = product_i F_i(...)
#
# Z = sum_{sum x_i = 7} W(x)
#
# Transfer koristi cetiri stanja:
#
# 00, 01, 10, 11
#
# Prelaz:
#
# (a,b) -> (b,c)
#
# Polinomski stepen broji izabrane brojeve.
#
# Zatvaranje prstena vrsi se tragom transfera.
#
# ======================================================================

def transfer_partition_batch(
    factors,
    k
):

    factors = np.asarray(
        factors,
        dtype=np.float64
    )

    require(
        factors.ndim == 3
        and factors.shape[2] == DIM,
        "Neispravan oblik transfernih faktora."
    )

    count, n, _ = factors.shape

    require(
        1 <= k <= n,
        "Neispravna kardinalnost transfera."
    )

    # table[batch, cardinality, initial_pair, current_pair]

    table = np.zeros(
        (count, k + 1, 4, 4),
        dtype=np.float64
    )

    table[:, 0] = np.eye(
        4,
        dtype=np.float64
    )

    for position in range(n):

        following = np.zeros_like(
            table
        )

        maximum = min(
            position,
            k
        )

        for previous_pair in range(4):

            second_bit = (
                previous_pair & 1
            )

            for bit in (0, 1):

                next_pair = (
                    2 * second_bit
                    + bit
                )

                local_state = (
                    2 * previous_pair
                    + bit
                )

                width = min(
                    maximum + 1,
                    k + 1 - bit
                )

                if width <= 0:
                    continue

                values = factors[
                    :,
                    position,
                    local_state
                ]

                following[
                    :,
                    bit:bit + width,
                    :,
                    next_pair
                ] += (
                    table[
                        :,
                        :width,
                        :,
                        previous_pair
                    ]
                    *
                    values[:, None, None]
                )

        table = following

    # Posle N koraka zavrsni par mora biti
    # jednak pocetnom paru.

    partition = np.trace(
        table[:, k],
        axis1=1,
        axis2=2
    )

    require(
        np.all(np.isfinite(partition)),
        "Transferna normalizacija nije konacna."
    )

    require(
        np.all(partition > 0.0),
        "Transferna normalizacija nije pozitivna."
    )

    return partition


def transfer_partition(
    factors,
    k
):

    return float(
        transfer_partition_batch(
            factors[None, ...],
            k
        )[0]
    )


# ======================================================================
# HRONOLOSKI NLL
# ======================================================================

def evaluate_probabilities(
    probabilities,
    target_codes,
    strength,
    k
):

    count = len(
        target_codes
    )

    require(
        len(probabilities) == count,
        "Neuskladjene predikcije i stvarni rezultati."
    )

    require(
        count > 0,
        "Prazna evaluacija."
    )

    losses = np.empty(
        count,
        dtype=np.float64
    )

    for start in range(
        0,
        count,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            count
        )

        factors = quantum_factors(
            probabilities[start:stop],
            strength
        )

        partition = transfer_partition_batch(
            factors,
            k
        )

        observed = np.take_along_axis(
            factors,
            target_codes[
                start:stop,
                :,
                None
            ],
            axis=2
        )[:, :, 0]

        log_mass = np.log(
            observed
        ).sum(axis=1)

        losses[start:stop] = (
            np.log(partition)
            - log_mass
        )

    require(
        np.all(np.isfinite(losses)),
        "NLL nije konacan."
    )

    require(
        np.all(losses >= -TOL),
        "Verovatnoca kombinacije veca od jedan."
    )

    return float(
        losses.mean()
    )


# ======================================================================
# IZBOR PARAMETARA HRONOLOSKOM VALIDACIJOM
# ======================================================================

@dataclass
class Selection:

    parameters: Parameters

    validation_nll: float


def select_parameters(
    codes,
    train_end,
    valid_end
):

    require(
        max(COHERENCE_LENGTHS)
        <= train_end < valid_end <= len(codes),
        "Neispravan validacioni interval."
    )

    # Test podaci se ne koriste.

    validation_codes = codes[
        :valid_end
    ]

    targets = codes[
        train_end:valid_end
    ]

    best_parameters = None
    best_loss = math.inf

    for learning_phase in LEARNING_PHASES:

        evolution = evolve_history(
            codes=validation_codes,
            learning_phase=learning_phase,
            lengths=COHERENCE_LENGTHS,
            start=train_end,
            stop=valid_end,
            include_control=False
        )

        for length in COHERENCE_LENGTHS:

            probabilities = (
                evolution.coherent[length]
            )

            for strength in STRENGTHS:

                loss = evaluate_probabilities(
                    probabilities=probabilities,
                    target_codes=targets,
                    strength=strength,
                    k=K
                )

                parameters = Parameters(
                    learning_phase=learning_phase,
                    coherence=length,
                    strength=strength
                )

                if DETAILS:

                    print(
                        "PARAM",
                        parameters,
                        f"NLL {loss:.8f}"
                    )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = parameters

        del evolution

    require(
        best_parameters is not None,
        "Nije izabran kvantni model."
    )

    return Selection(
        parameters=best_parameters,
        validation_nll=best_loss
    )


# ======================================================================
# ZAJEDNICKA RASPODELA
# ======================================================================

@dataclass
class UnistochasticDistribution:

    factors: np.ndarray

    partition: float

    n: int

    k: int


def build_distribution(
    probabilities,
    strength,
    k
):

    factors = quantum_factors(
        probabilities,
        strength
    )

    partition = transfer_partition(
        factors,
        k
    )

    return UnistochasticDistribution(
        factors=factors,
        partition=partition,
        n=len(factors),
        k=k
    )


def combination_log_mass(
    factors,
    indices
):

    n = len(factors)

    indices = tuple(
        int(x)
        for x in indices
    )

    require(
        len(set(indices)) == len(indices),
        "Duplikati u kombinaciji."
    )

    require(
        all(
            0 <= x < n
            for x in indices
        ),
        "Broj izvan opsega."
    )

    binary = np.zeros(
        n,
        dtype=np.int16
    )

    binary[
        np.asarray(
            indices,
            dtype=np.int64
        )
    ] = 1

    codes = (
        4 * binary
        + 2 * np.roll(binary, -1)
        + np.roll(binary, -2)
    )

    selected = factors[
        np.arange(n),
        codes
    ]

    return float(
        np.log(selected).sum()
    )


def combination_probability(
    distribution,
    indices
):

    require(
        len(indices) == distribution.k,
        "Pogresna kardinalnost kombinacije."
    )

    log_mass = combination_log_mass(
        distribution.factors,
        indices
    )

    probability = math.exp(
        log_mass
        - math.log(
            distribution.partition
        )
    )

    return check_probability(
        probability
    )


# ======================================================================
# NEZAVISNA NORMALIZACIJA
# ======================================================================
#
# Drugi postupak fiksira pocetna dva bita,
# zatim dodaje preostale brojeve redom.
#
# Poslednja dva faktora zatvaraju ciklus.
#
# ======================================================================

def independent_partition(
    factors,
    k
):

    n = len(factors)

    total = 0.0

    for first in (0, 1):

        for second in (0, 1):

            selected = (
                first + second
            )

            if selected > k:
                continue

            table = {
                (
                    selected,
                    first,
                    second
                ): 1.0
            }

            for index in range(
                2,
                n
            ):

                following = {}

                for state, mass in table.items():

                    used, a, b = state

                    for bit in (0, 1):

                        new_used = (
                            used + bit
                        )

                        if new_used > k:
                            continue

                        remaining = (
                            n - index - 1
                        )

                        if new_used + remaining < k:
                            continue

                        local = (
                            4 * a
                            + 2 * b
                            + bit
                        )

                        value = (
                            mass
                            * factors[
                                index - 2,
                                local
                            ]
                        )

                        key = (
                            new_used,
                            b,
                            bit
                        )

                        following[key] = (
                            following.get(
                                key,
                                0.0
                            )
                            + value
                        )

                table = following

            for state, mass in table.items():

                used, a, b = state

                if used != k:
                    continue

                close_first = (
                    4 * a
                    + 2 * b
                    + first
                )

                close_second = (
                    4 * b
                    + 2 * first
                    + second
                )

                total += (
                    mass
                    * factors[
                        n - 2,
                        close_first
                    ]
                    * factors[
                        n - 1,
                        close_second
                    ]
                )

    require(
        math.isfinite(total)
        and total > 0.0,
        "Neispravna nezavisna normalizacija."
    )

    return total


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# Za izracunavanje P(i pripada S) uklanjamo
# lokalne konfiguracije kod kojih je prvi bit
# odgovarajuce trojke jednak nuli.
#
# Ostatak transfera ostaje nepromenjen.
#
# Marginale se koriste samo za proveru.
#
# ======================================================================

def exact_marginals(
    distribution
):

    n = distribution.n

    factors = np.broadcast_to(
        distribution.factors,
        (
            n,
            n,
            DIM
        )
    ).copy()

    indices = np.arange(
        n
    )

    factors[
        indices,
        indices,
        :4
    ] = 0.0

    selected_partition = transfer_partition_batch(
        factors,
        distribution.k
    )

    marginals = (
        selected_partition
        / distribution.partition
    )

    require(
        np.all(np.isfinite(marginals)),
        "Marginalne verovatnoce nisu konacne."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - distribution.k
        ) < 1.0e-7,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Stanje:
#
# - broj izabranih brojeva
# - poslednja dva bita
# - trenutna duzina uzastopnog niza
#
# Pocetna dva bita fiksiraju se odvojeno.
#
# Na kraju se dodaju poslednja dva faktora
# ciklicne kvantne raspodele.
#
# Ogranicenje uzastopnih brojeva vazi za
# prirodan redosled 1..39.
#
# Brojevi 39 i 1 nisu uzastopni u ogranicenju.
#
# ======================================================================

@dataclass(frozen=True)
class Candidate:

    score: float

    indices: tuple


@dataclass
class MAPResult:

    indices: tuple

    log_mass: float

    probability: float

    states_examined: int


def better_candidate(
    candidate,
    current
):

    if current is None:
        return True

    if candidate.score > current.score:
        return True

    if candidate.score == current.score:

        return (
            candidate.indices
            < current.indices
        )

    return False


def exact_global_map(
    distribution,
    max_run
):

    n = distribution.n
    k = distribution.k

    require(
        n >= 3,
        "Nedovoljno clanova ciklicnog grafa."
    )

    require(
        max_run >= 1,
        "Neispravan limit uzastopnih brojeva."
    )

    logarithms = np.log(
        distribution.factors
    )

    best = None

    states_examined = 0

    for first in (0, 1):

        for second in (0, 1):

            used = first + second

            if used > k:
                continue

            initial_indices = tuple(
                index
                for index, bit in enumerate(
                    (first, second)
                )
                if bit
            )

            if second == 0:

                run = 0

            elif first == 1:

                run = 2

            else:

                run = 1

            if run > max_run:
                continue

            current = {
                (
                    used,
                    first,
                    second,
                    run
                ): Candidate(
                    score=0.0,
                    indices=initial_indices
                )
            }

            for index in range(
                2,
                n
            ):

                following = {}

                remaining = (
                    n - index - 1
                )

                for state, candidate in current.items():

                    used, a, b, run = state

                    states_examined += 1

                    for bit in (0, 1):

                        new_used = (
                            used + bit
                        )

                        if new_used > k:
                            continue

                        if new_used + remaining < k:
                            continue

                        new_run = (
                            run + 1
                            if bit
                            else 0
                        )

                        if new_run > max_run:
                            continue

                        local_state = (
                            4 * a
                            + 2 * b
                            + bit
                        )

                        score = (
                            candidate.score
                            + float(
                                logarithms[
                                    index - 2,
                                    local_state
                                ]
                            )
                        )

                        indices = (
                            candidate.indices
                            + (index,)
                            if bit
                            else candidate.indices
                        )

                        updated = Candidate(
                            score=score,
                            indices=indices
                        )

                        key = (
                            new_used,
                            b,
                            bit,
                            new_run
                        )

                        if better_candidate(
                            updated,
                            following.get(key)
                        ):

                            following[key] = (
                                updated
                            )

                current = following

            for state, candidate in current.items():

                used, a, b, run = state

                if used != k:
                    continue

                close_first = (
                    4 * a
                    + 2 * b
                    + first
                )

                close_second = (
                    4 * b
                    + 2 * first
                    + second
                )

                score = (
                    candidate.score
                    + float(
                        logarithms[
                            n - 2,
                            close_first
                        ]
                    )
                    + float(
                        logarithms[
                            n - 1,
                            close_second
                        ]
                    )
                )

                final = Candidate(
                    score=score,
                    indices=candidate.indices
                )

                if better_candidate(
                    final,
                    best
                ):

                    best = final

    require(
        best is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        len(best.indices) == k,
        "MAP nema odgovarajucu kardinalnost."
    )

    require(
        longest_run(best.indices) <= max_run,
        "MAP sadrzi nedozvoljen niz."
    )

    direct = combination_log_mass(
        distribution.factors,
        best.indices
    )

    require(
        abs(
            direct - best.score
        ) < 1.0e-9,
        "MAP nije dosledan direktnom proizvodu faktora."
    )

    probability = combination_probability(
        distribution,
        best.indices
    )

    return MAPResult(
        indices=best.indices,
        log_mass=direct,
        probability=probability,
        states_examined=states_examined
    )


# ======================================================================
# NEZAVISNA MAP PROVERA
# ======================================================================

def reverse_map_verification(
    distribution,
    result,
    max_run
):

    n = distribution.n
    k = distribution.k

    logarithms = np.log(
        distribution.factors
    )

    @lru_cache(maxsize=None)
    def solve(
        index,
        selected,
        a,
        b,
        run,
        first,
        second
    ):

        if selected > k:

            return -math.inf

        if selected + n - index < k:

            return -math.inf

        if index == n:

            if selected != k:
                return -math.inf

            close_first = (
                4 * a
                + 2 * b
                + first
            )

            close_second = (
                4 * b
                + 2 * first
                + second
            )

            return float(
                logarithms[n - 2, close_first]
                + logarithms[n - 1, close_second]
            )

        excluded = (
            float(
                logarithms[
                    index - 2,
                    4 * a + 2 * b
                ]
            )
            +
            solve(
                index + 1,
                selected,
                b,
                0,
                0,
                first,
                second
            )
        )

        included = -math.inf

        if run < max_run and selected < k:

            included = (
                float(
                    logarithms[
                        index - 2,
                        4 * a + 2 * b + 1
                    ]
                )
                +
                solve(
                    index + 1,
                    selected + 1,
                    b,
                    1,
                    run + 1,
                    first,
                    second
                )
            )

        return max(
            excluded,
            included
        )

    optimum = -math.inf

    for first in (0, 1):

        for second in (0, 1):

            run = (
                0
                if second == 0
                else 1 + first
            )

            if run > max_run:
                continue

            value = solve(
                2,
                first + second,
                first,
                second,
                run,
                first,
                second
            )

            optimum = max(
                optimum,
                value
            )

    require(
        abs(
            optimum - result.log_mass
        ) < 1.0e-9,
        "Nezavisna MAP rekurzija nije dosledna."
    )

    solve.cache_clear()


# ======================================================================
# PROVERA QISKIT UCENJA
# ======================================================================

def check_adaptive_learning():

    phase = 0.16

    memory = AdaptiveUnitaryMemory(
        1,
        phase
    )

    source = 3
    target = 5

    original = memory.bank[0].copy()

    source_oracle = phase_oracle(
        source,
        phase
    )

    target_oracle = phase_oracle(
        target,
        phase
    )

    expected = (
        original
        @ source_oracle
        @ original.conj().T
        @ target_oracle
        @ original
    )

    memory.update(
        np.asarray([source]),
        np.asarray([target])
    )

    actual = memory.bank[0]

    require(
        np.allclose(
            actual,
            expected,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Adaptivna amplifikacija nije dosledna Qiskit operatorima."
    )

    before = float(
        abs(original[target, source]) ** 2
    )

    after = float(
        abs(actual[target, source]) ** 2
    )

    require(
        after > before,
        "Kvantna amplifikacija nije povecala poznati prelaz."
    )

    check_unitary_bank(
        memory.bank
    )

    check_unistochastic(
        np.abs(memory.bank) ** 2
    )


# ======================================================================
# PROVERA KOHERENTNE EVOLUCIJE
# ======================================================================

def check_coherent_dynamics():

    operator = initial_quantum_operator()

    bank = operator[None, :, :]

    operators = (
        bank,
        bank,
        bank
    )

    source = np.asarray(
        [2],
        dtype=np.int16
    )

    coherent = transition_amplitudes(
        operators,
        source,
        coherent=True
    )[0]

    incoherent = transition_amplitudes(
        operators,
        source,
        coherent=False
    )[0]

    # Direktna Qiskit simulacija tri koraka.

    circuit = QuantumCircuit(
        QUBITS
    )

    circuit.x(1)

    for _ in range(3):

        circuit.unitary(
            operator,
            [0, 1, 2]
        )

    state = Statevector.from_instruction(
        circuit
    )

    expected = (
        np.abs(state.data) ** 2
    )

    require(
        np.allclose(
            coherent,
            expected,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Visekoracne amplitude nisu dosledne Qiskit kolu."
    )

    require(
        np.linalg.norm(
            coherent - incoherent
        ) > 1.0e-8,
        "Kontrolni primer ne razlikuje koherentnu dinamiku."
    )

    combined = (
        operator
        @ operator
        @ operator
    )

    check_unistochastic(
        np.abs(combined) ** 2
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
        ],
        dtype=np.int16
    )


def check_chronology():

    draws = internal_draws()

    incidence = incidence_matrix(
        draws,
        11
    )

    codes = local_codes(
        incidence
    )

    complete = evolve_history(
        codes=codes,
        learning_phase=0.16,
        lengths=(2, 3),
        start=4,
        stop=len(codes) + 1,
        include_control=True
    )

    for t in (
        4,
        6,
        8,
        10
    ):

        partial = evolve_history(
            codes=codes[:t],
            learning_phase=0.16,
            lengths=(2, 3),
            start=t,
            stop=t + 1,
            include_control=True
        )

        for length in (2, 3):

            require(
                np.allclose(
                    complete.coherent[length][t - 4],
                    partial.coherent[length][0],
                    atol=TOL,
                    rtol=0.0
                ),
                "Buduci podaci menjaju koherentnu predikciju."
            )

            require(
                np.allclose(
                    complete.incoherent[length][t - 4],
                    partial.incoherent[length][0],
                    atol=TOL,
                    rtol=0.0
                ),
                "Buduci podaci menjaju kontrolnu predikciju."
            )


# ======================================================================
# MALI PROBLEM
# ======================================================================

def check_small_problem():

    draws = internal_draws()

    n = 11
    k = 7

    incidence = incidence_matrix(
        draws,
        n
    )

    codes = local_codes(
        incidence
    )

    count = len(codes)

    evolution = evolve_history(
        codes=codes,
        learning_phase=0.16,
        lengths=(3,),
        start=count,
        stop=count + 1
    )

    distribution = build_distribution(
        probabilities=evolution.coherent[3][0],
        strength=0.12,
        k=k
    )

    independent = independent_partition(
        distribution.factors,
        k
    )

    require(
        math.isclose(
            independent,
            distribution.partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9
        ),
        "Nezavisna ciklicna normalizacija nije prosla."
    )

    result = exact_global_map(
        distribution,
        MAX_RUN
    )

    reverse_map_verification(
        distribution,
        result,
        MAX_RUN
    )

    brute_mass = 0.0

    brute_best = -math.inf

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for indices in combinations(
        range(n),
        k
    ):

        probability = combination_probability(
            distribution,
            indices
        )

        brute_mass += probability

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += probability

        if longest_run(indices) <= MAX_RUN:

            brute_best = max(
                brute_best,
                probability
            )

    require(
        abs(
            brute_mass - 1.0
        ) < 1.0e-9,
        "Mala raspodela nije normalizovana."
    )

    require(
        math.isclose(
            brute_best,
            result.probability,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12
        ),
        "MAP nije pronasao pravi maksimum."
    )

    marginals = exact_marginals(
        distribution
    )

    require(
        np.allclose(
            marginals,
            brute_marginals,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Marginalne verovatnoce nisu dosledne."
    )


# ======================================================================
# GLOBALNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj kombinacija za 7/39."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        DIM == 8,
        "Neispravna dimenzija lokalnog operatora."
    )

    require(
        min(COHERENCE_LENGTHS) >= 2,
        "Potrebna je visekoracna koherencija."
    )

    for phase in LEARNING_PHASES:

        require(
            0.0 < phase < math.pi / 3.0,
            "Neispravan ugao amplifikacije."
        )

        phase_oracle_table(
            phase
        )

    for strength in STRENGTHS:

        require(
            0.0 < strength < 1.0,
            "Neispravna jacina faktora."
        )

    # Svi faktori jednaki jedan daju tacan
    # kombinatorni broj putanja.
    #
    # Ovo je iskljucivo kontrolna provera.

    ones = np.ones(
        (N, DIM),
        dtype=np.float64
    )

    count = transfer_partition(
        ones,
        K
    )

    require(
        abs(
            count - TOTAL
        ) < 1.0e-7,
        "Transfer ne obuhvata sve sedmorke."
    )

    check_adaptive_learning()

    check_coherent_dynamics()

    check_chronology()

    check_small_problem()


# ======================================================================
# REZULTAT
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float

    test_nll: float

    control_nll: float

    numbers: tuple

    probability: float

    parameters: Parameters

    distribution: UnistochasticDistribution

    marginals: np.ndarray

    transitions: int

    states_examined: int

    interference_distance: float


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    incidence = incidence_matrix(
        draws,
        N
    )

    codes = local_codes(
        incidence
    )

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        max(COHERENCE_LENGTHS)
        <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # --------------------------------------------------------------

    selection = select_parameters(
        codes=codes,
        train_end=train_end,
        valid_end=valid_end
    )

    parameters = selection.parameters

    length = parameters.coherence

    # --------------------------------------------------------------
    # 2. CELА ISTORIJSKA EVOLUCIJA
    # --------------------------------------------------------------

    evolution = evolve_history(
        codes=codes,
        learning_phase=parameters.learning_phase,
        lengths=(length,),
        start=train_end,
        stop=count + 1,
        include_control=True
    )

    require(
        evolution.transitions == count - 1,
        "Nisu ukljuceni svi istorijski prelazi."
    )

    coherent = evolution.coherent[
        length
    ]

    incoherent = evolution.incoherent[
        length
    ]

    validation_size = (
        valid_end - train_end
    )

    # --------------------------------------------------------------
    # 3. PONOVLJENA VALIDACIONA PROVERA
    # --------------------------------------------------------------

    repeated_validation = evaluate_probabilities(
        probabilities=coherent[
            :validation_size
        ],
        target_codes=codes[
            train_end:valid_end
        ],
        strength=parameters.strength,
        k=K
    )

    require(
        abs(
            repeated_validation
            - selection.validation_nll
        ) < 1.0e-9,
        "Ponovljena validacija nije dosledna."
    )

    # --------------------------------------------------------------
    # 4. NEZAVISNI HRONOLOSKI TEST
    # --------------------------------------------------------------

    test_targets = codes[
        valid_end:count
    ]

    test_nll = evaluate_probabilities(
        probabilities=coherent[
            validation_size:-1
        ],
        target_codes=test_targets,
        strength=parameters.strength,
        k=K
    )

    # --------------------------------------------------------------
    # 5. KONTROLNI TEST BEZ KOHERENCIJE
    # --------------------------------------------------------------
    #
    # Isti nauceni operatori.
    # Ista duzina evolucije.
    # Ista jacina faktora.
    #
    # Jedina promena je uklanjanje faznih
    # informacija nakon svakog koraka.
    #
    # Kontrolni test ne bira NEXT model.
    # --------------------------------------------------------------

    control_nll = evaluate_probabilities(
        probabilities=incoherent[
            validation_size:-1
        ],
        target_codes=test_targets,
        strength=parameters.strength,
        k=K
    )

    # --------------------------------------------------------------
    # 6. NEXT KOHERENTNA RASPODELA
    # --------------------------------------------------------------

    next_probabilities = coherent[
        -1
    ]

    control_probabilities = incoherent[
        -1
    ]

    interference_distance = float(
        np.linalg.norm(
            next_probabilities
            - control_probabilities
        )
    )

    require(
        math.isfinite(interference_distance),
        "Neispravna mera interferencije."
    )

    distribution = build_distribution(
        probabilities=next_probabilities,
        strength=parameters.strength,
        k=K
    )

    # --------------------------------------------------------------
    # 7. NEZAVISNA NORMALIZACIJA
    # --------------------------------------------------------------

    alternative_partition = independent_partition(
        distribution.factors,
        K
    )

    require(
        math.isclose(
            distribution.partition,
            alternative_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8
        ),
        "Dve normalizacije se razlikuju."
    )

    marginals = exact_marginals(
        distribution
    )

    # --------------------------------------------------------------
    # 8. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        distribution,
        MAX_RUN
    )

    reverse_map_verification(
        distribution,
        result,
        MAX_RUN
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT sadrzi vise od cetiri uzastopna broja."
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.validation_nll,
        test_nll=test_nll,
        control_nll=control_nll,
        numbers=numbers,
        probability=result.probability,
        parameters=parameters,
        distribution=distribution,
        marginals=marginals,
        transitions=evolution.transitions,
        states_examined=result.states_examined,
        interference_distance=interference_distance
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        factor_difference = float(
            np.max(
                np.abs(
                    first.distribution.factors
                    - second.distribution.factors
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif factor_difference < 1.0e-11:

            print(
                "Kvantni faktori su numericki isti."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razliciti kvantni faktori daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina | {marginal_difference:.12e}"
            )

            print(
                f"Razlika faktora | {factor_difference:.12e}"
            )

            print(
                f"Razlika MAP P   | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)

    print("Quantum Unistochastic Dynamics V1")

    print("39 Adaptive Unitary Operators | Qiskit 3 Qubits")

    print("Coherent Evolution | Quantum Amplitude Amplification")

    print("Exact Cyclic Distribution | Exact Global MAP")

    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"KOHERENCIJA| {result.parameters.coherence} kola"
    )

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"KONTROLA   | NLL {result.control_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        improvement = (
            result.control_nll
            - result.test_nll
        )

        print(
            f"DELTA NLL  | {improvement:+.8f}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"TRANZICIJE | {result.transitions}"
        )

        print(
            f"INTERFER.  | {result.interference_distance:.12f}"
        )

        print(
            f"MAP STANJA | {result.states_examined}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Unistochastic Dynamics V1
39 Adaptive Unitary Operators | Qiskit 3 Qubits
Coherent Evolution | Quantum Amplitude Amplification
Exact Cyclic Distribution | Exact Global MAP
==================================================================

loto7_4744_k103.csv
KOHERENCIJA| 2 kola
VALIDACIJA | NLL 16.85171459
TEST       | NLL 16.85780335
KONTROLA   | NLL 16.84332099
NEXT       | 01 06 07 08 09 15 34

loto7_4744_k103_loto_2994.csv
KOHERENCIJA| 3 kola
VALIDACIJA | NLL 16.80178858
TEST       | NLL 16.92058180
KONTROLA   | NLL 16.88826085
NEXT       | 10 11 12 17 24 29 31

loto7_4744_k103_loto_plus_1750.csv
KOHERENCIJA| 2 kola
VALIDACIJA | NLL 16.63610325
TEST       | NLL 16.72412643
KONTROLA   | NLL 16.72512680
NEXT       | 10 11 13 15 20 28 37

==================================================================
"""



"""
Unistohastička dinamika sa očuvanjem kvantne memorije između prelaza.
\[
P_{ij}=|U_{ij}|^2
\]
Posebno je interesantno što u opštem slučaju važi:
\[
|U_2U_1|^2\neq |U_2|^2|U_1|^2
\]

Za NEXT:
- Adaptivno učenje unitarnih operatora.
- Očuvanje kompleksnih amplituda kroz istorijska kola.
- Interferenciju višekoračnih prelaza.
- Hronološki izbor trajanja kvantne koherencije.
- Zajedničku raspodelu sedmorki i Exact Global MAP.
Razlika u odnosu na Markov Chains model je očuvanje faznih informacija između istorijskih prelaza.

Trajanje koherencije bira se na validaciji, a Qiskit amplitude direktno određuju NEXT.


- Qiskit 3 kubita po lokalnom kvantnom operatoru.
- 39 adaptivnih unitarnih operatora.
- Kvantno učenje preko generalizovane amplifikacije amplituda.
- Koherentna evolucija kroz 2, 3, 5 i 8 kola.
- Hronološki izbor trajanja koherencije.
- Exact Joint Distribution i Exact Global MAP.
- Kontrolno poređenje koherentne i nekoherentne dinamike.

Bez klasičnog ML regresora.


- TEST koristi očuvane kompleksne amplitude kroz više kola.
- KONTROLA koristi iste naučene operatore uz uklanjanje faza nakon svakog koraka.
- Niži NLL označava bolji rezultat na posmatranom testu.

Qiskit formira unitarne operatore i fazne orakle koji neposredno učestvuju u učenju i predikciji. 
NumPy ubrzava njihovu lokalnu simulaciju.

Ugrađene su provere unitarnosti, amplifikacije, hronologije, normalizacije i globalnog maksimuma. 


Stabilizovati unitarnost operatora posle svakog adaptivnog ažuriranja.
Originalna kvantna dinamika uz numeričku stabilizaciju.
"""
