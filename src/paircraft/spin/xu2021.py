"""Xu et al. 2021 three-nitrogen isotropic spin-dynamics reconstruction."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from math import isclose, isfinite
from typing import Final, cast

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres

_MODEL_ID: Final = "xu-2021-figure-4-three-nitrogen-random-fields-v1"
_HILBERT_DIMS: Final = (2, 2, 3, 3, 3)
_HILBERT_DIM: Final = 108
_NUCLEAR_DIM: Final = 27
_LIOUVILLE_DIM: Final = _HILBERT_DIM**2
_GAMMA_RAD_PER_SECOND_TESLA: Final = 1.76086e11
_RELAXATION_RATE_PER_SECOND: Final = 1.0e6
_HYPERFINE_FIELDS_TESLA: Final = (0.5233e-3, 0.18868e-3, 0.321532e-3)
_SOURCE_CODE_SHA256: Final = "65ee951fbd85cafddfb5d4f2c47aedaa537f777af9334c7882d224f7136ddd96"
_SUPPLEMENT_SHA256: Final = "d03035856d4e036bebe693232936bdc83d4bb218e475f414156ca9678734257f"
_CLAIM_BOUNDARY: Final = (
    "Deterministic reconstruction of the deposited Xu 2021 Figure 4 Mathematica model. It is a "
    "three-isotropic-nitrogen, zero-exchange, zero-dipolar, random-fields-relaxation model of a "
    "singlet-born FAD radical anion/TrpH radical cation pair. It is not fitted to Cry4 sequence, "
    "not a mutation model, and not experimental calibration."
)

ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Xu2021Figure4Specification:
    """Exact fixed physical inputs transcribed from the supplement and deposited code."""

    electron_gyromagnetic_ratio_rad_per_second_tesla: float = _GAMMA_RAD_PER_SECOND_TESLA
    relaxation_rate_per_second: float = _RELAXATION_RATE_PER_SECOND
    hyperfine_fields_tesla: tuple[float, float, float] = _HYPERFINE_FIELDS_TESLA
    hyperfine_assignments: tuple[str, str, str] = (
        "FAD radical anion N5",
        "FAD radical anion N10",
        "TrpH radical cation N1",
    )
    nuclear_spin_quantum_numbers: tuple[float, float, float] = (1.0, 1.0, 1.0)
    initial_electronic_state: str = "pure_singlet"
    initial_nuclear_state: str = "unpolarized_identity_over_27"
    source_code_sha256: str = _SOURCE_CODE_SHA256
    supplement_sha256: str = _SUPPLEMENT_SHA256
    model_id: str = _MODEL_ID
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if (
            self.electron_gyromagnetic_ratio_rad_per_second_tesla != _GAMMA_RAD_PER_SECOND_TESLA
            or self.relaxation_rate_per_second != _RELAXATION_RATE_PER_SECOND
            or self.hyperfine_fields_tesla != _HYPERFINE_FIELDS_TESLA
            or self.nuclear_spin_quantum_numbers != (1.0, 1.0, 1.0)
            or self.initial_electronic_state != "pure_singlet"
            or self.initial_nuclear_state != "unpolarized_identity_over_27"
            or self.source_code_sha256 != _SOURCE_CODE_SHA256
            or self.supplement_sha256 != _SUPPLEMENT_SHA256
            or self.model_id != _MODEL_ID
            or self.claim_boundary != _CLAIM_BOUNDARY
        ):
            raise ValueError("Xu 2021 Figure 4 specification is fixed to the deposited model")

    @property
    def specification_sha256(self) -> str:
        """Return the canonical identity of fixed values, assumptions, and source artifacts."""

        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class Xu2021ReactionYield:
    """One forward and singlet-recombination yield with numerical diagnostics."""

    field_tesla: float
    back_recombination_rate_per_second: float
    forward_rate_per_second: float
    forward_yield: float
    singlet_recombination_yield: float
    relative_residual: float
    iterations: int
    requested_relative_tolerance: float
    restart: int
    maximum_restart_cycles: int
    specification: Xu2021Figure4Specification
    model_id: str = _MODEL_ID
    solver: str = "scipy.sparse.linalg.gmres"
    solver_version: str = scipy.__version__
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if not isfinite(self.field_tesla) or self.field_tesla < 0:
            raise ValueError("ideal magnetic flux density B must be finite and nonnegative")
        if any(
            not isfinite(rate) or rate <= 0
            for rate in (
                self.back_recombination_rate_per_second,
                self.forward_rate_per_second,
            )
        ):
            raise ValueError("Xu reaction rates must be finite and strictly positive")
        if any(
            not isfinite(value) or not 0 <= value <= 1
            for value in (self.forward_yield, self.singlet_recombination_yield)
        ):
            raise ValueError("Xu reaction yields must be finite and lie in [0, 1]")
        if not isclose(self.total_yield, 1.0, rel_tol=0.0, abs_tol=1e-7):
            raise ValueError("Xu reaction channels must conserve total probability")
        if (
            not isfinite(self.relative_residual)
            or self.relative_residual < 0
            or not 0 < self.requested_relative_tolerance < 1
            or self.relative_residual > self.requested_relative_tolerance
            or self.iterations <= 0
        ):
            raise ValueError("Xu solver diagnostics are invalid")
        if self.model_id != _MODEL_ID or self.claim_boundary != _CLAIM_BOUNDARY:
            raise ValueError("Xu result model identity and claim boundary are fixed")
        if self.model_id != self.specification.model_id:
            raise ValueError("Xu result model identity contradicts its specification")
        if self.restart <= 0 or self.maximum_restart_cycles <= 0:
            raise ValueError("Xu result solver limits must be strictly positive")

    @property
    def total_yield(self) -> float:
        """Return the probability reaching either declared reaction channel."""

        return self.forward_yield + self.singlet_recombination_yield


def _spin_operators(spin: float) -> tuple[ComplexArray, ...]:
    dimension = round(2 * spin + 1)
    magnetic_quantum_numbers = np.arange(spin, -spin - 1, -1, dtype=float)
    z = np.diag(magnetic_quantum_numbers).astype(np.complex128)
    raising = np.zeros((dimension, dimension), dtype=np.complex128)
    for column in range(1, dimension):
        value = magnetic_quantum_numbers[column]
        raising[column - 1, column] = np.sqrt(spin * (spin + 1) - value * (value + 1))
    lowering = raising.T.conj()
    return (raising + lowering) / 2, (raising - lowering) / (2j), z


def _embed(operator: ComplexArray, position: int) -> sparse.csr_matrix:
    result = sparse.csr_matrix([[1.0 + 0j]])
    for index, dimension in enumerate(_HILBERT_DIMS):
        factor = (
            sparse.csr_matrix(operator)
            if index == position
            else sparse.eye(dimension, format="csr", dtype=np.complex128)
        )
        result = sparse.kron(result, factor, format="csr")
    return result


def _operators() -> tuple[
    tuple[tuple[sparse.csr_matrix, ...], tuple[sparse.csr_matrix, ...]],
    tuple[tuple[sparse.csr_matrix, ...], ...],
    ComplexArray,
]:
    half = _spin_operators(0.5)
    one = _spin_operators(1.0)
    electrons = (
        tuple(_embed(operator, 0) for operator in half),
        tuple(_embed(operator, 1) for operator in half),
    )
    nuclei = tuple(tuple(_embed(operator, position) for operator in one) for position in (2, 3, 4))
    up = np.array((1.0, 0.0), dtype=np.complex128)
    down = np.array((0.0, 1.0), dtype=np.complex128)
    singlet = (np.kron(up, down) - np.kron(down, up)) / np.sqrt(2)
    electronic_projector = sparse.csr_matrix(np.outer(singlet, singlet.conj()))
    projector = sparse.kron(
        electronic_projector,
        sparse.eye(_NUCLEAR_DIM, format="csr", dtype=np.complex128),
        format="csr",
    ).toarray()
    return electrons, nuclei, projector


_ELECTRONS, _NUCLEI, _SINGLET = _operators()


@lru_cache(maxsize=16)
def _prepared_field(
    field_tesla: float,
) -> tuple[RealArray, ComplexArray, tuple[ComplexArray, ...]]:
    hamiltonian: sparse.csr_matrix = sparse.csr_matrix(
        (_HILBERT_DIM, _HILBERT_DIM), dtype=np.complex128
    )
    radical_indices = (0, 0, 1)
    for field, nucleus, radical_index in zip(
        _HYPERFINE_FIELDS_TESLA,
        _NUCLEI,
        radical_indices,
        strict=True,
    ):
        for electron_operator, nuclear_operator in zip(
            _ELECTRONS[radical_index], nucleus, strict=True
        ):
            hamiltonian = hamiltonian + (
                _GAMMA_RAD_PER_SECOND_TESLA * field * (electron_operator @ nuclear_operator)
            )
    hamiltonian = hamiltonian + _GAMMA_RAD_PER_SECOND_TESLA * field_tesla * (
        _ELECTRONS[0][2] + _ELECTRONS[1][2]
    )
    energies, eigenvectors = np.linalg.eigh(hamiltonian.toarray())
    inverse = eigenvectors.conj().T
    singlet = inverse @ _SINGLET @ eigenvectors
    relaxation_spins = tuple(
        inverse @ operator.toarray() @ eigenvectors
        for radical in _ELECTRONS
        for operator in radical
    )
    return energies, singlet, relaxation_spins


def _density_derivative(
    density: ComplexArray,
    energies: RealArray,
    singlet: ComplexArray,
    relaxation_spins: tuple[ComplexArray, ...],
    back: float,
    forward: float,
) -> ComplexArray:
    density = np.asarray(density, dtype=np.complex128)
    derivative = (
        -1j * (energies[:, None] - energies[None, :]) * density
        - forward * density
        - 0.5 * back * (singlet @ density + density @ singlet)
    )
    relaxation = 1.5 * density
    for operator in relaxation_spins:
        relaxation -= operator @ density @ operator
    derivative -= _RELAXATION_RATE_PER_SECOND * relaxation
    return np.asarray(derivative)


def solve_xu2021_reaction_yield(
    field_tesla: float,
    back_recombination_rate_per_second: float,
    forward_rate_per_second: float,
    *,
    relative_tolerance: float = 1e-8,
    restart: int = 100,
    maximum_restart_cycles: int = 50,
) -> Xu2021ReactionYield:
    """Solve the deposited Figure 4 master equation at one ideal scalar B magnitude."""

    if not isfinite(field_tesla) or field_tesla < 0:
        raise ValueError("ideal magnetic flux density B must be finite and nonnegative")
    rates = (back_recombination_rate_per_second, forward_rate_per_second)
    if any(not isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Xu reaction rates must be finite and strictly positive")
    if not isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
        raise ValueError("relative tolerance must be finite and lie in (0, 1)")
    if restart <= 0 or maximum_restart_cycles <= 0:
        raise ValueError("GMRES iteration limits must be strictly positive")

    energies, singlet, relaxation_spins = _prepared_field(field_tesla)
    initial_density = singlet / _NUCLEAR_DIM
    back = back_recombination_rate_per_second
    forward = forward_rate_per_second

    def apply(vector: ComplexArray) -> ComplexArray:
        density = vector.reshape((_HILBERT_DIM, _HILBERT_DIM), order="F")
        derivative = _density_derivative(
            density,
            energies,
            singlet,
            relaxation_spins,
            back,
            forward,
        )
        return derivative.reshape(-1, order="F")

    singlet_diagonal = np.diag(singlet).real
    diagonal = (
        -1j * (energies[:, None] - energies[None, :])
        - forward
        - 0.5 * back * (singlet_diagonal[:, None] + singlet_diagonal[None, :])
        - 0.5 * _RELAXATION_RATE_PER_SECOND
    ).reshape(-1, order="F")
    operator = LinearOperator((_LIOUVILLE_DIM, _LIOUVILLE_DIM), matvec=apply, dtype=np.complex128)
    preconditioner = LinearOperator(
        (_LIOUVILLE_DIM, _LIOUVILLE_DIM),
        matvec=lambda vector: vector / diagonal,
        dtype=np.complex128,
    )
    right_hand_side = -initial_density.reshape(-1, order="F")
    residual_history: list[float] = []
    gmres_complex = cast(Callable[..., tuple[ComplexArray, int]], gmres)
    integrated_vector, info = gmres_complex(
        operator,
        right_hand_side,
        M=preconditioner,
        rtol=relative_tolerance,
        atol=0.0,
        restart=restart,
        maxiter=maximum_restart_cycles,
        callback=lambda residual: residual_history.append(float(residual)),
        callback_type="pr_norm",
    )
    if info != 0 or not residual_history:
        raise ArithmeticError(f"Xu 2021 GMRES failed to converge; scipy info={info}")
    true_residual = float(
        np.linalg.norm(apply(integrated_vector) - right_hand_side) / np.linalg.norm(right_hand_side)
    )
    if not isfinite(true_residual) or true_residual > relative_tolerance:
        raise ArithmeticError("Xu 2021 GMRES true residual exceeds the requested tolerance")
    integrated = integrated_vector.reshape((_HILBERT_DIM, _HILBERT_DIM), order="F")
    specification = Xu2021Figure4Specification()
    return Xu2021ReactionYield(
        field_tesla=field_tesla,
        back_recombination_rate_per_second=back,
        forward_rate_per_second=forward,
        forward_yield=float((forward * np.trace(integrated)).real),
        singlet_recombination_yield=float((back * np.trace(singlet @ integrated)).real),
        relative_residual=true_residual,
        iterations=len(residual_history),
        requested_relative_tolerance=relative_tolerance,
        restart=restart,
        maximum_restart_cycles=maximum_restart_cycles,
        specification=specification,
    )


def xu2021_absolute_magnetic_field_effect(
    field_tesla: float,
    back_recombination_rate_per_second: float,
    forward_rate_per_second: float,
    *,
    relative_tolerance: float = 1e-8,
) -> tuple[float, Xu2021ReactionYield, Xu2021ReactionYield]:
    """Return Φ_forward(B)-Φ_forward(0) and both provenance-bearing solves."""

    target = solve_xu2021_reaction_yield(
        field_tesla,
        back_recombination_rate_per_second,
        forward_rate_per_second,
        relative_tolerance=relative_tolerance,
    )
    reference = solve_xu2021_reaction_yield(
        0.0,
        back_recombination_rate_per_second,
        forward_rate_per_second,
        relative_tolerance=relative_tolerance,
    )
    return target.forward_yield - reference.forward_yield, target, reference
