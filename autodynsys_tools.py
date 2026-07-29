"""Symbolic tools for autonomous dynamical systems.

The functions in this module deliberately preserve SymPy sets, conditions, and
unknown proof states. Symbolic uncertainty is an explicit part of the result
rather than an exception to be hidden or converted to a string.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import sympy as sp


ProofStatus = bool | None


class AutodynsysError(ValueError):
    """Base class for invalid or unsupported symbolic systems."""


class NonConservativeFieldError(AutodynsysError):
    """Raised when a vector field cannot be a gradient on the given domain."""

    def __init__(self, residual: sp.MatrixBase):
        super().__init__(
            "The vector field is not conservative: its Jacobian is not "
            "symmetric."
        )
        self.residual = sp.ImmutableMatrix(residual)


@dataclass(frozen=True)
class ConservativeCheck:
    """Result of checking the mixed-partial conditions for a vector field."""
    jacobian: sp.ImmutableMatrix
    residual: sp.ImmutableMatrix
    status: ProofStatus


@dataclass(frozen=True)
class PotentialResult:
    """A reconstructed scalar potential and its verification data."""
    potential: sp.Expr
    gradient: sp.ImmutableMatrix
    residual: sp.ImmutableMatrix
    verified: ProofStatus


def _state_tuple(state: Sequence[sp.Symbol]) -> tuple[sp.Symbol, ...]:
    variables = tuple(state)
    if not variables:
        raise AutodynsysError("At least one state variable is required.")
    if len(set(variables)) != len(variables):
        raise AutodynsysError("State variables must be unique.")
    if not all(isinstance(variable, sp.Symbol) for variable in variables):
        raise TypeError("Finite-dimensional state variables must be Symbols.")
    return variables


def _column(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    size: int | None = None,
) -> sp.ImmutableMatrix:
    vector = sp.ImmutableMatrix(field)
    if vector.rows == 1 and vector.cols != 1:
        vector = vector.T
    if vector.cols != 1:
        raise AutodynsysError("A vector field must be a row or column vector.")
    if size is not None and vector.rows != size:
        raise AutodynsysError(
            f"Vector field has dimension {vector.rows}, expected {size}."
        )
    return vector


def _zero_status(expr: sp.Expr) -> ProofStatus:
    simplified = sp.simplify(expr)
    if simplified == 0 or simplified.is_zero is True:
        return True
    if simplified.is_zero is False:
        return False
    return None


def _all_status(statuses: Sequence[ProofStatus]) -> ProofStatus:
    if any(status is False for status in statuses):
        return False
    if all(status is True for status in statuses):
        return True
    return None


def gradient_dynamics(
    energy: sp.Expr,
    state: Sequence[sp.Symbol],
    *,
    descent: bool = True,
    simplify: bool = True,
) -> sp.ImmutableMatrix:
    """
    Return the gradient flow ``-grad(energy)`` or ``grad(energy)``.

    This computes the classical, branchwise derivative of nonsmooth SymPy
    expressions. Set-valued generalized gradients are intentionally not
    inferred at Piecewise, Abs, Min, or Max boundaries.
    """
    variables = _state_tuple(state)
    gradient = sp.ImmutableMatrix([sp.diff(energy, x) for x in variables])
    if simplify:
        gradient = gradient.applyfunc(sp.simplify)
    return -gradient if descent else gradient


def verify_conservative(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
) -> ConservativeCheck:
    """Check the arbitrary-dimensional mixed-partial conditions."""
    variables = _state_tuple(state)
    vector = _column(field, len(variables))
    jacobian = sp.ImmutableMatrix(vector.jacobian(variables))
    residual = sp.ImmutableMatrix(
        (jacobian - jacobian.T).applyfunc(sp.simplify)
    )
    status = _all_status([_zero_status(entry) for entry in residual])
    return ConservativeCheck(jacobian, residual, status)


def potential_from_gradient(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    verify: bool = True,
    simplify: bool = True,
) -> PotentialResult:
    """
    Reconstruct ``V`` such that ``grad(V) == field``.

    The coordinate-by-coordinate construction retains arbitrary parameters
    that are not listed in ``state``. A provably non-conservative field raises
    :class:`NonConservativeFieldError` while undecidable residuals are returned
    with ``verified=None``.
    """
    variables = _state_tuple(state)
    vector = _column(field, len(variables))
    conservative = verify_conservative(vector, variables)
    if verify and conservative.status is False:
        raise NonConservativeFieldError(conservative.residual)

    potential = sp.S.Zero
    for index, (variable, component) in enumerate(zip(variables, vector)):
        remainder = component - sp.diff(potential, variable)
        if simplify:
            remainder = sp.simplify(remainder)

        prior_dependencies = [
            _zero_status(sp.diff(remainder, prior))
            for prior in variables[:index]
        ]
        if any(status is False for status in prior_dependencies):
            raise NonConservativeFieldError(conservative.residual)

        potential += sp.integrate(remainder, variable)
        if simplify:
            potential = sp.simplify(potential)

    gradient = gradient_dynamics(
        potential, variables, descent=False, simplify=simplify
    )
    residual = sp.ImmutableMatrix(
        [
            sp.simplify(component - derivative)
            for component, derivative in zip(vector, gradient)
        ]
    )
    verified = _all_status([_zero_status(entry) for entry in residual])
    if verify and verified is False:
        raise NonConservativeFieldError(conservative.residual)
    return PotentialResult(potential, gradient, residual, verified)
