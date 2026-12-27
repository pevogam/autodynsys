"""Symbolic tools for autonomous dynamical systems.

The functions in this module deliberately preserve SymPy sets, conditions, and
unknown proof states. Symbolic uncertainty is an explicit part of the result
rather than an exception to be hidden or converted to a string.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal, Mapping, Sequence

import sympy as sp


ProofStatus = bool | None
EnergyBlocks = Sequence[Sequence[sp.Symbol]]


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


@dataclass(frozen=True)
class MultiEnergyResult:
    """Player energies, reconstructed field and residual (input minus field)."""
    energies: sp.ImmutableMatrix
    field: sp.ImmutableMatrix
    residual: sp.ImmutableMatrix
    verified: ProofStatus


@dataclass(frozen=True)
class SharedEnergyResult(PotentialResult):
    """A shared potential candidate with offsets E_i - potential."""
    offsets: sp.ImmutableMatrix


@dataclass(frozen=True)
class EquilibriumResult:
    """Symbolic solution set of ``field == 0``."""
    equations: tuple[sp.Expr, ...]
    variables: tuple[sp.Symbol, ...]
    solutions: sp.Set
    status: Literal["solved", "conditional"]


@dataclass(frozen=True)
class ConditionalEquilibrium:
    """An equilibrium that exists only when ``condition`` is satisfied."""
    point: tuple[sp.Expr, ...]
    condition: sp.Basic


@dataclass(frozen=True)
class RegionEquilibria:
    """Equilibria of one mutually exclusive region of a piecewise field."""
    condition: sp.Basic
    field: sp.ImmutableMatrix
    solutions: sp.Set
    conditional_solutions: tuple[ConditionalEquilibrium, ...]
    status: Literal["solved", "conditional", "unsolved", "infeasible"]


@dataclass(frozen=True)
class StabilityResult:
    """Local symbolic stability classification."""
    classification: Literal[
        "asymptotically_stable",
        "stable_candidate",
        "unstable",
        "saddle",
        "inconclusive",
    ]
    matrix: sp.ImmutableMatrix
    eigenvalues: Mapping[sp.Expr, int]
    reason: str


@dataclass(frozen=True)
class LyapunovResult:
    """Quantities and proof states for a Lyapunov-function candidate."""
    value_at_equilibrium: sp.Expr
    relative_energy: sp.Expr
    gradient_at_equilibrium: sp.ImmutableMatrix
    orbital_derivative: sp.Expr
    positive_definite: ProofStatus
    nonincreasing: ProofStatus
    positivity_condition: sp.Basic
    decay_condition: sp.Basic


def _state_tuple(state: Sequence[sp.Symbol]) -> tuple[sp.Symbol, ...]:
    variables = tuple(state)
    if not variables:
        raise AutodynsysError("At least one state variable is required.")
    if len(set(variables)) != len(variables):
        raise AutodynsysError("State variables must be unique.")
    if not all(isinstance(variable, sp.Symbol) for variable in variables):
        raise TypeError("Finite-dimensional state variables must be Symbols.")
    return variables


def _energy_blocks(
    variables: tuple[sp.Symbol, ...],
    blocks: EnergyBlocks | None,
) -> tuple[tuple[sp.Symbol, ...], ...]:
    if blocks is None:
        return tuple((variable,) for variable in variables)
    groups = tuple(_state_tuple(block) for block in blocks)
    owned = tuple(variable for group in groups for variable in group)
    if len(owned) != len(variables) or set(owned) != set(variables):
        raise AutodynsysError("Each state variable must belong to one block.")
    return groups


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


def _point_substitutions(
    state: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | Mapping[sp.Symbol, sp.Expr],
) -> dict[sp.Symbol, sp.Expr]:
    variables = _state_tuple(state)
    if isinstance(point, Mapping):
        missing = set(variables).difference(point)
        if missing:
            raise AutodynsysError(f"Point is missing state variables: {missing}")
        return {variable: sp.sympify(point[variable]) for variable in variables}
    values = tuple(point)
    if len(values) != len(variables):
        raise AutodynsysError("Point dimension does not match the state.")
    return dict(zip(variables, map(sp.sympify, values)))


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


def multi_energy_dynamics(
    energies: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    blocks: EnergyBlocks | None = None,
    descent: bool = True,
    simplify: bool = True,
) -> sp.ImmutableMatrix:
    """
    Differentiate each player's energy only in the variables they control.

    By default energy i controls state variable i. Otherwise, supply one
    nonempty block of state symbols per energy, partitioning the state.
    Each energy may depend on all variables. The flow follows state order.
    """
    variables = _state_tuple(state)
    groups = _energy_blocks(variables, blocks)
    values = _column(energies)
    if len(values) != len(groups):
        raise AutodynsysError("Expected one energy per player.")
    components = {}
    for energy, group in zip(values, groups):
        flow = gradient_dynamics(
            energy, group, descent=descent, simplify=simplify
        )
        components.update(zip(group, flow))
    return sp.ImmutableMatrix([components[x] for x in variables])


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


def _coordinate_energy(
    component: sp.Expr, variable: sp.Symbol, simplify: bool
) -> sp.Expr:
    """Keep the definite integral if a closed form cannot be verified."""
    s = sp.Dummy("s", real=True)
    integral = sp.Integral(component.subs(variable, s), (s, 0, variable))
    if not simplify:
        return integral
    try:
        candidate = integral.doit()
    except (NotImplementedError, ValueError):
        return integral
    if _zero_status(sp.diff(candidate, variable) - component) is True:
        return candidate
    return integral


def energies_from_dynamics(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    blocks: EnergyBlocks | None = None,
    descent: bool = True,
    simplify: bool = True,
) -> MultiEnergyResult:
    """
    Recover one energy per player, holding all other players fixed.

    For a continuous field on R^n, integrating each signed component from
    zero to its coordinate always works for scalar players. Use descent=False
    for ascent, or simplify=False to leave these integrals unevaluated.
    For larger blocks, only the player's own subfield must be conservative.
    Energies are unique up to functions of the other players' variables.
    """
    variables = _state_tuple(state)
    groups = _energy_blocks(variables, blocks)
    vector = _column(field, len(variables))
    gradient = dict(zip(variables, -vector if descent else vector))
    energies = []
    for group in groups:
        if len(group) == 1:
            x = group[0]
            energy = _coordinate_energy(gradient[x], x, simplify)
        else:
            result = potential_from_gradient(
                [gradient[x] for x in group], group, simplify=simplify
            )
            energy = result.potential
        energies.append(energy)

    values = sp.ImmutableMatrix(energies)
    reconstructed = multi_energy_dynamics(
        values, variables, blocks=groups, descent=descent, simplify=simplify
    )
    residual = (vector - reconstructed).applyfunc(sp.simplify)
    verified = _all_status([_zero_status(entry) for entry in residual])
    return MultiEnergyResult(values, reconstructed, residual, verified)


def shared_energy(
    energies: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    blocks: EnergyBlocks | None = None,
    simplify: bool = True,
) -> SharedEnergyResult:
    """
    Recover E such that each E_i - E is constant in player i's variables.

    The residual contains the own-variable derivatives of these offsets in
    state order. As in potential_from_gradient, a proven mismatch raises
    NonConservativeFieldError and undecidable cases have verified=None.
    """
    gradient = multi_energy_dynamics(
        energies, state, blocks=blocks, descent=False, simplify=simplify
    )
    result = potential_from_gradient(gradient, state, simplify=simplify)
    offsets = _column(energies).applyfunc(lambda e: e - result.potential)
    if simplify:
        offsets = offsets.applyfunc(sp.simplify)
    return SharedEnergyResult(
        result.potential,
        result.gradient,
        result.residual,
        result.verified,
        offsets,
    )


def _contains_conditionset(value: sp.Basic) -> bool:
    return isinstance(value, sp.ConditionSet) or bool(value.has(sp.ConditionSet))


def equilibria(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    domain: sp.Set = sp.S.Reals,
) -> EquilibriumResult:
    """Solve ``field == 0`` while retaining SymPy's set-valued output."""
    variables = _state_tuple(state)
    vector = _column(field, len(variables))
    equations = tuple(map(sp.simplify, vector))
    solutions = sp.nonlinsolve(equations, variables)

    if domain != sp.S.Complexes:
        product_domain = sp.ProductSet(*([domain] * len(variables)))
        solutions = sp.Intersection(solutions, product_domain)

    status = "conditional" if _contains_conditionset(solutions) else "solved"
    return EquilibriumResult(equations, variables, solutions, status)


def critical_points(
    energy: sp.Expr,
    state: Sequence[sp.Symbol],
    *,
    domain: sp.Set = sp.S.Reals,
) -> EquilibriumResult:
    """Return critical points of an energy as a symbolic set."""
    return equilibria(
        gradient_dynamics(energy, state, descent=False),
        state,
        domain=domain,
    )


def linearize(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | Mapping[sp.Symbol, sp.Expr],
) -> sp.ImmutableMatrix:
    """Return the Jacobian of a vector field at a point."""
    variables = _state_tuple(state)
    vector = _column(field, len(variables))
    substitutions = _point_substitutions(variables, point)
    return sp.ImmutableMatrix(
        vector.jacobian(variables).subs(substitutions).applyfunc(sp.simplify)
    )


def classify_equilibrium(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | Mapping[sp.Symbol, sp.Expr],
) -> StabilityResult:
    """Classify a local equilibrium from its Jacobian eigenvalues."""
    matrix = linearize(field, state, point)
    eigenvalues = matrix.eigenvals()
    real_parts = [sp.simplify(sp.re(value)) for value in eigenvalues]

    if real_parts and all(value.is_negative is True for value in real_parts):
        return StabilityResult(
            "asymptotically_stable",
            matrix,
            eigenvalues,
            "Every Jacobian eigenvalue has a negative real part.",
        )
    if any(value.is_positive is True for value in real_parts):
        return StabilityResult(
            "unstable",
            matrix,
            eigenvalues,
            "A Jacobian eigenvalue has a positive real part.",
        )
    return StabilityResult(
        "inconclusive",
        matrix,
        eigenvalues,
        "Zero or symbolically undecidable real parts require further analysis.",
    )


def classify_critical_point(
    energy: sp.Expr,
    state: Sequence[sp.Symbol],
    point: Sequence[sp.Expr] | Mapping[sp.Symbol, sp.Expr],
) -> StabilityResult:
    """Classify a critical point for descent dynamics using the Hessian."""
    variables = _state_tuple(state)
    substitutions = _point_substitutions(variables, point)
    hessian = sp.ImmutableMatrix(
        sp.hessian(energy, variables)
        .subs(substitutions)
        .applyfunc(sp.simplify)
    )
    eigenvalues = hessian.eigenvals()

    if hessian.is_positive_definite is True:
        return StabilityResult(
            "asymptotically_stable",
            hessian,
            eigenvalues,
            "The energy Hessian is positive definite.",
        )
    if hessian.is_indefinite is True:
        return StabilityResult(
            "saddle",
            hessian,
            eigenvalues,
            "The energy Hessian is indefinite.",
        )
    if hessian.is_negative_definite is True:
        return StabilityResult(
            "unstable",
            hessian,
            eigenvalues,
            "The energy Hessian is negative definite.",
        )
    if hessian.is_positive_semidefinite is True:
        return StabilityResult(
            "stable_candidate",
            hessian,
            eigenvalues,
            "The Hessian is positive semidefinite; higher-order terms decide.",
        )
    return StabilityResult(
        "inconclusive",
        hessian,
        eigenvalues,
        "The Hessian test is symbolically undecidable or degenerate.",
    )


def lyapunov_derivative(
    candidate: sp.Expr,
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    simplify: bool = True,
) -> sp.Expr:
    """Return the orbital derivative ``grad(candidate) . field``."""
    variables = _state_tuple(state)
    vector = _column(field, len(variables))
    derivative = sum(
        sp.diff(candidate, variable) * component
        for variable, component in zip(variables, vector)
    )
    return sp.simplify(derivative) if simplify else derivative


def _ask(predicate: sp.Basic, assumptions: sp.Basic) -> ProofStatus:
    try:
        answer = sp.ask(predicate, assumptions)
    except (TypeError, ValueError):
        return None
    return answer if answer in (True, False) else None


def assess_lyapunov_candidate(
    candidate: sp.Expr,
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    equilibrium: Sequence[sp.Expr] | Mapping[sp.Symbol, sp.Expr],
    *,
    assumptions: sp.Basic = sp.true,
) -> LyapunovResult:
    """Return symbolic Lyapunov quantities without overstating proof status."""
    variables = _state_tuple(state)
    substitutions = _point_substitutions(variables, equilibrium)
    value = sp.simplify(candidate.subs(substitutions))
    relative = sp.simplify(candidate - value)
    gradient_at = gradient_dynamics(
        candidate, variables, descent=False
    ).subs(substitutions)
    orbital = lyapunov_derivative(candidate, field, variables)
    positive = _ask(sp.Q.positive(relative), assumptions)
    nonincreasing = _ask(sp.Q.nonpositive(orbital), assumptions)
    return LyapunovResult(
        value,
        relative,
        sp.ImmutableMatrix(gradient_at),
        orbital,
        positive,
        nonincreasing,
        sp.Gt(relative, 0),
        sp.Le(orbital, 0),
    )


def _exclusive_pieces(expr: sp.Expr) -> tuple[tuple[sp.Expr, sp.Basic], ...]:
    folded = sp.piecewise_fold(expr)
    if not isinstance(folded, sp.Piecewise):
        return ((folded, sp.true),)
    exclusive = sp.piecewise_exclusive(folded, skip_nan=True, deep=True)
    return tuple((pair.expr, pair.cond) for pair in exclusive.args)


def _feasible(condition: sp.Basic) -> ProofStatus:
    simplified = sp.simplify(condition)
    if simplified is sp.false or simplified == False:  # noqa: E712
        return False
    if simplified is sp.true or simplified == True:  # noqa: E712
        return True
    try:
        model = sp.satisfiable(simplified, use_lra_theory=True)
    except (TypeError, ValueError, NotImplementedError):
        model = sp.satisfiable(simplified)
    return False if model is False else None


def piecewise_equilibria(
    field: Sequence[sp.Expr] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    parameters: Sequence[sp.Symbol] = (),
    domain: sp.Set = sp.S.Reals,
) -> tuple[RegionEquilibria, ...]:
    """
    Solve a Piecewise vector field region by region.

    Regions are formed from the Cartesian product of mutually exclusive
    branches actually present in each component. Parameter-dependent and
    free-variable-dependent conditions are retained alongside solutions.
    """
    variables = _state_tuple(state)
    parameter_tuple = tuple(parameters)
    if set(variables).intersection(parameter_tuple):
        raise AutodynsysError("State variables and parameters must be disjoint.")
    vector = _column(field, len(variables))
    pieces = [_exclusive_pieces(component) for component in vector]
    results: list[RegionEquilibria] = []

    for branch_combination in product(*pieces):
        selected = sp.ImmutableMatrix(
            [branch[0] for branch in branch_combination]
        )
        condition = sp.simplify_logic(
            sp.And(*(branch[1] for branch in branch_combination))
        )
        feasibility = _feasible(condition)
        if feasibility is False:
            results.append(
                RegionEquilibria(
                    condition,
                    selected,
                    sp.EmptySet,
                    (),
                    "infeasible",
                )
            )
            continue

        solved = equilibria(selected, variables, domain=domain)
        unconditional: list[tuple[sp.Expr, ...]] = []
        conditional: list[ConditionalEquilibrium] = []

        if isinstance(solved.solutions, sp.FiniteSet):
            for point in solved.solutions:
                point_tuple = (
                    tuple(point)
                    if isinstance(point, (tuple, sp.Tuple))
                    else (point,)
                )
                substituted = sp.simplify(
                    condition.subs(dict(zip(variables, point_tuple)))
                )
                if _feasible(substituted) is False:
                    continue
                if substituted is sp.true or substituted == True:  # noqa: E712
                    unconditional.append(point_tuple)
                else:
                    conditional.append(
                        ConditionalEquilibrium(point_tuple, substituted)
                    )
            solution_set: sp.Set = sp.FiniteSet(*unconditional)
            status: Literal[
                "solved", "conditional", "unsolved", "infeasible"
            ] = "conditional" if conditional else "solved"
        else:
            solution_set = solved.solutions
            status = (
                "unsolved"
                if solved.status == "conditional"
                else "conditional"
            )

        results.append(
            RegionEquilibria(
                condition,
                selected,
                solution_set,
                tuple(conditional),
                status,
            )
        )

    return tuple(results)


def extract_sum_term(
    summation: sp.Sum,
    index_value: sp.Expr,
    *,
    require_in_bounds: bool = True,
) -> sp.Expr:
    """
    Extract one term from a one-dimensional symbolic summation.

    When membership of ``index_value`` in the summation range is undecidable,
    the default result is a Piecewise expression retaining the original sum
    outside the valid range. Set ``require_in_bounds=False`` to assert range
    membership and return only the split expression.
    """
    if not isinstance(summation, sp.Sum):
        raise TypeError("summation must be a SymPy Sum.")
    if len(summation.limits) != 1 or len(summation.limits[0]) != 3:
        raise NotImplementedError(
            "Only a single summation with finite lower and upper bounds is "
            "supported."
        )

    index, lower, upper = summation.limits[0]
    value = sp.sympify(index_value)
    if value.is_integer is False:
        raise AutodynsysError("The extracted summation index must be integral.")

    split = (
        sp.Sum(summation.function, (index, lower, value - 1))
        + summation.function.subs(index, value)
        + sp.Sum(summation.function, (index, value + 1, upper))
    )
    if not require_in_bounds:
        return split

    condition = sp.And(sp.Le(lower, value), sp.Le(value, upper))
    feasibility = sp.simplify(condition)
    if feasibility is sp.true or feasibility == True:  # noqa: E712
        return split
    if feasibility is sp.false or feasibility == False:  # noqa: E712
        raise AutodynsysError("The extracted index is outside the sum bounds.")
    return sp.Piecewise((split, condition), (summation, True))


def quadratic_energy(
    matrix: Sequence[Sequence[sp.Expr]] | sp.MatrixBase,
    state: Sequence[sp.Symbol],
    *,
    symmetrize: bool = True,
) -> sp.Expr:
    """Return ``x.T * Q * x``, optionally exposing the symmetric part of Q."""
    variables = _state_tuple(state)
    q_matrix = sp.ImmutableMatrix(matrix)
    if q_matrix.shape != (len(variables), len(variables)):
        raise AutodynsysError("Quadratic-form matrix has the wrong shape.")
    if symmetrize:
        q_matrix = (q_matrix + q_matrix.T) / 2
    x_vector = sp.ImmutableMatrix(variables)
    return sp.expand((x_vector.T * q_matrix * x_vector)[0])
