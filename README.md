# Analytical and numerical automation for dynamical systems

A collection of tools for analyzing dynamical systems behavior with a focus on conservative vector fields and potential energy minimization akin to that of gradient descent for ML models as complex multi-layer functions.

## Run

Import the reusable API from [autodynsys_tools.py](autodynsys_tools.py) while working in the repository directory.

```python
import sympy as sp
from autodynsys_tools import gradient_dynamics, potential_from_gradient

x, y = state = sp.symbols("x y", real=True)
energy = x**2 + x*y + y**2
flow = gradient_dynamics(energy, state)
potential = potential_from_gradient(-flow, state)
assert potential.verified is True
assert sp.simplify(potential.potential - energy) == 0
```

Open [autodynsys_tools.ipynb](autodynsys_tools.ipynb) with `jupyter notebook` for an executable API guide covering all the functions below. Run its cells from top to bottom, including the example assertions.

## Install

Use Python 3.10 or newer. The module only requires SymPy:

```bash
python -m pip install sympy
```

For notebook use, also install Jupyter and IPython:

```bash
python -m pip install jupyter ipython
```

## Functionality

### Gradient flows and scalar potentials

`gradient_dynamics` computes descent or ascent dynamics from a scalar energy. Derivatives of nonsmooth expressions are taken branch by branch.

`verify_conservative` checks mixed-partial symmetry. `potential_from_gradient` reconstructs a scalar potential and returns its gradient and verification residuals; pass the negative of a descent field to recover its energy. Provably non-conservative fields raise `NonConservativeFieldError`. Proof flags use `None` when SymPy cannot decide.

### One energy per player

`multi_energy_dynamics` differentiates each energy only in its player's coordinates. For example, two players can generate a rotation even though their energies sum to zero.

```python
import sympy as sp
from autodynsys_tools import energies_from_dynamics, multi_energy_dynamics, shared_energy

x, y = state = sp.symbols("x y", real=True)
flow = multi_energy_dynamics([x*y, -x*y], state)
assert flow == sp.Matrix([-y, x])
result = energies_from_dynamics(flow, state)
assert result.verified is True
assert result.energies == sp.Matrix([x*y, -x*y])

shared = shared_energy([x*y + y**2, x*y + x**2], state)
assert shared.verified is True
assert shared.potential == x*y
assert shared.offsets == sp.Matrix([y**2, x**2])
```

`energies_from_dynamics` takes the flow $F$ directly. For one coordinate per player it integrates $-F_i$ from zero to $x_i$, holding the others fixed. This works for any continuous field on $\mathbb{R}^n$. Pass `simplify=False` to keep the integrals unevaluated. Individual energies can increase along the joint flow. Check each rate with `lyapunov_derivative`.

All three functions default to one player per coordinate. For state `(x, y, z)`, pass `blocks=((x, z), (y,))` to give the first player two coordinates. Reconstruction then requires mixed-partial symmetry within each block. The flow always follows state order.

`shared_energy` checks whether a single energy generates the same flow for a smooth game on $\mathbb{R}^n$. When verified, each offset is independent of its player's coordinates. Agreement on signs alone is insufficient. A proven mismatch raises `NonConservativeFieldError`, as for the rotation above. An undecidable result has `verified=None`.

### Equilibria and local stability

`equilibria` for a dynamical system and `critical_points` for an energy retain symbolic solution sets, using the real domain by default. Finding an equilibrium does not establish that it is an attractor.

`linearize` evaluates the field Jacobian at a point. `classify_equilibrium` uses its eigenvalues, while `classify_critical_point` uses the energy Hessian for descent dynamics. Degenerate or undecidable cases retain an inconclusive classification.

### Piecewise equilibria

`piecewise_equilibria` analyzes mutually exclusive branch combinations, rejects infeasible regions, and retains unresolved state or parameter conditions alongside candidate points. Region results include their conditions, selected fields, solution sets, and solve status.

### Indexed sums

`extract_sum_term` splits a single bounded symbolic sum around one index while retaining the remaining sums. Uncertain range membership produces a conditional `Piecewise` expression; known out-of-bounds indices are rejected. Use `require_in_bounds=False` only when explicitly assuming range membership.

### Quadratic energies and Lyapunov analysis

`quadratic_energy` constructs a quadratic form, using the symmetric part of its coefficient matrix by default. `lyapunov_derivative` computes the orbital derivative of a candidate along a vector field.

`assess_lyapunov_candidate` returns relative energy, the gradient at the equilibrium, the orbital derivative, symbolic conditions, and proof flags. Undecidable flags remain `None`.

## Open topics

Open topics like parameter-dependent equilibria, symbolic state dimensions, nonsmooth boundaries, and stability beyond the Jacobian test are available for experimentation in a [separate experimental notebook](autodynsys_experiments.ipynb). Feel free to contribute to these via pull requests!
