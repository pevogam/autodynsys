"""Focused tests for the standalone symbolic dynamical-system helpers."""

import unittest

try:
    import sympy as sp
except ModuleNotFoundError:
    sp = None


@unittest.skipIf(sp is None, "SymPy is not installed")
class AutodynsysToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import autodynsys_tools

        cls.api = autodynsys_tools

    def setUp(self):
        self.x1, self.x2 = self.state = sp.symbols("x1 x2", real=True)

    def test_gradient_potential_and_conservativity(self):
        gradient_dynamics = self.api.gradient_dynamics
        potential_from_gradient = self.api.potential_from_gradient
        verify_conservative = self.api.verify_conservative

        energy = self.x1**2 + self.x1*self.x2 + self.x2**2
        gradient = gradient_dynamics(energy, self.state, descent=False)
        self.assertEqual(
            gradient,
            sp.ImmutableMatrix(
                [2*self.x1 + self.x2, self.x1 + 2*self.x2]
            ),
        )
        self.assertIs(verify_conservative(gradient, self.state).status, True)

        result = potential_from_gradient(gradient, self.state)
        self.assertIs(result.verified, True)
        self.assertEqual(sp.simplify(result.potential - energy), 0)

    def test_nonconservative_field_is_rejected(self):
        error = self.api.NonConservativeFieldError
        field = sp.ImmutableMatrix([self.x2, 0])
        with self.assertRaises(error):
            self.api.potential_from_gradient(field, self.state)

    def test_equilibria_and_stability_are_separate(self):
        energy = self.x1**2 + self.x2**2
        field = self.api.gradient_dynamics(energy, self.state)
        equilibrium = self.api.equilibria(field, self.state)
        critical = self.api.critical_points(energy, self.state)

        self.assertEqual(equilibrium.solutions, critical.solutions)
        self.assertEqual(
            self.api.classify_equilibrium(
                field, self.state, (0, 0)
            ).classification,
            "asymptotically_stable",
        )
        self.assertEqual(
            self.api.classify_critical_point(
                energy, self.state, (0, 0)
            ).classification,
            "asymptotically_stable",
        )

    def test_piecewise_solver_preserves_conditions(self):
        parameter = sp.Symbol("a", real=True)
        field = sp.ImmutableMatrix(
            [sp.Piecewise((self.x1 - parameter, self.x1 < 0), (self.x1, True))]
        )
        regions = self.api.piecewise_equilibria(
            field, [self.x1], parameters=[parameter]
        )

        self.assertTrue(regions)
        self.assertTrue(
            any(region.conditional_solutions for region in regions)
        )
        self.assertTrue(
            all(not isinstance(region.solutions, str) for region in regions)
        )

    def test_indexed_sum_extraction_preserves_sum(self):
        index, count = sp.symbols("i count", positive=True, integer=True)
        bound = sp.Dummy("j", integer=True)
        vector = sp.IndexedBase("x")
        original = sp.Sum(vector[bound], (bound, 1, count))
        split = self.api.extract_sum_term(
            original, index, require_in_bounds=False
        )

        self.assertTrue(split.has(vector[index]))
        self.assertTrue(split.has(sp.Sum))

    def test_quadratic_and_lyapunov_helpers(self):
        q_matrix = sp.Matrix([[1, 2], [-1, 3]])
        energy = self.api.quadratic_energy(q_matrix, self.state)
        gradient = self.api.gradient_dynamics(
            energy, self.state, descent=False
        )
        expected = (q_matrix + q_matrix.T)*sp.Matrix(self.state)
        self.assertEqual(sp.simplify(gradient - expected), sp.zeros(2, 1))

        field = -gradient
        assessment = self.api.assess_lyapunov_candidate(
            energy, field, self.state, (0, 0)
        )
        self.assertEqual(assessment.value_at_equilibrium, 0)
        self.assertEqual(
            sp.simplify(
                assessment.orbital_derivative
                + (gradient.dot(gradient))
            ),
            0,
        )

    def test_rotation_has_individual_energies_but_no_shared_energy(self):
        x, y = self.state
        field = sp.ImmutableMatrix([-y, x])
        result = self.api.energies_from_dynamics(field.T, self.state)
        self.assertIs(result.verified, True)
        self.assertEqual(result.residual, sp.zeros(2, 1))
        self.assertEqual(result.energies, sp.ImmutableMatrix([x*y, -x*y]))
        self.assertEqual(result.field, field)
        flow = self.api.multi_energy_dynamics(result.energies, self.state)
        self.assertEqual(flow, field)
        rates = [
            self.api.lyapunov_derivative(e, flow, self.state)
            for e in result.energies
        ]
        self.assertEqual(rates, [x**2 - y**2, y**2 - x**2])
        with self.assertRaises(self.api.NonConservativeFieldError):
            self.api.shared_energy(result.energies, self.state)

    def test_zero_reference_and_unevaluated_integral_for_ascent(self):
        x, y = self.state
        s = sp.Symbol("s", real=True)
        field = [s*sp.exp(x), sp.Function("f")(x, y)]
        result = self.api.energies_from_dynamics(
            field, self.state, descent=False
        )
        self.assertEqual(result.energies[0].subs(x, 0), 0)
        self.assertTrue(result.energies[1].has(sp.Integral))
        self.assertEqual(result.field, sp.ImmutableMatrix(field))
        self.assertIs(result.verified, True)

    def test_definite_integrals_preserve_parameter_dependent_fields(self):
        x, y = self.state
        field = sp.ImmutableMatrix([sp.sin(x*y), sp.exp(x*y)])
        for simplify in (False, True):
            result = self.api.energies_from_dynamics(
                field, self.state, simplify=simplify
            )
            self.assertIs(result.verified, True)
            self.assertEqual(result.field, field)
            if not simplify:
                self.assertTrue(
                    all(e.has(sp.Integral) for e in result.energies)
                )

    def test_exact_reduction_with_noncontiguous_blocks(self):
        x, y = self.state
        z = sp.Symbol("z", real=True)
        state, blocks = (x, y, z), ((z, x), (y,))
        energy = x**2 + x*z + x*y + y*z + 2*y**2
        offsets = sp.ImmutableMatrix([y**3, sp.sin(x*z)])
        energies = [energy + offset for offset in offsets]
        flow = self.api.multi_energy_dynamics(energies, state, blocks=blocks)
        self.assertEqual(flow, self.api.gradient_dynamics(energy, state))
        shared = self.api.shared_energy(energies, state, blocks=blocks)
        self.assertIs(shared.verified, True)
        self.assertEqual(sp.simplify(shared.potential - energy), 0)
        self.assertEqual(shared.offsets, offsets)
        self.assertEqual(shared.gradient, -flow)

    def test_only_within_player_mixed_partials_must_agree(self):
        x, y = self.state
        z = sp.Symbol("z", real=True)
        state, blocks = (x, y, z), ((z, x), (y,))
        field = sp.ImmutableMatrix([z + y, -x, x])
        result = self.api.energies_from_dynamics(field, state, blocks=blocks)
        self.assertIs(result.verified, True)
        self.assertEqual(result.field, field)
        self.assertEqual(len(result.energies), 2)
        with self.assertRaises(self.api.NonConservativeFieldError):
            self.api.energies_from_dynamics(
                field, state, blocks=((x, y), (z,))
            )

    def test_ordinal_agreement_is_insufficient_for_exact_reduction(self):
        product = self.x1*self.x2
        with self.assertRaises(self.api.NonConservativeFieldError):
            self.api.shared_energy([product, 2*product], self.state)
        a = sp.Symbol("a", real=True)
        uncertain = self.api.shared_energy([product, a*product], self.state)
        self.assertIsNone(uncertain.verified)
        exact = self.api.shared_energy([product, product], self.state)
        self.assertIs(exact.verified, True)

    def test_invalid_partition_and_dimensions(self):
        x, y = self.state
        invalid = ((), ((x,),), ((x,), (x,)), ((x, y), ()), ((x,), (x, y)))
        for blocks in invalid:
            with self.subTest(blocks=blocks):
                with self.assertRaises(self.api.AutodynsysError):
                    self.api.energies_from_dynamics(
                        [x, y], self.state, blocks=blocks
                    )
        with self.assertRaises(self.api.AutodynsysError):
            self.api.multi_energy_dynamics([x*y], self.state)
        with self.assertRaises(self.api.AutodynsysError):
            self.api.energies_from_dynamics([x], self.state)


if __name__ == "__main__":
    unittest.main()
