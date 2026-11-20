import unittest

try:
    import torch
except ImportError:  # the laptop may not have PyTorch; the MI300X launch runs these before training
    torch = None

if torch is not None:
    from nglattice.model import Astrocytes, LatticeConfig, NeuroglialLattice, parameter_count
    from nglattice.variants import ALL_VARIANTS, VARIANTS


def config_for(variant, channels=8, depth=4):
    settings = dict(ALL_VARIANTS[variant])
    settings.pop("channels", None)
    return LatticeConfig(in_channels=3, channels=channels, depth=depth, **settings)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class LatticeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(2, 3, 8, 8)

    def test_every_variant_reads_out_at_each_requested_tick(self):
        for variant in [v for v, s in ALL_VARIANTS.items() if "arch" not in s]:  # the reference network: test_dtnet
            with self.subTest(variant=variant):
                model = NeuroglialLattice(config_for(variant))
                outputs, energy = model(self.x, (3, 6), record_energy=True)
                self.assertEqual(sorted(outputs), [3, 6])
                self.assertEqual(outputs[6].shape, (2, 1, 8, 8))
                self.assertEqual(energy.shape, (2, 6))
                self.assertTrue(torch.isfinite(outputs[6]).all())

    def test_gradients_reach_every_parameter_and_stay_finite(self):
        for variant in ("leaky-astro", "leaky-astro-pd", "leaky-layernorm", "gru-none"):
            with self.subTest(variant=variant):
                model = NeuroglialLattice(config_for(variant))
                outputs, _ = model(self.x, 4)
                outputs[4].sum().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_input_reaches_the_top_layer_only_through_the_lattice(self):
        model = NeuroglialLattice(config_for("leaky-layernorm", depth=4))
        x = torch.zeros(1, 3, 8, 8, requires_grad=True)
        outputs, _ = model(x, 3)  # one layer per tick: after 3 ticks the input has reached layer 3 of 4
        outputs[3].sum().backward()
        self.assertEqual(float(x.grad.abs().sum()), 0.0)
        x.grad = None
        outputs, _ = model(x, 4)  # after 4 ticks it reaches the top layer
        outputs[4].sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0.0)

    def test_gru_baseline_is_parameter_matched(self):
        leaky = NeuroglialLattice(LatticeConfig(channels=32, cell="leaky"))
        gru = NeuroglialLattice(LatticeConfig(channels=13, cell="gru"))
        recurrent = lambda model: sum(p.numel() for name, p in model.named_parameters()
                                      if name.split(".")[0] in ("neighbours", "gates", "candidate"))
        self.assertEqual(recurrent(leaky), 27_680)
        self.assertEqual(recurrent(gru), 27_417)
        self.assertGreater(parameter_count(leaky), 0)

    def test_invalid_configurations_are_refused(self):
        with self.assertRaises(ValueError):
            NeuroglialLattice(LatticeConfig(regulator="batchnorm"))
        with self.assertRaises(ValueError):
            NeuroglialLattice(LatticeConfig(regulator="astro", depth=5))
        with self.assertRaises(ValueError):
            NeuroglialLattice(LatticeConfig(regulator="astro", astro_fixed_tau=0.5))
        model = NeuroglialLattice(config_for("leaky-astro"))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 6, 6), 2)  # 6 is not a multiple of the territory width 4


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AstrocyteTests(unittest.TestCase):
    def make(self, **kwargs):
        settings = dict(channels=4, territory=(2, 4, 4), astro_channels=2, tau_min=4.0)
        settings.update(kwargs)
        return Astrocytes(**settings)

    def test_gain_starts_neutral(self):
        astro = self.make()
        h = torch.zeros(1, 4, 2, 8, 8)
        gain = astro.gain(astro.init_state(h), h.shape[2:])
        self.assertTrue(torch.allclose(gain, torch.ones_like(gain)))

    def test_homeostasis_lowers_gain_for_strong_activity_and_raises_it_for_weak(self):
        astro = self.make()
        for scale, check in ((10.0, lambda g: (g < 1).all()), (0.01, lambda g: (g > 1).all())):
            h = torch.full((1, 4, 2, 8, 8), scale)
            state = astro.init_state(h)
            with torch.no_grad():
                for _ in range(20):
                    state = astro.step(h, state)
                gain = astro.gain(state, h.shape[2:])
            self.assertTrue(check(gain), f"scale {scale}")

    def test_astrocytes_are_slower_than_neurons(self):
        slow, fast = self.make(), self.make(fixed_tau=1.0)
        self.assertTrue((slow.tau() >= 4.0).all())
        h = torch.full((1, 4, 2, 8, 8), 10.0)
        with torch.no_grad():
            s_slow = slow.step(h, slow.init_state(h))
            s_fast = fast.step(h, fast.init_state(h))
        self.assertLess(float(s_slow[:, 0].mean()), float(s_fast[:, 0].mean()))

    def test_diffusion_spreads_a_local_signal_and_can_be_switched_off(self):
        state = torch.zeros(1, 3, 1, 3, 3)
        state[0, 0, 0, 1, 1] = 1.0
        lap = Astrocytes.laplacian(state)
        self.assertLess(float(lap[0, 0, 0, 1, 1]), 0.0)
        self.assertGreater(float(lap[0, 0, 0, 0, 1]), 0.0)
        self.assertAlmostEqual(float(lap.sum()), 0.0, places=6)  # no flux through the boundary
        self.assertTrue((self.make(diffusion=False).diffusion_rate() == 0).all())
        self.assertTrue((self.make().diffusion_rate() <= 1 / 6).all())


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DampingVariantTests(unittest.TestCase):
    def test_damping_adds_one_parameter_and_leaves_the_pilot_variants_alone(self):
        slow = NeuroglialLattice(config_for("leaky-astro", channels=32, depth=6))
        damped = NeuroglialLattice(config_for("leaky-astro-pd", channels=32, depth=6))
        self.assertEqual(parameter_count(slow), 28_149, "the pilot's astrocyte variant is unchanged")
        self.assertEqual(parameter_count(damped), 28_150)
        self.assertFalse(hasattr(slow.astro, "kappa_fast_raw"))
        self.assertAlmostEqual(float(damped.astro.kappa_fast()), 0.5)
        self.assertEqual(set(VARIANTS), {"leaky-none", "leaky-layernorm", "leaky-astro", "leaky-astro-nodiff",
                                         "leaky-astro-fast", "gru-none"})

    def test_the_fast_term_lowers_gain_while_energy_rises_and_is_absent_without_damping(self):
        torch.manual_seed(0)
        slow = Astrocytes(channels=4, territory=(2, 4, 4), astro_channels=2, tau_min=4.0)
        damped = Astrocytes(channels=4, territory=(2, 4, 4), astro_channels=2, tau_min=4.0, damping=True)
        h = torch.full((1, 4, 2, 8, 8), 3.0)  # energy 9, above the target 1
        with torch.no_grad():
            gain_slow, state = slow.regulate(h, slow.init_state(h), (2, 8, 8))
            again = slow.gain(slow.step(h, slow.init_state(h)), (2, 8, 8))
            gain_damped, _ = damped.regulate(h, damped.init_state(h), (2, 8, 8))
        self.assertTrue(torch.allclose(gain_slow, again), "regulate() equals the pilot's step-then-gain")
        self.assertTrue((gain_damped < gain_slow).all(), "the fast term reacts before the slow state has moved")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ProgressiveForwardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = NeuroglialLattice(config_for("leaky-astro-pd", depth=4))

    def test_ticks_without_gradients_do_not_change_the_output(self):
        x = torch.rand(2, 3, 8, 8)
        plain, _ = self.model(x, 6)
        partial, _ = self.model(x, 6, no_grad_ticks=4)
        self.assertTrue(torch.allclose(plain[6], partial[6], atol=1e-6))

    def test_gradients_flow_only_through_the_last_ticks(self):
        # One layer per tick and 4 layers: the input needs 4 gradient-carrying ticks to reach the read-out.
        x = torch.zeros(1, 3, 8, 8, requires_grad=True)
        out, _ = self.model(x, 6, no_grad_ticks=4)   # 2 ticks with gradients
        out[6].sum().backward()
        self.assertEqual(float(x.grad.abs().sum()), 0.0)
        x.grad = None
        out, _ = self.model(x, 6, no_grad_ticks=2)   # 4 ticks with gradients
        out[6].sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0.0)

    def test_at_least_one_tick_must_carry_gradients(self):
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 3, 8, 8), 6, no_grad_ticks=6)


if __name__ == "__main__":
    unittest.main()
