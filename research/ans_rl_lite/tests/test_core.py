import unittest

import numpy as np

from anslite.adapter import ForwardModel, ResidualAdapters
from anslite.faults import ACTUATORS, fault_set, make_fault, neighbours
from anslite.glia import CONDITIONS, Regulator, RegulatorSettings
from anslite.metrics import episode_summary, recovery_steps


class FaultTests(unittest.TestCase):
    def test_fault_acts_only_from_injection_and_only_where_declared(self):
        fault = make_fault("Ant-v5", "gain", (1,), 0.5)
        command = np.full(8, 0.8)
        np.testing.assert_array_equal(fault.apply(command, 199), command)
        after = fault.apply(command, 200)
        self.assertAlmostEqual(after[1], 0.4)
        self.assertTrue(np.all(np.delete(after, 1) == 0.8))
        self.assertEqual(fault.name, "gain-ankle_4-x0.5")
        bias = make_fault("HalfCheetah-v5", "bias", (3,), 0.3).apply(np.full(6, 0.9), 500)
        self.assertAlmostEqual(bias[3], 1.0, msg="executed actions stay inside [-1, 1]")

    def test_development_and_final_sets_differ_and_cover_every_kind(self):
        for task in ACTUATORS:
            dev, final = fault_set(task, "dev"), fault_set(task, "final")
            kinds = {f.name.split("-")[0] for f in dev}
            self.assertEqual(kinds, {"gain", "bias", "limb", "uniform", "none"})
            single = lambda faults: {(f.affected, f.gains, f.biases) for f in faults if f.name.split("-")[0] in ("gain", "bias", "limb")}
            self.assertFalse(single(dev) & single(final), "final faults are held out")

    def test_neighbours_are_the_same_limb(self):
        self.assertEqual(neighbours("Ant-v5")[0], [1])
        self.assertEqual(neighbours("HalfCheetah-v5")[4], [3, 5])


class RegulatorTests(unittest.TestCase):
    def drive(self, condition, steps_fault=300, steps_after=600, settings=RegulatorSettings()):
        reg = Regulator(condition, 4, [[1], [0], [3], [2]], settings)
        nominal = np.full(4, 0.8)
        fault = nominal.copy()
        fault[1] = 5.0
        for _ in range(steps_fault):
            during = reg.update(fault, 0.5)
        for _ in range(steps_after):
            after = reg.update(nominal, 1.0)
        return during, after

    def test_glia_localize_the_fault_and_return_to_baseline(self):
        during, after = self.drive("glia")
        s = RegulatorSettings()
        self.assertGreater(during[1], 0.9 * s.eta0)
        self.assertLess(during[2], 0.1 * s.eta0, "an actuator on another limb stays quiet")
        self.assertGreater(during[0], during[2], "the limb neighbour is raised by coupling")
        self.assertLess(after[1], 0.1 * s.eta0, "homeostasis: plasticity falls back once errors are nominal")

    def test_ablations_change_what_they_should(self):
        coupled, _ = self.drive("glia")
        uncoupled, _ = self.drive("glia-nocouple")
        self.assertGreater(coupled[0], uncoupled[0])
        _, latched_after = self.drive("glia-latch")
        self.assertGreater(latched_after[1], 0.9 * RegulatorSettings().eta0, "no homeostasis: it stays raised")

    def test_comparison_rules(self):
        s = RegulatorSettings()
        self.assertTrue(np.all(self.drive("frozen")[0] == 0))
        self.assertTrue(np.all(self.drive("fixed")[1] == s.eta0))
        threshold = Regulator("threshold", 2, [[1], [0]], s).update([5.0, 0.8], 1.0)
        self.assertAlmostEqual(threshold[0], s.eta0)
        self.assertEqual(threshold[1], 0.0)
        reg = Regulator("global", 3, [[], [], []], s)
        for _ in range(200):
            reg.update(np.zeros(3), 1.0)
        for _ in range(100):
            eta = reg.update(np.zeros(3), 0.2)
        self.assertGreater(eta[0], 0.5 * s.eta0, "a reward drop raises the one global gain")
        self.assertEqual(len(set(eta.round(12))), 1, "the global gate is the same for every actuator")

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            Regulator("glia", 2, [[1], [0]]).update([np.nan, 1.0], 1.0)
        with self.assertRaises(ValueError):
            Regulator("magic", 2, [[1], [0]])
        self.assertEqual(len(CONDITIONS), 7)


class ToyPlant:
    """Three direct-drive joints: next velocity = 2 * executed action + noise; the state is random each step.

    Base actions stay within +-0.4, so a joint at half strength can still be fully compensated inside the
    [-1, 1] action range and the adapter's 0.5 bound. A saturated command cannot be compensated at all.
    """

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.a = self.rng.normal(0, 0.6, (3, 6))

    def state(self):
        return self.rng.normal(0, 1, 6)

    def policy(self, s):
        return 0.4 * np.tanh(self.a @ s)

    def step(self, executed):
        return 2.0 * executed + self.rng.normal(0, 0.05, 3)


def run_toy(condition, seed=0, steps=1000, inject=200):
    plant = ToyPlant(seed)
    states, actions, nxt = [], [], []
    for _ in range(3000):
        s = plant.state()
        a = plant.policy(s)
        states.append(s)
        actions.append(a)
        nxt.append(plant.step(a))
    model = ForwardModel.fit(states, actions, nxt, np.ones(3000), features=64, seed=seed)
    adapters = ResidualAdapters(3, model.obs_mean, model.obs_std, features=32, seed=seed)
    reg = Regulator(condition, 3, [[], [], []])
    fault = np.array([1.0, 0.5, 1.0])
    errors, corrections = [], []
    for t in range(steps):
        s = plant.state()
        base = plant.policy(s)
        u = adapters.output(s, base) if condition != "frozen" else np.zeros(3)
        executed = np.clip(base + u, -1, 1) * (fault if t >= inject else 1.0)
        e = np.clip(model.normalized_error(s, base, plant.step(executed)), -10, 10)
        eta = reg.update(e, 1.0)
        if condition != "frozen":
            adapters.update(e, eta)
        errors.append(np.abs(e))
        corrections.append(np.abs(u))
    return model, np.array(errors), np.array(corrections)


class AdaptationTests(unittest.TestCase):
    def test_forward_model_fits_the_nominal_plant(self):
        model, _, _ = run_toy("frozen", steps=1)
        self.assertTrue(np.all(model.r2 > 0.95))

    def test_glia_adapters_restore_the_faulty_joint_and_leave_the_others_alone(self):
        _, errors, corrections = run_toy("glia")
        early, late = errors[200:250, 1].mean(), errors[-200:, 1].mean()
        self.assertGreater(early, 3.0, "the fault is visible in the prediction error")
        self.assertLess(late, 0.3 * early, "the adapter restores the reference behaviour")
        self.assertLess(corrections[-200:, [0, 2]].mean(), 0.05, "healthy joints are barely corrected")
        self.assertGreater(corrections[-200:, 1].mean(), 0.1)

    def test_without_adaptation_the_error_stays(self):
        _, errors, _ = run_toy("frozen")
        self.assertGreater(errors[-200:, 1].mean(), 3.0)


class MetricTests(unittest.TestCase):
    def test_recovery_is_the_time_spent_below_the_threshold(self):
        rewards = np.r_[np.ones(200), np.zeros(200), np.ones(600)]
        self.assertEqual(recovery_steps(rewards, 200, 1.0, 1000), (195, True, 195), "drop, recover and stay")
        never = np.r_[np.ones(200), np.zeros(800)]
        self.assertEqual(recovery_steps(never, 200, 1.0, 1000), (751, False, None), "every window is below")
        self.assertEqual(recovery_steps(np.ones(1000), 200, 1.0, 1000), (0, True, 0), "a harmless fault costs nothing")

    def test_delayed_faults_and_early_endings_cannot_look_recovered(self):
        delayed = np.r_[np.ones(300), np.zeros(100), np.ones(600)]
        steps, recovered, first_hit = recovery_steps(delayed, 200, 1.0, 1000)
        self.assertEqual(first_hit, 0, "the first-hit definition misses a delayed drop")
        self.assertEqual((steps, recovered), (139, True), "44 + 51 + 44 windows hold more than 5 zero steps")
        ended = np.ones(300)  # the robot fell 100 steps after the fault
        self.assertEqual(recovery_steps(ended, 200, 1.0, 1000), (700, False, 0))
        self.assertEqual(recovery_steps(np.ones(150), 200, 1.0, 1000), (751, False, None), "ended before the fault")

    def test_undefined_recovery_is_reported_not_raised(self):
        rewards = np.ones(1000)
        self.assertEqual(recovery_steps(rewards, 200, 0.0, 1000), (None, False, None))
        summary = episode_summary(rewards, np.zeros((1000, 3)), np.zeros((1000, 3)), (1,), 200, -1.0, 1000)
        self.assertFalse(summary["recoveryDefined"])
        self.assertIsNone(summary["firstRecoverySteps"])

    def test_summary_splits_faulty_and_healthy_actuators(self):
        corrections = np.zeros((1000, 3))
        corrections[200:, 1] = 0.4
        corrections[200:, 0] = 0.1
        summary = episode_summary(np.ones(1000), corrections, np.zeros((1000, 3)), (1,), 200, 1.0, 1000)
        self.assertAlmostEqual(summary["onFaultCorrection"], 0.4)
        self.assertAlmostEqual(summary["offFaultCorrection"], 0.05)
        self.assertFalse(summary["terminatedEarly"])
        self.assertTrue(episode_summary(np.ones(500), np.zeros((500, 3)), np.zeros((500, 3)), (), 200, 1.0, 1000)["terminatedEarly"])


class SummaryTests(unittest.TestCase):
    def test_groups_by_task_fault_kind_and_condition(self):
        from anslite.summary import aggregate
        base = {"task": "Ant-v5", "baseSeed": 1, "recovered": True, "returnPostFault": 10.0,
                "onFaultCorrection": 0.2, "offFaultCorrection": 0.01, "terminatedEarly": False}
        rows = [dict(base, fault="gain-ankle_4-x0.5", condition="glia", recoverySteps=100),
                dict(base, fault="gain-hip_1-x0.3", condition="glia", recoverySteps=300),
                dict(base, fault="gain-ankle_4-x0.5", condition="global", recoverySteps=500),
                {"kind": "time_limit"}]
        result = aggregate(rows)
        self.assertEqual(result["Ant-v5"]["gain"]["glia"]["recoverySteps"]["mean"], 200.0)
        self.assertEqual(result["Ant-v5"]["gain"]["global"]["episodes"], 1)


if __name__ == "__main__":
    unittest.main()
