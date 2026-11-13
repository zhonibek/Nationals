import json
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

from anslite import report
from anslite.faults import fault_set
from anslite.seeds import TASKS

RECOVERY = {"frozen": 800, "fixed": 300, "global": 400, "threshold": 250, "glia": 200, "glia-nocouple": 220,
            "glia-latch": 210}


def make_rows(split="final", recovery=RECOVERY, bases=(1, 2, 3), seeds=5, glia_drift=0.0):
    rows = []
    for task in TASKS:
        for base in bases:
            for fault in fault_set(task, split):
                kind = fault.name.split("-")[0]
                for seed in range(seeds):
                    for condition, steps in recovery.items():
                        total = 1000.0 * (1 + (glia_drift if condition == "glia" and kind == "none" else 0.0))
                        rows.append({
                            "task": task, "baseSeed": base, "condition": condition, "fault": fault.name,
                            "seedIndex": seed, "split": split, "affected": list(fault.affected), "steps": 1000,
                            "terminatedEarly": False, "returnPreFault": 200.0, "returnPostFault": total - 200.0,
                            "recoverySteps": 0 if kind == "none" else steps + 10 * base + seed, "recovered": True,
                            "recoveryDefined": True, "onFaultCorrection": 0.2,
                            "offFaultCorrection": 0.002 if condition.startswith("glia") else 0.01,
                            "onFaultEta": 0.01, "offFaultEta": 0.001})
    return rows


class DecisionTests(unittest.TestCase):
    def test_go_when_all_three_checks_pass_on_both_tasks(self):
        decision = report.decide(make_rows(), "final")
        self.assertEqual(decision["verdict"], "go")
        info = decision["tasks"]["Ant-v5"]
        self.assertEqual(info["completeBases"], [1, 2, 3])
        self.assertAlmostEqual(info["detail"]["globalMinusGlia"], 200.0)
        self.assertEqual(info["detail"]["basesWhereGliaFaster"], 3)

    def test_no_go_when_the_threshold_rule_recovers_faster(self):
        decision = report.decide(make_rows(recovery=dict(RECOVERY, threshold=150)), "final")
        self.assertEqual(decision["verdict"], "no-go")
        self.assertFalse(decision["tasks"]["HalfCheetah-v5"]["checks"]["gliaBeatsThreshold"])

    def test_no_go_when_the_gain_over_the_global_gate_is_within_noise(self):
        decision = report.decide(make_rows(recovery=dict(RECOVERY, **{"global": 205})), "final")
        self.assertEqual(decision["verdict"], "no-go")
        detail = decision["tasks"]["Ant-v5"]["detail"]
        self.assertLess(detail["globalMinusGlia"], detail["pooledSe"])

    def test_no_go_when_fault_free_return_drifts(self):
        decision = report.decide(make_rows(glia_drift=-0.02), "final")
        self.assertEqual(decision["verdict"], "no-go")
        self.assertAlmostEqual(decision["tasks"]["Ant-v5"]["detail"]["nominalDrift"], 0.02)

    def test_incomplete_with_too_few_base_policies_or_seeds(self):
        self.assertEqual(report.decide(make_rows(bases=(1, 2)), "final")["verdict"], "incomplete")
        self.assertEqual(report.decide(make_rows(seeds=4), "final")["verdict"], "incomplete")
        only_ant = [row for row in make_rows() if row["task"] == "Ant-v5"]
        self.assertEqual(report.decide(only_ant, "final")["verdict"], "incomplete")

    def test_dev_split_never_gives_a_verdict(self):
        decision = report.decide(make_rows(split="dev"), "dev")
        self.assertEqual(decision["verdict"], "dev-preview")
        self.assertEqual(decision["previewOutcome"], "go")


class ReportFileTests(unittest.TestCase):
    def test_report_files_are_written_and_figures_are_valid_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = make_rows(split="dev")
            for base in (1, 2, 3):
                for task in TASKS:
                    folder = root / f"run-{task}-{base}"
                    folder.mkdir()
                    chosen = [row for row in rows if row["baseSeed"] == base and row["task"] == task]
                    lines = [json.dumps(row) for row in chosen] + [json.dumps({"kind": "time_limit"})]
                    (folder / "results-dev.jsonl").write_text("\n".join(lines), encoding="utf-8")
            out = report.write_report(root, "dev")
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("preview and not a verdict", text)
            self.assertIn("| glia | 3 | 2", text)
            self.assertIn("glia faster in 3 of 3 base policies", text)
            self.assertEqual(json.loads((out / "decision.json").read_text(encoding="utf-8"))["verdict"], "dev-preview")
            for name in ("recovery.svg", "offfault.svg"):
                document = xml.dom.minidom.parse(str(out / name))
                self.assertEqual(document.documentElement.tagName, "svg")
                self.assertEqual(len(document.documentElement.getElementsByTagName("svg")), len(TASKS))
            episodes = (out / "episodes.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(episodes), len(rows) + 1)

    def test_empty_results_still_produce_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = report.write_report(Path(tmp), "dev")
            self.assertIn("0 episodes", (out / "report.md").read_text(encoding="utf-8"))
            xml.dom.minidom.parse(str(out / "recovery.svg"))


if __name__ == "__main__":
    unittest.main()
