"""The predeclared readings on made-up records, and the job planner and packet."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from glplast import decide, jobs


def arm(maze, flood, status="completed"):
    return {"status": status, "stepsCompleted": 100, "final": {"maze": {"T": maze}, "flood": {"T": flood}}}


def sequential(seed, task1, arms, seconds=500.0):
    return {"mode": "sequential", "seed": seed, "seconds": seconds,
            "task1": {"status": "completed", "stepsCompleted": 100, "eval": {"maze": {"T": task1}}}, "arms": arms}


class TimingTests(unittest.TestCase):
    def test_steps_follow_the_budget(self):
        fast = sequential(1, 0.0, {"finetune": arm(0, 0)}, seconds=200 * 0.3)  # 0.3 s per step over 200 steps
        self.assertEqual(decide.timing_v1([fast])["stepsPerTask"], 10_000)
        slow = sequential(1, 0.0, {"finetune": arm(0, 0)}, seconds=200 * 0.6)
        self.assertEqual(decide.timing_v1([slow])["stepsPerTask"], 5_000)
        too_slow = sequential(1, 0.0, {"finetune": arm(0, 0)}, seconds=200 * 0.9)
        self.assertIsNone(decide.timing_v1([too_slow])["stepsPerTask"])

    @staticmethod
    def timing_fits(rate, fixed_per_arm, joint_fixed):
        def log(phase, start):
            return [{"kind": "train", "phase": phase, "step": s, "seconds": start + 5.0 + rate * s}
                    for s in (1, 100, 200)]

        arms = {spec: dict(arm(0, 0), stepsCompleted=200) for spec in ("finetune", "random:0.5", "glia:0.5",
                                                                        "ewc:100")}
        metrics = log("task1", 0.0) + [m for spec in arms for m in log(f"task2 {spec}", 0.0)]
        seq = sequential(9_700_002, 0.0, arms, seconds=5 * 200 * rate + 4 * fixed_per_arm)
        seq["task1"]["stepsCompleted"] = 200
        seq["_metrics"] = metrics
        joint = {"mode": "joint", "seed": 9_700_003, "stepsCompleted": 400, "seconds": 400 * rate + joint_fixed,
                 "_metrics": log("joint", 0.0)}
        return [seq, joint]

    def test_amended_projection(self):
        good = decide.timing(self.timing_fits(rate=0.5, fixed_per_arm=300.0, joint_fixed=300.0))
        self.assertAlmostEqual(good["worst"], 0.5)
        self.assertAlmostEqual(good["fixedSecondsPerArm"], 300.0)
        self.assertAlmostEqual(good["projectedHours"]["stage2Sequential"], (25_000 * 0.5 + 2 * 4 * 300) / 3600)
        self.assertTrue(good["reading"].startswith("go: 5000"))
        slow = decide.timing(self.timing_fits(rate=1.05, fixed_per_arm=360.0, joint_fixed=340.0))
        self.assertTrue(slow["reading"].startswith("stop"))
        # fine for stage 2 but a stage 1 fit would pass the 11-hour limit
        stage1 = decide.timing(self.timing_fits(rate=0.7, fixed_per_arm=100.0, joint_fixed=100.0))
        self.assertLess(stage1["projectedHours"]["stage2Sequential"], 5.5)
        self.assertTrue(stage1["reading"].startswith("stop"))


class CalibrationTests(unittest.TestCase):
    def runs(self, task1=0.95, finetune=0.1, random=(0.95, 0.92, 0.85), ewc=(0.5, 0.8, 0.93, 0.97, 0.99, 0.99)):
        arms = {"finetune": arm(finetune, 0.99)}
        for q, flood in zip((1 / 3, 1 / 2, 2 / 3), random):
            arms[f"random:{decide.fmt(q)}"] = arm(0.3, flood)
        for lam, flood in zip((1e0, 1e1, 1e2, 1e3, 1e4, 1e5), reversed(ewc)):
            arms[f"ewc:{decide.fmt(lam)}"] = arm(0.6, flood)
        return [sequential(9, task1, arms), {"mode": "joint", "seed": 10, "final": {"maze": {"T": 0.95},
                                                                                     "flood": {"T": 0.97}}}]

    def test_largest_q_and_lambda_that_still_learn(self):
        result = decide.calibrate(self.runs())
        self.assertAlmostEqual(result["q"], 1 / 2)
        self.assertEqual(result["lambda"], 1e3)
        self.assertTrue(result["reading"].startswith("go"))

    def test_stop_readings(self):
        self.assertTrue(decide.calibrate(self.runs(task1=0.5))["reading"].startswith("F1"))
        self.assertTrue(decide.calibrate(self.runs(finetune=0.7))["reading"].startswith("F2"))
        self.assertIsNone(decide.calibrate(self.runs(random=(0.8, 0.7, 0.6)))["q"])

    def test_spec_spelling(self):
        self.assertEqual([decide.fmt(v) for v in (2 / 3, 0.5, 1 / 3, 1e5, 1.0)],
                         ["0.6667", "0.5", "0.3333", "100000", "1"])


class PilotTests(unittest.TestCase):
    def runs(self, glia_gain, n=5):
        out = []
        for i in range(n):
            arms = {"finetune": arm(0.05 + 0.01 * i, 0.99), "random:0.5": arm(0.2 + 0.01 * i, 0.95),
                    "glia:0.5": arm(0.2 + glia_gain + 0.01 * i + 0.01 * (-1) ** i, 0.94), "ewc:1000": arm(0.6, 0.93)}
            out.append(sequential(100 + i, 0.97, arms))
        return out

    def test_survives_and_no_go(self):
        self.assertEqual(decide.pilot(self.runs(0.3), 0.5, 1000)["verdict"], "H3 survives")
        self.assertEqual(decide.pilot(self.runs(0.0), 0.5, 1000)["verdict"], "no-go")

    def test_incomplete_when_seeds_are_missing(self):
        runs = self.runs(0.3)
        runs[0]["task1"]["eval"]["maze"]["T"] = 0.5   # task 1 not learned: the seed does not count
        runs[1]["arms"]["glia:0.5"]["status"] = "time_limit"
        self.assertEqual(decide.pilot(runs, 0.5, 1000)["verdict"], "incomplete")


class JobTests(unittest.TestCase):
    def test_plan_refuses_used_and_shared_seeds(self):
        consumed = [(9_700_000, 9_700_009, "test range")]
        with self.assertRaises(ValueError):
            jobs.plan("t", ["sequential 9700003 --arms finetune"], consumed)
        with self.assertRaises(ValueError):
            jobs.plan("t", ["joint 8700001"], consumed)
        with self.assertRaises(ValueError):
            jobs.plan("t", ["joint 9700020", "joint 9700020"], consumed)
        with self.assertRaises(ValueError):
            jobs.plan("t", ["joint 9700020 --seed 5"], consumed)
        with self.assertRaises(ValueError):
            jobs.plan("t", ["sequential 9700020"], consumed)  # no arms
        result = jobs.plan("t", ["sequential 9700020 --arms finetune glia:0.5", "joint 9700021"], consumed)
        self.assertEqual([f["fit"] for f in result["fits"]], ["fit-00", "fit-01"])

    def test_continuation_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model-task1.pt"
            model.write_bytes(b"task-1 weights")
            source = model.as_posix()  # fit specs are split like a shell line: forward slashes
            consumed = [(9_700_010, 9_700_011, "stage 1 part A")]
            spec = f"sequential 9700010 --task1-from {source} --arms ewc:1 ewc:10"
            result = jobs.plan("t", [spec, f"sequential 9700010 --task1-from={source} --arms ewc:100"], consumed)
            packed = result["fits"][0]["trainArgs"][result["fits"][0]["trainArgs"].index("--task1-from") + 1]
            self.assertTrue(packed.startswith("task1/9700010-"))
            self.assertEqual(result["fits"][1]["trainArgs"][-3], packed)  # both parts load the same packed file
            self.assertEqual(list(result["task1Files"]), [packed])
            with self.assertRaises(ValueError):
                jobs.plan("t", [spec], [])  # no recorded fit used the seed
            with self.assertRaises(ValueError):
                jobs.plan("t", [spec, "sequential 9700010 --arms finetune"], [])  # fresh and continued at once
            with self.assertRaises(ValueError):
                jobs.plan("t", [f"sequential 9700010 --task1-from {source} --arms glia:0.5"], consumed)
            campaign = Path(tmp) / "campaign.json"
            campaign.write_text(json.dumps(result), encoding="utf-8")
            packet = Path(tmp) / "packet.zip"
            jobs.pack(campaign, packet, "abc")
            root = Path(tmp) / "root"
            zipfile.ZipFile(packet).extractall(root)
            self.assertEqual((root / packed).read_bytes(), b"task-1 weights")
            self.assertEqual(jobs.verify(root), 0)
            (root / packed).write_bytes(b"other weights")
            self.assertEqual(jobs.verify(root), 1)

    def test_the_first_papers_ledger_is_read(self):
        notes = " ".join(note for _, _, note in jobs.consumed_ranges())
        self.assertIn("nglattice", notes)

    def test_pack_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp) / "campaign.json"
            campaign.write_text(json.dumps(jobs.plan("t", ["joint 9700020"], [])), encoding="utf-8")
            packet = Path(tmp) / "packet.zip"
            jobs.pack(campaign, packet, "abc")
            root = Path(tmp) / "root"
            zipfile.ZipFile(packet).extractall(root)
            self.assertEqual(jobs.verify(root), 0)
            (root / "glplast" / "train.py").write_text("# changed", encoding="utf-8")
            self.assertEqual(jobs.verify(root), 1)


if __name__ == "__main__":
    unittest.main()


class CollectTests(unittest.TestCase):
    def test_archives_are_checked_against_the_log(self):
        from glplast import collect

        with tempfile.TemporaryDirectory() as tmp:
            out, dest = Path(tmp) / "out", Path(tmp) / "dest"
            fit_dir = Path(tmp) / "build" / "s-fit-00"
            (fit_dir / "run").mkdir(parents=True)
            (fit_dir / "run" / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
            run = {"mode": "joint", "final": {"maze": {"T": 1.0}},
                   "files": {"metrics.jsonl": collect.sha256(fit_dir / "run" / "metrics.jsonl")}}
            (fit_dir / "run" / "run.json").write_text(json.dumps(run), encoding="utf-8")
            files = {f"run/{n}": collect.sha256(fit_dir / "run" / n) for n in ("metrics.jsonl", "run.json")}
            (fit_dir / "fit.json").write_text(json.dumps({"train": {"exitCode": 0}, "status": "completed",
                                                          "files": files}), encoding="utf-8")
            out.mkdir()
            archive = out / "s-fit-00.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for p in sorted(fit_dir.rglob("*")):
                    if p.is_file():
                        bundle.write(p, f"s-fit-00/{p.relative_to(fit_dir)}".replace("\\", "/"))
            line = f"ARCHIVE s-fit-00.zip {collect.sha256(archive)} {archive.stat().st_size}"
            self.assertTrue(collect.check(out, line, dest)["ok"])
            wrong = f"ARCHIVE s-fit-00.zip {'0' * 64} {archive.stat().st_size}"
            self.assertFalse(collect.check(out, wrong, Path(tmp) / "dest2")["ok"])
            self.assertFalse(collect.check(out, line + "\nARCHIVE s-fit-01.zip " + "1" * 64 + " 5", dest)["ok"])
