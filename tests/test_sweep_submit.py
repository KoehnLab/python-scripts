#!/usr/bin/env python3

import os
import stat
import subprocess
import tempfile
import unittest
from typing import Any, Dict, List, Optional

from koehnlab.sweep import (
    PlanOptions,
    SUBMIT_ALL_NAME,
    SubmitOptions,
    TASK_SCRIPT_NAME,
    Templates,
    describe_resources,
    group_by_resources,
    parse_sweep,
    plan_sweep,
    write_sweep,
)
from koehnlab.sweep.submit import render_submit_script, render_task_script

SPEC: Dict[str, Any] = {
    "axes": [
        {"key": "basis", "values": ["dz", "tz", "qz"]},
        {"key": "method", "values": ["a", "b"]},
    ],
    "exclude": [{"basis": "qz", "method": "b"}],
    "derived": {
        "mem_per_core": {"from": "basis", "table": {"dz": 4, "tz": 8, "qz": 8}},
        "walltime": {"from": "basis", "table": {"dz": "2h", "tz": "8h", "qz": "1d"}},
    },
}
RUN = "#!/usr/bin/env bash\necho {{ case_dir }} index=$QJOB_ARRAY_INDEX\n> ran.txt\n"


def make_plan(spec: Dict[str, Any] = SPEC, run: Optional[str] = RUN, **options: Any):
    sweep, problems = parse_sweep(spec)
    assert problems == [], problems
    plan = plan_sweep(sweep, Templates("input", run), PlanOptions(**options))
    assert plan.problems == [], plan.problems
    return plan


class TestGrouping(unittest.TestCase):
    def test_groups_by_resources_in_order_of_first_occurrence(self):
        groups = group_by_resources(make_plan().cases)
        self.assertEqual(
            [describe_resources(g.resources) for g in groups],
            [
                "mem_per_core=4, walltime=2h",
                "mem_per_core=8, walltime=8h",
                "mem_per_core=8, walltime=1d",
            ],
        )
        self.assertEqual(
            [[c.case_dir for c in g.cases] for g in groups],
            [["dz_a", "dz_b"], ["tz_a", "tz_b"], ["qz_a"]],
        )

    def test_cases_without_run_script_are_ignored_and_no_resources_is_one_group(self):
        self.assertEqual(group_by_resources(make_plan(run=None).cases), [])
        groups = group_by_resources(
            make_plan({"axes": [{"key": "basis", "values": ["a", "b"]}]}).cases
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(describe_resources(groups[0].resources), "default resources")


class TestRender(unittest.TestCase):
    def test_submit_script(self):
        groups = group_by_resources(make_plan().cases)
        text = render_submit_script(groups, SubmitOptions("calc", max_running=3))
        lines = text.splitlines()
        self.assertEqual(lines[0], "#!/usr/bin/env bash")
        first = (
            text.split("# mem_per_core=4, walltime=2h: 2 case(s)\n")[1]
            .split("\n#")[0]
            .replace(" \\\n    ", " ")
        )
        self.assertEqual(
            first.strip(),
            'qjob submit -m 4 -t 2h -j calc_1 --array 1-2%3 "$@" command --stage=sweep_task.sh --stage=dz_a --stage=dz_b -- ./sweep_task.sh dz_a dz_b',
        )
        # A group with a single case is no array
        self.assertIn(
            'qjob submit -m 8 -t 1d -j calc_3 "$@" command --stage=sweep_task.sh --stage=qz_a -- ./sweep_task.sh qz_a',
            text.replace(" \\\n    ", " "),
        )

    def test_single_group_keeps_the_job_name_and_long_lines_are_wrapped(self):
        sweep, _ = parse_sweep(
            {"axes": [{"key": "n", "range": {"start": 1, "stop": 60, "step": 1}}]}
        )
        plan = plan_sweep(
            sweep,
            Templates("{{ n }}", "#!/bin/sh\n"),
            PlanOptions(basename="calculation"),
        )
        text = render_submit_script(
            group_by_resources(plan.cases), SubmitOptions("calc")
        )
        self.assertIn("-j calc --array 1-60 ", text.replace(" \\\n    ", " "))
        self.assertTrue(all(len(line) <= 150 for line in text.splitlines()))
        self.assertIn(" \\\n    ", text)

    def test_task_script_runs_the_case_selected_by_the_array_index(self):
        self.assertIn("exec ./run\n", render_task_script("run"))
        self.assertIn("exec './my run.sh'\n", render_task_script("my run.sh"))


class TestWriteSubmit(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self._tmp.name, "out")
        self.bin = os.path.join(self._tmp.name, "bin")
        os.makedirs(self.bin)
        self.log = os.path.join(self._tmp.name, "qjob.log")
        stub = os.path.join(self.bin, "qjob")
        with open(
            stub, "w"
        ) as f:  # records the arguments of every call, one argument per line, calls separated by "====="
            f.write(
                '#!/bin/sh\nfor a in "$@"; do echo "$a" >> "%s"; done\necho ===== >> "%s"\n'
                % (self.log, self.log)
            )
        os.chmod(stub, 0o755)

    def tearDown(self):
        self._tmp.cleanup()

    def calls(self) -> List[List[str]]:
        with open(self.log) as f:
            return [
                [a for a in c.split("\n") if a] for c in f.read().split("=====\n") if c
            ]

    def submit(self, *args: str):
        env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ["PATH"])
        return subprocess.run(
            [os.path.join(self.out, SUBMIT_ALL_NAME), *args],
            env=env,
            capture_output=True,
            text=True,
            cwd=self._tmp.name,
        )

    def test_files_are_written_and_executable(self):
        result = write_sweep(make_plan(), self.out)
        self.assertEqual(result.problems, [])
        self.assertEqual(result.submit_script, os.path.join(self.out, SUBMIT_ALL_NAME))
        for name in (SUBMIT_ALL_NAME, TASK_SCRIPT_NAME):
            self.assertTrue(
                os.stat(os.path.join(self.out, name)).st_mode & stat.S_IXUSR, name
            )
            self.assertEqual(
                subprocess.run(["bash", "-n", os.path.join(self.out, name)]).returncode,
                0,
            )

    def test_submit_all_calls_qjob_once_per_group_and_passes_arguments_on(self):
        write_sweep(make_plan(), self.out, submit=SubmitOptions("calc", 2))
        proc = self.submit("-c", "justus2", "--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            calls[0],
            [
                "submit",
                "-m",
                "4",
                "-t",
                "2h",
                "-j",
                "calc_1",
                "--array",
                "1-2%2",
                "-c",
                "justus2",
                "--dry-run",
                "command",
                "--stage=sweep_task.sh",
                "--stage=dz_a",
                "--stage=dz_b",
                "--",
                "./sweep_task.sh",
                "dz_a",
                "dz_b",
            ],
        )

    def test_the_task_script_runs_the_selected_case_in_its_directory(self):
        write_sweep(make_plan(), self.out)
        task = os.path.join(self.out, TASK_SCRIPT_NAME)
        dirs = ["tz_a", "tz_b"]
        for index, expected in (("2", "tz_b"), ("1", "tz_a")):
            proc = subprocess.run(
                [task, *dirs],
                env=dict(os.environ, QJOB_ARRAY_INDEX=index),
                cwd=self.out,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "%s index=%s" % (expected, index))
            self.assertTrue(
                os.path.exists(os.path.join(self.out, expected, "ran.txt"))
            )  # ran in the case directory
        # Without an array index (a job of its own) the first directory is used
        env = {k: v for k, v in os.environ.items() if k != "QJOB_ARRAY_INDEX"}
        proc = subprocess.run(
            [task, "dz_b"], env=env, cwd=self.out, capture_output=True, text=True
        )
        self.assertEqual(proc.stdout.strip(), "dz_b index=")

    def test_failing_task_fails(self):
        write_sweep(
            make_plan(
                {"axes": [{"key": "a", "values": [1]}]}, run="#!/bin/sh\nexit 3\n"
            ),
            self.out,
        )
        proc = subprocess.run(
            [os.path.join(self.out, TASK_SCRIPT_NAME), "1"], cwd=self.out
        )
        self.assertEqual(proc.returncode, 3)

    def test_extend_submits_only_the_new_cases(self):
        spec = {"axes": [{"key": "a", "values": [1, 2], "inactive": ["2"]}]}
        write_sweep(make_plan(spec), self.out)
        spec["axes"][0]["inactive"] = []
        result = write_sweep(make_plan(spec), self.out, extend=True)
        self.assertEqual(result.created, ["2"])
        self.submit()
        calls = self.calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][-2:], ["./sweep_task.sh", "2"])
        self.assertNotIn("1", calls[0][calls[0].index("command") :])

    def test_no_submit_files_without_run_scripts_or_if_disabled(self):
        result = write_sweep(make_plan(run=None), self.out)
        self.assertIsNone(result.submit_script)
        self.assertEqual(
            sorted(os.listdir(self.out)),
            ["dz_a", "dz_b", "qz_a", "sweep.json", "tz_a", "tz_b"],
        )
        out2 = os.path.join(self._tmp.name, "out2")
        result = write_sweep(make_plan(), out2, submit=None)
        self.assertIsNone(result.submit_script)
        self.assertNotIn(SUBMIT_ALL_NAME, os.listdir(out2))
        self.assertNotIn(TASK_SCRIPT_NAME, os.listdir(out2))
        self.assertIn("run_all.sh", os.listdir(out2))

    def test_names_starting_with_a_dash(self):
        sweep, _ = parse_sweep(
            {"axes": [{"key": "r", "range": {"start": -1, "stop": 0, "step": 1}}]}
        )
        plan = plan_sweep(sweep, Templates("{{ r }}", "#!/bin/sh\necho {{ r }}\n"))
        self.assertEqual(write_sweep(plan, self.out).problems, [])
        with open(os.path.join(self.out, SUBMIT_ALL_NAME)) as f:
            self.assertIn("--stage=-1", f.read())
        proc = subprocess.run(
            [os.path.join(self.out, TASK_SCRIPT_NAME), "-1", "0"],
            env=dict(os.environ, QJOB_ARRAY_INDEX="1"),
            cwd=self.out,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.stdout.strip(), "-1")

    def test_resources_are_in_the_manifest(self):
        import json

        write_sweep(make_plan(), self.out)
        with open(os.path.join(self.out, "sweep.json")) as f:
            entries = {e["case_dir"]: e for e in json.load(f)["cases"]}
        self.assertEqual(
            entries["tz_a"]["resources"], {"mem_per_core": "8", "walltime": "8h"}
        )


if __name__ == "__main__":
    unittest.main()
