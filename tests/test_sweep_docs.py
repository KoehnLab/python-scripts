#!/usr/bin/env python3

"""Checks the examples of docs/sweep.md"""

import json
import os
import re
import tempfile
import unittest

from koehnlab.sweep import (
    PlanOptions,
    Templates,
    describe_resources,
    group_by_resources,
    load_hooks,
    parse_sweep,
    plan_sweep,
    write_sweep,
)

docs_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "docs")
examples_dir = os.path.join(docs_dir, "examples")


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestSweepDocs(unittest.TestCase):
    def test_json_blocks_are_valid_sweeps(self):
        blocks = re.findall(
            r"```json\n(.*?)```", read(os.path.join(docs_dir, "sweep.md")), re.S
        )
        self.assertGreaterEqual(len(blocks), 2)
        for block in blocks:
            sweep, problems = parse_sweep(json.loads(block))
            self.assertEqual(problems, [], block)
            skeleton = "".join(
                "{{ %s }}" % key
                for key in sorted({a.key for a in sweep.axes} | set(sweep.derived))
            )
            plan = plan_sweep(sweep, Templates(skeleton or "x"))
            self.assertEqual(plan.problems, [], block)

    def test_derived_snippets_are_valid(self):
        blocks = [
            b
            for b in re.findall(
                r"```text\n(.*?)```", read(os.path.join(docs_dir, "sweep.md")), re.S
            )
            if b.startswith('"')
        ]
        self.assertEqual(len(blocks), 3)
        for block in blocks:
            derived = json.loads("{" + block + "}")
            sweep, problems = parse_sweep(
                {
                    "axes": [
                        {"key": "basis", "values": ["cc-pVDZ"]},
                        {"key": "scf", "values": ["mcscf"]},
                    ],
                    "derived": derived,
                }
            )
            self.assertEqual(problems, [], block)
            plan = plan_sweep(
                sweep, Templates("".join("{{ %s }}" % key for key in derived))
            )
            self.assertEqual(plan.problems, [], block)

    def test_python_example_of_the_api(self):
        sweep, problems = parse_sweep(
            {"axes": [{"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ"]}]}
        )
        plan = plan_sweep(
            sweep, Templates("basis={{ basis }}"), PlanOptions(basename="calc")
        )
        self.assertEqual(
            [case.case_dir for case in plan.cases], ["calc_cc-pVDZ", "calc_cc-pVTZ"]
        )
        self.assertEqual(problems + plan.problems, [])

    def test_example_files(self):
        sweep, problems = parse_sweep(
            json.loads(read(os.path.join(examples_dir, "sweep.json")))
        )
        self.assertEqual(problems, [])
        hooks, hook_problems = load_hooks(os.path.join(examples_dir, "sweep_hooks.py"))
        self.assertEqual(hook_problems, [])
        plan = plan_sweep(
            sweep,
            Templates(
                read(os.path.join(examples_dir, "sweep_skeleton.inp")),
                read(os.path.join(examples_dir, "sweep_run.sh")),
            ),
            hooks=hooks,
        )
        self.assertEqual(plan.problems, [])
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(write_sweep(plan, out).problems, [])

    def test_linked_parameters_example(self):
        text = read(os.path.join(docs_dir, "sweep.md"))
        block = next(
            b for b in re.findall(r"```json\n(.*?)```", text, re.S) if "heavy_atom" in b
        )
        sweep, _ = parse_sweep(json.loads(block))
        plan = plan_sweep(sweep, Templates("{{ basis }} {{ ecp }} {{ heavy_atom }}"))
        self.assertEqual(
            [next(iter(c.files.values())) for c in plan.cases],
            ["def2-SVP none Zn", "def2-TZVP ecp60mdf Hg"],
        )

    def test_qjob_resources_example(self):
        text = read(os.path.join(docs_dir, "sweep.md"))
        block = next(
            b for b in re.findall(r"```json\n(.*?)```", text, re.S) if '"walltime"' in b
        )
        sweep, problems = parse_sweep(json.loads(block))
        self.assertEqual(problems, [])
        plan = plan_sweep(sweep, Templates("x", "#!/bin/sh\n"))
        self.assertEqual(plan.problems, [])
        groups = group_by_resources(plan.cases)
        self.assertEqual([len(g.cases) for g in groups], [2, 2, 1, 1])
        self.assertEqual(
            describe_resources(groups[3].resources), "mem_per_core=20, walltime=3d"
        )


if __name__ == "__main__":
    unittest.main()
