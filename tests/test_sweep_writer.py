#!/usr/bin/env python3

import json
import os
import stat
import subprocess
import tempfile
import unittest
from typing import Any, Optional

from koehnlab.sweep import (
    Hooks,
    MANIFEST_NAME,
    PlanOptions,
    RUN_ALL_NAME,
    Templates,
    load_manifest,
    parse_sweep,
    plan_sweep,
    write_sweep,
)

SPEC = {
    "axes": [
        {"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ", "cc-pVQZ"]},
        {
            "key": "scf",
            "choices": [
                {"name": "rhf", "value": "{rhf; maxit,100}"},
                {"name": "mcscf", "value": "{mcscf; maxit,80}"},
            ],
        },
        {"key": "corr", "when": {"scf": "rhf"}, "values": ["ccsd", "cic"]},
        {
            "key": "corr",
            "when": {"scf": "mcscf"},
            "choices": [{"name": "mrcc42", "value": "{cmrcc,max_en=4,max_res=2}"}],
        },
    ],
    "exclude": [{"basis": "cc-pVQZ", "scf": "mcscf"}],
    "derived": {
        "memory": {
            "from": "basis",
            "table": {"cc-pVDZ": 100, "cc-pVTZ": 800, "cc-pVQZ": 2000},
        },
        "runtime": {
            "product": [
                {"from": "basis", "table": {"cc-pVDZ": 1, "cc-pVTZ": 5, "cc-pVQZ": 18}},
                {"from": "corr", "table": {"cic": 3}, "default": 1},
            ]
        },
    },
}
INPUT = "memory,{{memory}},m\nbasis={{basis}}\n{{scf}}\n{{corr}}\n! {{input_file}} #{{case_index}} {{runtime}} h\n"
RUN = "#!/usr/bin/env bash\necho {{case_dir}} {{memory}}\n"


def make_plan(spec=SPEC, input: str = INPUT, run: Optional[str] = RUN, **options: Any):
    sweep, problems = parse_sweep(spec)
    assert problems == [], problems
    return plan_sweep(sweep, Templates(input, run), PlanOptions(**options))


class TestSweepPlan(unittest.TestCase):
    def test_cases_files_and_derived_values(self):
        plan = make_plan(basename="base")
        self.assertEqual(plan.problems, [])
        names = [c.case_dir for c in plan.cases]
        # 3 bases x (2 rhf + 1 mcscf), without cc-pVQZ/mcscf
        self.assertEqual(len(names), 8)
        self.assertEqual(names[0], "base_cc-pVDZ_rhf_ccsd")
        self.assertNotIn("base_cc-pVQZ_mcscf_mrcc42", names)
        first = plan.cases[0]
        self.assertEqual(first.parameters["memory"], 100)
        self.assertEqual(
            first.files["base_cc-pVDZ_rhf_ccsd.inp"],
            "memory,100,m\nbasis=cc-pVDZ\n{rhf; maxit,100}\nccsd\n! base_cc-pVDZ_rhf_ccsd.inp #0 1 h\n",
        )
        self.assertEqual(
            first.files["run"], "#!/usr/bin/env bash\necho base_cc-pVDZ_rhf_ccsd 100\n"
        )
        self.assertEqual(first.executable, ["run"])
        self.assertEqual(plan.cases[1].parameters["runtime"], 3)
        self.assertEqual(
            plan.cases[1].files["base_cc-pVDZ_rhf_cic.inp"].splitlines()[-1],
            "! base_cc-pVDZ_rhf_cic.inp #1 3 h",
        )

    def test_no_basename_and_options(self):
        plan = make_plan(input_extension=".com", run_script_name="start")
        self.assertEqual(plan.cases[0].case_dir, "cc-pVDZ_rhf_ccsd")
        self.assertEqual(sorted(plan.cases[0].files), ["cc-pVDZ_rhf_ccsd.com", "start"])

    def test_unused_parameters_are_warned_about(self):
        plan = make_plan(input="{{basis}} {{memory}}", run=None)
        self.assertEqual(plan.problems, [])
        self.assertEqual(
            sorted(w.split("'")[1] for w in plan.warnings), ["corr", "runtime", "scf"]
        )

    def test_unknown_placeholders_are_problems(self):
        plan = make_plan(input=INPUT + "{{typo}}")
        self.assertEqual(len(plan.problems), 1)
        self.assertIn("typo", plan.problems[0])
        self.assertIn("all cases", plan.problems[0])

    def test_invalid_placeholders_are_problems(self):
        plan = make_plan(input=INPUT + "{{ not a key }}")
        self.assertEqual(len(plan.problems), 1)
        self.assertIn("{{ not a key }}", plan.problems[0])
        self.assertIn("not a valid placeholder", plan.problems[0])
        self.assertTrue(make_plan(input=INPUT, run="{{ a-b }}").problems)

    def test_placeholder_that_only_exists_for_some_cases(self):
        spec = {
            "axes": [
                {"key": "a", "values": ["x", "y"]},
                {"key": "b", "when": {"a": "x"}, "values": [1]},
            ]
        }
        plan = make_plan(spec, input="{{a}} {{b}}", run=None)
        self.assertEqual(len(plan.problems), 1)
        self.assertIn("1 case(s)", plan.problems[0])
        self.assertIn("'y'", plan.problems[0])

    def test_directory_collision(self):
        spec = {
            "axes": [{"key": "a", "values": [1]}],
            "include": [{"name": "1", "parameters": {"a": 5}}],
        }
        plan = make_plan(spec, input="{{a}}", run=None)
        self.assertTrue(any("directory '1'" in p for p in plan.problems))

    def test_missing_table_entry_is_a_problem(self):
        spec = {
            "axes": [{"key": "a", "values": ["x"]}],
            "derived": {"m": {"from": "a", "table": {"y": 1}}},
        }
        plan = make_plan(spec, input="{{a}}{{m}}", run=None)
        self.assertTrue(any("cannot derive 'm'" in p for p in plan.problems))

    def test_derived_clashing_with_parameter(self):
        spec = {
            "axes": [{"key": "a", "values": ["x"]}],
            "derived": {"a": {"rules": [{"value": 1}]}},
        }
        plan = make_plan(spec, input="{{a}}", run=None)
        self.assertTrue(any("clashes" in p for p in plan.problems))

    def test_resources_are_the_parameters_with_reserved_names(self):
        spec = {
            "axes": [
                {"key": "basis", "values": ["dz", "tz"]},
                {"key": "cores", "values": [4]},
            ],
            "derived": {
                "mem_per_core": {"from": "basis", "table": {"dz": 4, "tz": 8.5}},
                "walltime": {"from": "basis", "table": {"dz": "2h", "tz": "1d"}},
            },
        }
        plan = make_plan(spec, input="{{basis}}", run=None)
        self.assertEqual(plan.problems, [])
        self.assertEqual(
            plan.cases[0].resources,
            {"cores": "4", "mem_per_core": "4", "walltime": "2h"},
        )
        self.assertEqual(
            plan.cases[1].resources,
            {"cores": "4", "mem_per_core": "8.5", "walltime": "1d"},
        )
        self.assertEqual(plan.warnings, [])  # resources need not appear in a template

    def test_resources_that_are_not_defined_are_left_out(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": [1]}]}, input="{{a}}", run=None
        )
        self.assertEqual(plan.cases[0].resources, {})

    def test_invalid_resource_values(self):
        for value in ["", "2 h", "-n", True, [1], None]:
            spec = {
                "axes": [{"key": "a", "values": [1]}],
                "include": [{"name": "c", "parameters": {"walltime": value}}],
            }
            plan = make_plan(spec, input="{{a}}", run=None)
            self.assertTrue(any("'walltime'" in p for p in plan.problems), value)

    def test_invalid_options(self):
        self.assertTrue(make_plan(basename="a/b").problems)
        self.assertTrue(make_plan(run_script_name="../x").problems)

    def test_everything_excluded(self):
        spec = {"axes": [{"key": "a", "values": [1]}], "exclude": [{"a": 1}]}
        self.assertTrue(make_plan(spec, input="{{a}}", run=None).problems)

    def test_hooks(self):
        sweep, _ = parse_sweep({"axes": [{"key": "n", "values": [1, 2, 3]}]})

        def derive(p):
            return {"double": 2 * p["n"]}

        def exclude(p):
            return p["double"] == 4

        plan = plan_sweep(sweep, Templates("{{double}}"), hooks=Hooks(derive, exclude))
        self.assertEqual(plan.problems, [])
        self.assertEqual([c.case_dir for c in plan.cases], ["1", "3"])
        self.assertEqual(plan.cases[1].files["3.inp"], "6")

    def test_names_used_only_in_template_file_names_are_not_unused(self):
        from koehnlab.sweep import TemplateDirectory, TemplateFile

        sweep, _ = parse_sweep({"axes": [{"key": "x", "values": ["a"]}]})
        directory = TemplateDirectory(
            [TemplateFile("run_{{ x }}.sh", "/nowhere", "text")]
        )
        plan = plan_sweep(sweep, Templates(directory=directory))
        self.assertEqual((plan.problems, plan.warnings), ([], []))

    def test_hook_keys_must_be_valid_parameter_names(self):
        sweep, _ = parse_sweep({"axes": [{"key": "n", "values": [1]}]})
        for key in ["case_dir", "my key"]:
            plan = plan_sweep(
                sweep,
                Templates("{{n}}"),
                hooks=Hooks(derive=lambda p, key=key: {key: 1}),
            )
            self.assertEqual(len(plan.problems), 1, key)

    def test_invalid_run_script_names(self):
        for name in ["", ".", "..", "a/b"]:
            self.assertTrue(make_plan(run_script_name=name).problems, name)

    def test_hook_problems_are_reported(self):
        sweep, _ = parse_sweep({"axes": [{"key": "n", "values": [1]}]})
        for hooks in [
            Hooks(derive=lambda p: {"x": 1 / 0}),
            Hooks(derive=lambda p: {"n": 2}),
            Hooks(derive=lambda p: [1]),  # type: ignore
            Hooks(exclude=lambda p: p["missing"]),
        ]:
            plan = plan_sweep(sweep, Templates("{{n}}"), hooks=hooks)
            self.assertEqual(len(plan.problems), 1, hooks)


class TestSweepWriter(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, "out")

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_cases_manifest_and_run_all(self):
        plan = make_plan(basename="base")
        result = write_sweep(plan, self.dir)
        self.assertEqual(result.problems, [])
        self.assertEqual(len(result.created), 8)
        case = os.path.join(self.dir, "base_cc-pVTZ_rhf_cic")
        self.assertEqual(sorted(os.listdir(case)), ["base_cc-pVTZ_rhf_cic.inp", "run"])
        self.assertTrue(os.stat(os.path.join(case, "run")).st_mode & stat.S_IXUSR)
        self.assertFalse(
            os.stat(os.path.join(case, "base_cc-pVTZ_rhf_cic.inp")).st_mode
            & stat.S_IXUSR
        )

        manifest, problems = load_manifest(self.dir)
        self.assertEqual(problems, [])
        self.assertEqual(len(manifest), 8)
        entry = next(e for e in manifest if e["case_dir"] == "base_cc-pVTZ_rhf_cic")
        self.assertEqual(
            entry["labels"], {"basis": "cc-pVTZ", "scf": "rhf", "corr": "cic"}
        )
        self.assertEqual(entry["parameters"]["memory"], 800)
        self.assertEqual(entry["parameters"]["scf"], "{rhf; maxit,100}")
        self.assertEqual(entry["resources"], {})

        # The master script really runs all cases
        out = subprocess.run(
            [os.path.join(self.dir, RUN_ALL_NAME)], capture_output=True, text=True
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(len(out.stdout.splitlines()), 8)
        self.assertEqual(out.stdout.splitlines()[0], "base_cc-pVDZ_rhf_ccsd 100")

    def test_run_all_reports_failures_and_continues(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": ["ok", "bad", "ok2"]}]},
            input="x",
            run="#!/usr/bin/env bash\necho {{a}}\n[ {{a}} != bad ]\n",
        )
        write_sweep(plan, self.dir)
        out = subprocess.run(
            [os.path.join(self.dir, RUN_ALL_NAME)], capture_output=True, text=True
        )
        self.assertEqual(out.returncode, 1)
        self.assertEqual(out.stdout.split(), ["ok", "bad", "ok2"])
        self.assertIn("bad", out.stderr)

    def test_no_run_script_no_run_all(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": [1]}]}, input="{{a}}", run=None
        )
        write_sweep(plan, self.dir)
        self.assertEqual(sorted(os.listdir(self.dir)), ["1", MANIFEST_NAME])

    def test_nothing_is_written_if_the_plan_has_problems(self):
        plan = make_plan(input=INPUT + "{{typo}}")
        result = write_sweep(plan, self.dir)
        self.assertTrue(result.problems)
        self.assertFalse(os.path.exists(self.dir))

    def test_existing_case_is_an_error_without_extend_and_nothing_is_written(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": [1, 2]}]}, input="{{a}}", run=None
        )
        os.makedirs(os.path.join(self.dir, "2"))
        result = write_sweep(plan, self.dir)
        self.assertEqual(len(result.problems), 1)
        self.assertEqual(os.listdir(self.dir), ["2"])  # "1" was not created either

    def test_extend_only_creates_new_cases_and_keeps_the_manifest(self):
        spec = {"axes": [{"key": "a", "values": [1, 2]}]}
        write_sweep(make_plan(spec, input="{{a}}", run="#!/bin/sh\n"), self.dir)
        marker = os.path.join(self.dir, "1", "result.out")
        with open(marker, "w") as f:
            f.write("keep")

        spec["axes"][0]["values"] = [1, 2, 3]
        result = write_sweep(
            make_plan(spec, input="{{a}}", run="#!/bin/sh\n"), self.dir, extend=True
        )
        self.assertEqual(result.problems, [])
        self.assertEqual(result.created, ["3"])
        self.assertEqual(result.skipped, ["1", "2"])
        self.assertEqual(result.warnings, [])
        self.assertTrue(os.path.exists(marker))
        manifest, _ = load_manifest(self.dir)
        self.assertEqual([e["case_dir"] for e in manifest], ["1", "2", "3"])
        with open(os.path.join(self.dir, RUN_ALL_NAME)) as f:
            content = f.read()
        self.assertIn("    3\n", content)
        self.assertNotIn("    1\n", content)

    def test_start_with_a_subset_and_add_the_rest_later(self):
        spec = {
            "axes": [
                {"key": "a", "values": ["x", "y"]},
                {"key": "b", "values": [1, 2, 3], "inactive": ["2", "3"]},
            ]
        }
        plan = make_plan(spec, input="{{a}}{{b}}", run=None)
        self.assertEqual([c.case_dir for c in plan.cases], ["x_1", "y_1"])
        self.assertEqual(plan.warnings, ["Axis 'b': left out 2, 3 (inactive)"])
        write_sweep(plan, self.dir)

        del spec["axes"][1]["inactive"]
        result = write_sweep(
            make_plan(spec, input="{{a}}{{b}}", run=None), self.dir, extend=True
        )
        self.assertEqual(result.created, ["x_2", "x_3", "y_2", "y_3"])
        self.assertEqual(result.warnings, [])

        # The option makes the plan ignore the markings
        spec["axes"][1]["inactive"] = ["3"]
        sweep, _ = parse_sweep(spec)
        self.assertEqual(
            len(
                plan_sweep(
                    sweep, Templates("{{a}}{{b}}"), PlanOptions(include_inactive=True)
                ).cases
            ),
            6,
        )

    def test_extend_warns_about_changed_parameters_and_unrecorded_cases(self):
        write_sweep(
            make_plan(
                {"axes": [{"key": "a", "choices": [{"name": "x", "value": 1}]}]},
                input="{{a}}",
                run=None,
            ),
            self.dir,
        )
        changed = make_plan(
            {"axes": [{"key": "a", "choices": [{"name": "x", "value": 2}]}]},
            input="{{a}}",
            run=None,
        )
        result = write_sweep(changed, self.dir, extend=True)
        self.assertEqual(result.created, [])
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("different parameters", result.warnings[0])
        os.mkdir(os.path.join(self.dir, "y"))
        result = write_sweep(
            make_plan(
                {"axes": [{"key": "a", "values": ["y"]}]}, input="{{a}}", run=None
            ),
            self.dir,
            extend=True,
        )
        self.assertIn("not recorded", result.warnings[0])

    def test_a_failing_case_is_cleaned_up_and_the_completed_ones_are_recorded(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": ["x", "y", "z"]}]}, input="{{a}}", run=None
        )
        plan.cases[1].copies["file"] = os.path.join(
            self.dir, "does_not_exist"
        )  # copying this fails
        result = write_sweep(plan, self.dir)
        self.assertEqual(len(result.problems), 1)
        self.assertEqual(result.created, ["x"])
        manifest, _ = load_manifest(self.dir)
        self.assertEqual([e["case_dir"] for e in manifest], ["x"])
        self.assertFalse(
            os.path.exists(os.path.join(self.dir, "y"))
        )  # no half-written case
        self.assertFalse(os.path.exists(os.path.join(self.dir, "z")))

    def test_aux_files_are_copied_recursively_and_generated_files_win(self):
        aux = os.path.join(self._tmp.name, "aux")
        os.makedirs(os.path.join(aux, "sub"))
        with open(os.path.join(aux, "sub", "data.txt"), "w") as f:
            f.write("data")
        with open(os.path.join(aux, "1.inp"), "w") as f:
            f.write("old")
        plan = make_plan(
            {"axes": [{"key": "a", "values": [1]}]}, input="new {{a}}", run=None
        )
        result = write_sweep(plan, self.dir, aux_dir=aux)
        self.assertEqual(result.problems, [])
        with open(os.path.join(self.dir, "1", "sub", "data.txt")) as f:
            self.assertEqual(f.read(), "data")
        with open(os.path.join(self.dir, "1", "1.inp")) as f:
            self.assertEqual(f.read(), "new 1")

    def test_missing_aux_dir_and_broken_manifest_are_problems(self):
        plan = make_plan(
            {"axes": [{"key": "a", "values": [1]}]}, input="{{a}}", run=None
        )
        self.assertTrue(
            write_sweep(
                plan, self.dir, aux_dir=os.path.join(self._tmp.name, "nope")
            ).problems
        )
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, MANIFEST_NAME), "w") as f:
            f.write("{not json")
        result = write_sweep(plan, self.dir)
        self.assertEqual(len(result.problems), 1)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "1")))

    def test_manifest_is_valid_json_for_non_json_values(self):
        sweep, _ = parse_sweep({"include": [{"name": "c", "parameters": {"x": {1}}}]})
        plan = plan_sweep(sweep, Templates("{{x}}"))
        self.assertEqual(write_sweep(plan, self.dir).problems, [])
        with open(os.path.join(self.dir, MANIFEST_NAME)) as f:
            self.assertEqual(json.load(f)["cases"][0]["parameters"], {"x": "{1}"})


if __name__ == "__main__":
    unittest.main()
