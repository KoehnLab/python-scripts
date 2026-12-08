#!/usr/bin/env python3

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

script_dir = os.path.dirname(os.path.realpath(__file__))
examples_dir = os.path.join(script_dir, "..", "docs", "examples")

# Load the script as module (the scripts directory is not a package)
_spec = importlib.util.spec_from_file_location(
    "create_sweep", os.path.join(script_dir, "..", "scripts", "create_sweep.py")
)
assert _spec is not None and _spec.loader is not None
create_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(create_sweep)

SPEC = os.path.join(examples_dir, "sweep.json")
SKELETON = os.path.join(examples_dir, "sweep_skeleton.inp")
RUN = os.path.join(examples_dir, "sweep_run.sh")
HOOKS = os.path.join(examples_dir, "sweep_hooks.py")


class TestCreateSweepScript(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.out = os.path.join(self.dir, "out")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name: str, content: str) -> str:
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def run_script(self, *args: str):
        """Returns (exit code, stdout, stderr)"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = create_sweep.main(list(args))
            except SystemExit as e:  # argparse errors
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_creates_the_example_sweep(self):
        code, out, err = self.run_script(
            "-s", SPEC, "-i", SKELETON, "-r", RUN, "-o", self.out, "--basename", "calc"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("Created 10 case(s)", out)
        self.assertEqual(
            sorted(d for d in os.listdir(self.out) if d.startswith("calc_cc-pVTZ")),
            [
                "calc_cc-pVTZ_mcscf_mrcc42",
                "calc_cc-pVTZ_mcscf_mrcc44",
                "calc_cc-pVTZ_rhf_ccsd",
                "calc_cc-pVTZ_rhf_cic",
            ],
        )
        with open(
            os.path.join(
                self.out, "calc_cc-pVTZ_mcscf_mrcc42", "calc_cc-pVTZ_mcscf_mrcc42.inp"
            )
        ) as f:
            self.assertEqual(
                f.read(),
                "memory,800,m\nnosym\n\nbasis=cc-pVTZ\n\n{mcscf; maxit,80}\n{cmrcc,max_en=4,max_res=2}\n\n"
                "! Estimated runtime: 15 h, disk space: 50 GB\n! This file is called calc_cc-pVTZ_mcscf_mrcc42.inp\n",
            )
        with open(os.path.join(self.out, "sweep.json")) as f:
            self.assertEqual(len(json.load(f)["cases"]), 10)

    def test_dry_run_writes_nothing(self):
        code, out, err = self.run_script(
            "-s", SPEC, "-i", SKELETON, "-o", self.out, "-n"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("cc-pVDZ_rhf_ccsd\n", out)
        self.assertIn("memory = 100", out)
        self.assertIn("10 case(s)", out)
        self.assertFalse(os.path.exists(self.out))

    def test_hooks_aux_dir_and_naming_options(self):
        aux = os.path.join(self.dir, "aux")
        os.makedirs(aux)
        with open(os.path.join(aux, "geometry.xyz"), "w") as f:
            f.write("1\n\nHe 0 0 0\n")
        skeleton = self.write("skel.txt", "{{ basis }} {{ memory_bytes }}")
        code, out, err = self.run_script(
            "-s",
            SPEC,
            "-i",
            skeleton,
            "-o",
            self.out,
            "--hooks",
            HOOKS,
            "--aux-dir",
            aux,
            "--input-extension",
            ".com",
            "-r",
            RUN,
            "--run-script-name",
            "start",
        )
        self.assertEqual(code, 0, err)
        # The hook removes the cc-pVDZ mcscf cases (10 - 2) and adds memory_bytes
        self.assertEqual(
            len(
                [
                    d
                    for d in os.listdir(self.out)
                    if os.path.isdir(os.path.join(self.out, d))
                ]
            ),
            8,
        )
        self.assertFalse(os.path.exists(os.path.join(self.out, "cc-pVDZ_mcscf_mrcc42")))
        case = os.path.join(self.out, "cc-pVDZ_rhf_ccsd")
        self.assertEqual(
            sorted(os.listdir(case)), ["cc-pVDZ_rhf_ccsd.com", "geometry.xyz", "start"]
        )
        with open(os.path.join(case, "cc-pVDZ_rhf_ccsd.com")) as f:
            self.assertEqual(f.read(), "cc-pVDZ %d" % (100 * 8 * 1024 * 1024))
        self.assertTrue(os.access(os.path.join(case, "start"), os.X_OK))
        self.assertIn("Warning: The parameter 'scf' is not used", err)

    def test_extend(self):
        spec = {"axes": [{"key": "a", "values": [1, 2]}]}
        path = self.write("spec.json", json.dumps(spec))
        skeleton = self.write("skel.txt", "{{ a }}")
        self.assertEqual(
            self.run_script("-s", path, "-i", skeleton, "-o", self.out)[0], 0
        )
        # Without --extend existing cases are an error
        code, _, err = self.run_script("-s", path, "-i", skeleton, "-o", self.out)
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)
        spec["axes"][0]["values"].append(3)
        path = self.write("spec.json", json.dumps(spec))
        code, out, err = self.run_script(
            "-s", path, "-i", skeleton, "-o", self.out, "--extend"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Created 1 case(s)", out)
        self.assertIn("Skipped 2 existing", out)

    def test_submit_script_options(self):
        code, out, err = self.run_script(
            "-s",
            SPEC,
            "-i",
            SKELETON,
            "-r",
            RUN,
            "-o",
            self.out,
            "--basename",
            "calc",
            "--max-running",
            "2",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("submit_all.sh", out)
        with open(os.path.join(self.out, "submit_all.sh")) as f:
            content = f.read().replace(" \\\n    ", " ")
        self.assertEqual(
            len([l for l in content.splitlines() if l.startswith("qjob submit")]), 3
        )  # one array per basis set (the memory differs)
        self.assertIn("-m 4 -t 2h -j calc_1 --array 1-4%2 ", content)
        self.assertTrue(os.access(os.path.join(self.out, "sweep_task.sh"), os.X_OK))

        # --job-name, and --no-submit-script
        out2 = os.path.join(self.dir, "out2")
        self.run_script(
            "-s", SPEC, "-i", SKELETON, "-r", RUN, "-o", out2, "--job-name", "study"
        )
        with open(os.path.join(out2, "submit_all.sh")) as f:
            self.assertIn("-j study_1 ", f.read())
        out3 = os.path.join(self.dir, "out3")
        code, out, _ = self.run_script(
            "-s", SPEC, "-i", SKELETON, "-r", RUN, "-o", out3, "--no-submit-script"
        )
        self.assertEqual(code, 0)
        self.assertNotIn("submit_all.sh", os.listdir(out3))
        self.assertNotIn("qjob", out)

    def test_no_submit_script_without_run_skeleton_and_dry_run_lists_the_arrays(self):
        self.assertEqual(
            self.run_script("-s", SPEC, "-i", SKELETON, "-o", self.out)[0], 0
        )
        self.assertNotIn("submit_all.sh", os.listdir(self.out))
        code, out, _ = self.run_script("-s", SPEC, "-i", SKELETON, "-r", RUN, "-n")
        self.assertEqual(code, 0)
        self.assertIn(
            "Job arrays in submit_all.sh: 4 x mem_per_core=4, walltime=2h; 4 x mem_per_core=8, walltime=8h; 2 x mem_per_core=20, walltime=1d",
            out,
        )
        self.assertEqual(
            self.run_script(
                "-s", SPEC, "-i", SKELETON, "-r", RUN, "--max-running", "0"
            )[0],
            2,
        )

    def test_all_option_ignores_inactive_markings(self):
        spec = self.write(
            "spec.json",
            json.dumps(
                {"axes": [{"key": "a", "values": [1, 2, 3], "inactive": ["3"]}]}
            ),
        )
        skeleton = self.write("skel.txt", "{{ a }}")
        code, out, err = self.run_script(
            "-s", spec, "-i", skeleton, "-o", self.out, "-n"
        )
        self.assertEqual((code, out.splitlines()[-1]), (0, "2 case(s)"))
        self.assertIn("left out 3", err)
        code, out, err = self.run_script(
            "-s", spec, "-i", skeleton, "-o", self.out, "-n", "--all"
        )
        self.assertEqual((code, out.splitlines()[-1], err), (0, "3 case(s)", ""))

    def test_problems_give_exit_code_1_and_write_nothing(self):
        skeleton = self.write("skel.txt", "{{ typo }}")
        code, out, err = self.run_script("-s", SPEC, "-i", skeleton, "-o", self.out)
        self.assertEqual(code, 1)
        self.assertIn("typo", err)
        self.assertFalse(os.path.exists(self.out))

        bad_spec = self.write("bad.json", json.dumps({"axes": [{"key": "a"}]}))
        code, _, err = self.run_script("-s", bad_spec, "-i", skeleton, "-o", self.out)
        self.assertEqual(code, 1)
        self.assertIn("bad.json", err)

        self.assertEqual(
            self.run_script(
                "-s", os.path.join(self.dir, "missing.json"), "-i", skeleton
            )[0],
            1,
        )
        broken = self.write("broken.json", "{")
        self.assertEqual(self.run_script("-s", broken, "-i", skeleton)[0], 1)
        self.assertEqual(
            self.run_script("-s", SPEC, "-i", os.path.join(self.dir, "missing.txt"))[0],
            1,
        )
        self.assertEqual(
            self.run_script(
                "-s",
                SPEC,
                "-i",
                SKELETON,
                "--hooks",
                os.path.join(self.dir, "missing.py"),
            )[0],
            1,
        )

    def test_required_arguments(self):
        code, _, err = self.run_script("-i", SKELETON)
        self.assertEqual(code, 2)
        self.assertIn("--spec", err)


if __name__ == "__main__":
    unittest.main()
