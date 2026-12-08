#!/usr/bin/env python3

import contextlib
import importlib.util
import io
import os
import stat
import tempfile
import unittest
from typing import Union

from koehnlab.sweep import (
    PlanOptions,
    Templates,
    parse_sweep,
    plan_sweep,
    read_template_directory,
    write_sweep,
)

script_dir = os.path.dirname(os.path.realpath(__file__))
turbomole_dir = os.path.join(script_dir, "..", "docs", "examples", "sweep_turbomole")

_spec = importlib.util.spec_from_file_location(
    "create_sweep", os.path.join(script_dir, "..", "scripts", "create_sweep.py")
)
assert _spec is not None and _spec.loader is not None
create_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(create_sweep)

BINARY = bytes([0, 159, 146, 150, 255])


class TemplateDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.template = os.path.join(self.dir, "template")
        self.out = os.path.join(self.dir, "out")

    def tearDown(self):
        self._tmp.cleanup()

    def put(
        self, relative: str, content: Union[str, bytes], executable: bool = False
    ) -> str:
        path = os.path.join(self.template, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(content, bytes):
            with open(path, "wb") as f:
                f.write(content)
        else:
            with open(path, "w", newline="") as f:
                f.write(content)
        if executable:
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def sweep(self, values=("a", "b")):
        sweep, problems = parse_sweep({"axes": [{"key": "x", "values": list(values)}]})
        assert problems == []
        return sweep

    def plan(self, no_render=(), **options):
        directory, problems = read_template_directory(self.template, no_render)
        self.assertEqual(problems, [])
        return plan_sweep(
            self.sweep(), Templates(directory=directory), PlanOptions(**options)
        )


class TestReadTemplateDirectory(TemplateDirTestCase):
    def test_reads_text_binary_subdirectories_and_executables(self):
        self.put("control", "x={{ x }}\r\n")
        self.put("sub/deep/data", "text")
        self.put("blob.bin", BINARY)
        self.put("run.sh", "#!/bin/sh\n", executable=True)
        os.makedirs(os.path.join(self.template, "empty"))
        directory, problems = read_template_directory(self.template)
        self.assertEqual(problems, [])
        files = {f.path: f for f in directory.files}
        self.assertEqual(
            sorted(files), ["blob.bin", "control", "run.sh", "sub/deep/data"]
        )
        self.assertEqual(
            files["control"].text, "x={{ x }}\r\n"
        )  # line endings are kept
        self.assertIsNone(files["blob.bin"].text)
        self.assertTrue(files["run.sh"].executable)
        self.assertFalse(files["control"].executable)
        self.assertEqual(sorted(directory.directories), ["empty", "sub", "sub/deep"])

    def test_no_render_patterns_match_path_and_name(self):
        self.put("a.txt", "{{ x }}")
        self.put("sub/b.dat", "{{ x }}")
        self.put("sub/c.txt", "{{ x }}")
        directory, _ = read_template_directory(self.template, ["*.dat", "a.txt"])
        self.assertEqual(
            {f.path: f.text is None for f in directory.files},
            {"a.txt": True, "sub/b.dat": True, "sub/c.txt": False},
        )

    def test_problems_are_reported(self):
        self.assertEqual(
            len(read_template_directory(os.path.join(self.dir, "missing"))[1]), 1
        )
        self.put("ok", "x")
        os.symlink(
            os.path.join(self.dir, "nowhere"), os.path.join(self.template, "broken")
        )
        _, problems = read_template_directory(self.template)
        self.assertEqual(len(problems), 1)
        self.assertIn("broken", problems[0])

    def test_symbolic_link_to_a_directory_is_reported(self):
        self.put("ok", "x")
        os.makedirs(os.path.join(self.dir, "elsewhere"))
        os.symlink(
            os.path.join(self.dir, "elsewhere"), os.path.join(self.template, "linked")
        )
        _, problems = read_template_directory(self.template)
        self.assertEqual(len(problems), 1)
        self.assertIn("linked", problems[0])


class TestPlanTemplateDirectory(TemplateDirTestCase):
    def test_renders_contents_and_names(self):
        self.put("control", "x={{ x }} in {{ case_dir }}\n")
        self.put("basis_{{ x }}/file_{{ x }}.txt", "{{ basename }}|{{ case_index }}")
        plan = self.plan(basename="calc")
        self.assertEqual(plan.problems, [])
        first = plan.cases[0]
        self.assertEqual(first.files["control"], "x=a in calc_a\n")
        self.assertEqual(first.files["basis_a/file_a.txt"], "calc|0")
        self.assertEqual(plan.cases[1].files["basis_b/file_b.txt"], "calc|1")
        self.assertEqual(first.directories, ["basis_a"])
        self.assertIsNone(first.run_script)

    def test_binary_files_are_copied_unchanged_and_executable_flag_kept(self):
        source = self.put("blob.bin", BINARY)
        self.put("go.sh", "echo {{ x }}", executable=True)
        plan = self.plan()
        self.assertEqual(plan.cases[0].copies, {"blob.bin": source})
        self.assertEqual(plan.cases[0].executable, ["go.sh"])

    def test_combined_with_skeleton_and_run_script(self):
        self.put("control", "{{ x }}")
        directory, _ = read_template_directory(self.template)
        plan = plan_sweep(
            self.sweep(),
            Templates("input {{ x }}", "run {{ x }}", directory),
            PlanOptions(basename="c"),
        )
        self.assertEqual(plan.problems, [])
        self.assertEqual(sorted(plan.cases[0].files), ["c_a.inp", "control", "run"])
        self.assertEqual(plan.cases[0].run_script, "run")

    def test_unknown_placeholders_are_reported_with_their_origin(self):
        self.put("control", "{{ typo }}")
        self.put("{{ nothing }}.txt", "x")
        plan = self.plan()
        self.assertEqual(len(plan.problems), 2)
        self.assertTrue(
            any("template file 'control'" in p and "typo" in p for p in plan.problems)
        )
        self.assertTrue(any("name '{{ nothing }}.txt'" in p for p in plan.problems))

    def test_invalid_placeholders_in_files_and_names(self):
        self.put("control", "{{ not a key }}")
        self.put("{{ x y }}.txt", "x")
        plan = self.plan()
        self.assertEqual(len(plan.problems), 2)
        self.assertTrue(
            any(
                "template file 'control'" in p and "{{ not a key }}" in p
                for p in plan.problems
            )
        )
        self.assertTrue(any("name '{{ x y }}.txt'" in p for p in plan.problems))

    def test_colliding_and_invalid_names(self):
        self.put("{{ x }}.inp", "x")
        directory, _ = read_template_directory(self.template)
        plan = plan_sweep(self.sweep(), Templates("input", None, directory))
        self.assertTrue(any("several files" in p for p in plan.problems))

        spec, _ = parse_sweep(
            {"include": [{"name": "c", "parameters": {"x": "../up"}}]}
        )
        plan = plan_sweep(spec, Templates(directory=directory))
        self.assertTrue(any("invalid path component" in p for p in plan.problems))

    def test_nothing_to_generate(self):
        plan = plan_sweep(self.sweep(), Templates())
        self.assertEqual(len(plan.problems), 1)

    def test_unused_parameter_warning_considers_template_files(self):
        self.put("control", "{{ x }}")
        self.assertEqual(self.plan().warnings, [])


class TestWriteTemplateDirectory(TemplateDirTestCase):
    def test_writes_the_tree(self):
        self.put("control", "x={{ x }}\r\n")
        self.put("sub/{{ x }}.dat", "{{ x }}")
        self.put("blob.bin", BINARY)
        self.put("run.sh", "#!/bin/sh\n", executable=True)
        os.makedirs(os.path.join(self.template, "empty_{{ x }}"))
        result = write_sweep(self.plan(), self.out)
        self.assertEqual(result.problems, [])
        case = os.path.join(self.out, "b")
        self.assertEqual(
            sorted(os.listdir(case)),
            ["blob.bin", "control", "empty_b", "run.sh", "sub"],
        )
        with open(os.path.join(case, "control"), "rb") as f:
            self.assertEqual(f.read(), b"x=b\r\n")
        with open(os.path.join(case, "blob.bin"), "rb") as f:
            self.assertEqual(f.read(), BINARY)
        with open(os.path.join(case, "sub", "b.dat")) as f:
            self.assertEqual(f.read(), "b")
        self.assertTrue(os.access(os.path.join(case, "run.sh"), os.X_OK))
        self.assertFalse(os.access(os.path.join(case, "control"), os.X_OK))
        self.assertTrue(os.access(os.path.join(self.out, "a", "blob.bin"), os.R_OK))
        # No run script, so no run_all.sh
        self.assertEqual(sorted(os.listdir(self.out)), ["a", "b", "sweep.json"])


class TestScriptTemplateDir(TemplateDirTestCase):
    def run_script(self, *args: str):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = create_sweep.main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_turbomole_example(self):
        code, out, err = self.run_script(
            "-s",
            os.path.join(turbomole_dir, "sweep.json"),
            "-t",
            os.path.join(turbomole_dir, "template"),
            "-o",
            self.out,
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Created 8 case(s)", out)
        case = os.path.join(self.out, "b3-lyp_def2-TZVP_loose")
        with open(os.path.join(case, "control")) as f:
            self.assertEqual(
                f.read(),
                "$title\nb3-lyp / def2-TZVP\n$symmetry c1\n$atoms\n    basis = he def2-TZVP\n$scfconv 6\n$dft\n    functional b3-lyp\n$end\n",
            )
        self.assertEqual(
            sorted(os.listdir(os.path.join(case, "scripts"))), ["run_b3-lyp.sh"]
        )
        self.assertTrue(
            os.access(os.path.join(case, "scripts", "run_b3-lyp.sh"), os.X_OK)
        )
        with open(os.path.join(case, "coord")) as f:
            self.assertIn("$user-defined bonds", f.read())  # dollar keywords survive

    def test_option_checks(self):
        spec = os.path.join(turbomole_dir, "sweep.json")
        code, _, err = self.run_script("-s", spec, "-o", self.out)
        self.assertEqual(code, 1)
        self.assertIn("--skeleton and/or --template-dir", err)
        skeleton = self.put("skel.txt", "{{ basis }}{{ functional }}{{ scfconv }}")
        code, _, err = self.run_script(
            "-s", spec, "-i", skeleton, "--no-render", "*.x", "-o", self.out
        )
        self.assertEqual(code, 1)
        self.assertIn("--template-dir", err)
        self.assertEqual(
            self.run_script(
                "-s", spec, "-t", os.path.join(self.dir, "missing"), "-o", self.out
            )[0],
            1,
        )

    def test_no_render_option(self):
        self.put("control", "{{ x }}")
        self.put("raw.txt", "{{ untouched }}")
        spec = self.put("spec.json", '{"axes": [{"key": "x", "values": [1]}]}')
        code, _, err = self.run_script(
            "-s", spec, "-t", self.template, "--no-render", "raw.txt", "-o", self.out
        )
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.out, "1", "raw.txt")) as f:
            self.assertEqual(f.read(), "{{ untouched }}")


if __name__ == "__main__":
    unittest.main()
