#!/usr/bin/env python3

import os
import tempfile
import unittest

from koehnlab.sweep.template import render, placeholders, invalid_placeholders
from koehnlab.sweep.hooks import load_hooks


class TestSweepTemplate(unittest.TestCase):
    def test_replaces_known_placeholders(self):
        text, unknown = render(
            "basis={{ basis }}\n{{scf}}\n{{  basis  }}", {"basis": "cc-pVDZ", "scf": 3}
        )
        self.assertEqual(text, "basis=cc-pVDZ\n3\ncc-pVDZ")
        self.assertEqual(unknown, [])

    def test_single_pass_does_not_expand_values(self):
        text, unknown = render("{{a}} {{b}}", {"a": "{{b}}", "b": "x"})
        self.assertEqual(text, "{{b}} x")
        self.assertEqual(unknown, [])

    def test_unknown_placeholders_are_reported_once_and_kept(self):
        text, unknown = render("{{a}} {{typo}} {{typo}}", {"a": 1})
        self.assertEqual(text, "1 {{typo}} {{typo}}")
        self.assertEqual(unknown, ["typo"])

    def test_other_syntax_is_untouched(self):
        source = "memory=$(( 100 * 8 ))  ${var} 50% {rhf; maxit,100} { {x} }"
        text, unknown = render(source, {})
        self.assertEqual(text, source)
        self.assertEqual(unknown, [])

    def test_keys_are_case_sensitive_and_spaces_are_ignored(self):
        text, unknown = render("{{p}}|{{p }}|{{ p}}|{{ p }}|{{P}}", {"p": 1})
        self.assertEqual(text, "1|1|1|1|{{P}}")
        self.assertEqual(unknown, ["P"])

    def test_invalid_placeholders(self):
        self.assertEqual(
            invalid_placeholders(
                "{{ a }} {{ my key }} {{}} {{ 1x }} {{ my key }} {{ a-b }}"
            ),
            ["{{ my key }}", "{{}}", "{{ 1x }}", "{{ a-b }}"],
        )
        self.assertEqual(
            invalid_placeholders("{{ a }} {{b}} {c} {{ d \n }}"), []
        )  # braces spanning lines are not considered

    def test_placeholders(self):
        self.assertEqual(placeholders("{{a}} {{ b }} {c} {{a}}"), {"a", "b"})


class TestSweepHooks(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, content: str) -> str:
        path = os.path.join(self._tmp.name, "hooks.py")
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_loads_functions(self):
        hooks, problems = load_hooks(
            self.write(
                "def derive(p):\n    return {'x': 1}\n\ndef exclude(p):\n    return True\n"
            )
        )
        self.assertEqual(problems, [])
        assert hooks.derive is not None and hooks.exclude is not None
        self.assertEqual(hooks.derive({}), {"x": 1})
        self.assertTrue(hooks.exclude({}))

    def test_functions_are_optional(self):
        hooks, problems = load_hooks(self.write("def exclude(p):\n    return False\n"))
        self.assertEqual(problems, [])
        self.assertIsNone(hooks.derive)

    def test_problems_are_reported_not_raised(self):
        _, problems = load_hooks(os.path.join(self._tmp.name, "missing.py"))
        self.assertEqual(len(problems), 1)
        _, problems = load_hooks(self.write("def derive(:\n"))
        self.assertEqual(len(problems), 1)
        self.assertIn("SyntaxError", problems[0])
        _, problems = load_hooks(self.write("raise RuntimeError('boom')\n"))
        self.assertIn("boom", problems[0])
        _, problems = load_hooks(self.write("derive = 3\n"))
        self.assertEqual(len(problems), 1)

    def test_does_not_register_a_global_module(self):
        import sys

        load_hooks(self.write("x = 1\n"))
        self.assertNotIn("sweep_hooks", sys.modules)


if __name__ == "__main__":
    unittest.main()
