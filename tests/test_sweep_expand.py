#!/usr/bin/env python3

import unittest

from koehnlab.sweep import parse_sweep, expand, evaluate_derived, DerivedError


def cases_of(data):
    sweep, problems = parse_sweep(data)
    assert problems == [], problems
    return expand(sweep)


class TestSweepExpand(unittest.TestCase):
    def test_cartesian_product_in_axis_order(self):
        cases, problems = cases_of({"axes": [{"key": "a", "values": ["x", "y"]}, {"key": "b", "values": [1, 2, 3]}]})
        self.assertEqual(problems, [])
        self.assertEqual([c.name for c in cases], ["x_1", "x_2", "x_3", "y_1", "y_2", "y_3"])
        self.assertEqual(cases[1].parameters, {"a": "x", "b": 2})
        self.assertEqual(cases[1].labels, {"a": "x", "b": "2"})

    def test_name_and_value_are_separate(self):
        cases, _ = cases_of({"axes": [{"key": "scf", "choices": [{"name": "rhf", "value": "{rhf; maxit,100}"}]}]})
        self.assertEqual(cases[0].name, "rhf")
        self.assertEqual(cases[0].parameters["scf"], "{rhf; maxit,100}")

    def test_conditional_axes_replace_nesting(self):
        cases, problems = cases_of(
            {
                "axes": [
                    {"key": "scf", "values": ["rhf", "mcscf"]},
                    {"key": "corr", "when": {"scf": "rhf"}, "values": ["ccsd", "cic"]},
                    {"key": "corr", "when": {"scf": "mcscf"}, "values": ["mrcc42", "mrcc44"]},
                    {"key": "basis", "values": ["dz"]},
                ]
            }
        )
        self.assertEqual(problems, [])
        self.assertEqual([c.name for c in cases], ["rhf_ccsd_dz", "rhf_cic_dz", "mcscf_mrcc42_dz", "mcscf_mrcc44_dz"])

    def test_when_with_list_and_axis_that_does_not_apply(self):
        cases, _ = cases_of(
            {
                "axes": [
                    {"key": "a", "values": ["x", "y", "z"]},
                    {"key": "b", "when": {"a": ["x", "y"]}, "values": [1]},
                ]
            }
        )
        self.assertEqual([c.name for c in cases], ["x_1", "y_1", "z"])
        self.assertNotIn("b", cases[2].parameters)

    def test_overlapping_axes_with_same_key_are_reported(self):
        cases, problems = cases_of({"axes": [{"key": "a", "values": [1]}, {"key": "a", "values": [2]}]})
        self.assertEqual(len(problems), 1)
        self.assertIn("'a'", problems[0])

    def test_set_links_parameters(self):
        cases, problems = cases_of(
            {"axes": [{"key": "bs", "choices": [{"name": "light", "set": {"basis": "dz", "ecp": "small"}}, {"name": "heavy", "set": {"basis": "qz", "ecp": "large"}}]}]}
        )
        self.assertEqual(problems, [])
        self.assertEqual(cases[1].parameters, {"bs": "heavy", "basis": "qz", "ecp": "large"})
        _, problems = cases_of({"axes": [{"key": "basis", "values": ["dz"]}, {"key": "bs", "choices": [{"name": "l", "set": {"basis": "qz"}}]}]})
        self.assertTrue(problems)

    def test_exclude_matches_names_values_and_lists(self):
        cases, _ = cases_of(
            {
                "axes": [
                    {"key": "basis", "values": ["dz", "qz"]},
                    {"key": "scf", "choices": [{"name": "rhf", "value": "{rhf}"}, {"name": "mcscf", "value": "{mcscf}"}]},
                    {"key": "n", "values": [1, 2]},
                ],
                "exclude": [{"basis": "qz", "scf": "mcscf"}, {"scf": "{rhf}", "n": 2}, {"basis": ["nothing"]}],
            }
        )
        self.assertEqual([c.name for c in cases], ["dz_rhf_1", "dz_mcscf_1", "dz_mcscf_2", "qz_rhf_1"])

    def test_explicit_cases_are_appended_and_not_excluded(self):
        cases, _ = cases_of(
            {
                "axes": [{"key": "a", "values": [1, 2]}],
                "exclude": [{"a": 2}],
                "include": [{"name": "ref", "parameters": {"a": 2, "b": "text"}}],
            }
        )
        self.assertEqual([c.name for c in cases], ["1", "ref"])
        self.assertEqual(cases[1].parameters, {"a": 2, "b": "text"})

    def test_only_explicit_cases(self):
        cases, _ = cases_of({"include": [{"name": "one", "parameters": {"x": 1}}]})
        self.assertEqual([c.name for c in cases], ["one"])


class TestDerived(unittest.TestCase):
    params = {"basis": "cc-pVTZ", "scf": "{mcscf}", "n": 3}
    labels = {"basis": "cc-pVTZ", "scf": "mcscf", "n": "3"}

    def ev(self, definition):
        return evaluate_derived(definition, self.params, self.labels)

    def test_table_by_label_value_and_default(self):
        self.assertEqual(self.ev({"from": "basis", "table": {"cc-pVTZ": 800}}), 800)
        self.assertEqual(self.ev({"from": "scf", "table": {"mcscf": 1}}), 1)  # label
        self.assertEqual(self.ev({"from": "scf", "table": {"{mcscf}": 2}}), 2)  # value
        self.assertEqual(self.ev({"from": "n", "table": {"3": 9}}), 9)  # number as string
        self.assertEqual(self.ev({"from": "basis", "table": {}, "default": 5}), 5)
        with self.assertRaises(DerivedError):
            self.ev({"from": "basis", "table": {}})
        with self.assertRaises(DerivedError):
            self.ev({"from": "missing", "table": {}, "default": 1})

    def test_rules_first_match_wins(self):
        rules = {"rules": [{"when": {"basis": "cc-pVTZ", "scf": "mcscf"}, "value": 1}, {"when": {"basis": "cc-pVTZ"}, "value": 2}, {"value": 3}]}
        self.assertEqual(self.ev(rules), 1)
        self.assertEqual(evaluate_derived(rules, {"basis": "cc-pVTZ", "scf": "x"}, {}), 2)
        self.assertEqual(evaluate_derived(rules, {"basis": "other"}, {}), 3)
        with self.assertRaises(DerivedError):
            evaluate_derived({"rules": [{"when": {"basis": "x"}, "value": 1}]}, {"basis": "y"}, {})

    def test_sum_and_product(self):
        base = {"from": "basis", "table": {"cc-pVTZ": 5}}
        factor = {"from": "scf", "table": {"mcscf": 3}, "default": 1}
        self.assertEqual(self.ev({"product": [base, factor]}), 15)
        self.assertEqual(self.ev({"sum": [base, factor, {"rules": [{"value": 0.5}]}]}), 8.5)
        with self.assertRaises(DerivedError):
            self.ev({"sum": [{"from": "basis", "table": {"cc-pVTZ": "text"}}]})


if __name__ == "__main__":
    unittest.main()
