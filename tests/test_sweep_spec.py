#!/usr/bin/env python3

import unittest

from koehnlab.sweep import parse_sweep


class TestSweepSpec(unittest.TestCase):
    def parse(self, data):
        return parse_sweep(data)

    def test_values_choices_and_defaults(self):
        sweep, problems = self.parse(
            {
                "axes": [
                    {"key": "basis", "values": ["cc-pVDZ", 2]},
                    {
                        "key": "scf",
                        "choices": [{"name": "rhf", "value": "{rhf}"}, {"name": "uhf"}],
                    },
                ]
            }
        )
        self.assertEqual(problems, [])
        self.assertEqual([c.name for c in sweep.axes[0].choices], ["cc-pVDZ", "2"])
        self.assertEqual(sweep.axes[0].choices[1].value, 2)
        self.assertEqual(sweep.axes[1].choices[0].value, "{rhf}")
        self.assertEqual(
            sweep.axes[1].choices[1].value, "uhf"
        )  # value defaults to the name

    def test_range_with_num_and_step(self):
        sweep, problems = self.parse(
            {
                "axes": [
                    {
                        "key": "r",
                        "range": {"start": 0.9, "stop": 1.1, "num": 5},
                        "format": ".2f",
                    }
                ]
            }
        )
        self.assertEqual(problems, [])
        self.assertEqual(
            [c.name for c in sweep.axes[0].choices],
            ["0.90", "0.95", "1.00", "1.05", "1.10"],
        )
        sweep, problems = self.parse(
            {"axes": [{"key": "n", "range": {"start": 1, "stop": 7, "step": 3}}]}
        )
        self.assertEqual(problems, [])
        self.assertEqual([c.value for c in sweep.axes[0].choices], [1, 4, 7])
        sweep, problems = self.parse(
            {
                "axes": [
                    {"key": "r", "range": {"start": 1.0, "stop": 0.0, "step": -0.25}}
                ]
            }
        )
        self.assertEqual(
            [c.value for c in sweep.axes[0].choices], [1.0, 0.75, 0.5, 0.25, 0.0]
        )

    def test_range_problems(self):
        for rng in [
            {"start": 0, "stop": 1},  # neither num nor step
            {"start": 0, "stop": 1, "num": 2, "step": 1},
            {"start": 0, "stop": 1, "step": -1},  # wrong direction
            {"start": 0, "stop": 1, "step": 0},
            {"start": "a", "stop": 1, "num": 2},
            {"start": 0, "stop": 1, "num": 0},
            {"start": 0, "stop": 1, "num": 2, "bogus": 1},
        ]:
            _, problems = self.parse({"axes": [{"key": "r", "range": rng}]})
            self.assertTrue(problems, rng)

    def test_malformed_input_is_reported_not_raised(self):
        for data in [
            [],
            "text",
            {"axes": "x"},
            {"axes": [5]},
            {"axes": [{"values": [1]}]},  # no key
            {"axes": [{"key": "1x", "values": [1]}]},
            {"axes": [{"key": "case_dir", "values": [1]}]},  # built-in key
            {"axes": [{"key": "a"}]},
            {"axes": [{"key": "a", "values": [1], "choices": [2]}]},
            {"axes": [{"key": "a", "values": []}]},
            {"axes": [{"key": "a", "values": [1], "bogus": 1}]},
            {"axes": [{"key": "a", "values": [[1]]}]},
            {"axes": [{"key": "a", "choices": [{"value": 1}]}]},  # no name
            {"axes": [{"key": "a", "choices": [{"name": "x", "bogus": 1}]}]},
            {"axes": [{"key": "a", "choices": [{"name": "a/b"}]}]},  # unsafe name
            {"axes": [{"key": "a", "choices": [{"name": ".."}]}]},
            {
                "axes": [
                    {
                        "key": "a",
                        "choices": [{"name": [1], "value": 1}, {"name": {"x": 1}}],
                    }
                ]
            },  # unhashable names
            {"axes": [{"key": "a", "values": ["x", "x"]}]},  # duplicate
            {"axes": [{"key": "a", "choices": [{"name": "x", "set": {"a": 1}}]}]},
            {
                "axes": [{"key": "a", "values": [1], "when": {"b": 1}}]
            },  # unknown key in when
            {"axes": [{"key": "a", "values": [1], "format": "d"}]},
            {
                "axes": [
                    {
                        "key": "a",
                        "range": {"start": 0, "stop": 1, "num": 2},
                        "format": "q",
                    }
                ]
            },
            {"bogus": 1, "axes": [{"key": "a", "values": [1]}]},
            {"axes": [{"key": "a", "values": [1]}], "exclude": [1]},
            {"axes": [{"key": "a", "values": [1]}], "include": [{"name": "x"}]},
            {
                "axes": [{"key": "a", "values": [1]}],
                "include": [{"name": "x y", "parameters": {}}],
            },
            {"axes": [{"key": "a", "values": [1]}], "derived": {"m": {"table": {}}}},
            {},  # nothing to do
        ]:
            _, problems = self.parse(data)
            self.assertTrue(problems, data)

    def test_set_keys_count_as_known_for_when(self):
        _, problems = self.parse(
            {
                "axes": [
                    {"key": "a", "choices": [{"name": "x", "set": {"b": 1}}]},
                    {"key": "c", "values": [1], "when": {"b": 1}},
                ]
            }
        )
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
