#!/usr/bin/env python3

import os
import unittest

import pandas as pd

from koehnlab.io.molpro_extract import ExtractionSpec
from koehnlab.io.molpro_table import COLUMNS, extract_table, to_dataframe, unit_of

script_dir: str = os.path.dirname(os.path.realpath(__file__))
data_dir: str = os.path.join(script_dir, "data", "molpro_xml")


class TestMolproTable(unittest.TestCase):
    def setUp(self):
        self.extraction = extract_table([data_dir])
        self.table = self.extraction.table

    def test_columns_and_dtypes(self):
        self.assertEqual(list(self.table.columns), list(COLUMNS))
        self.assertEqual(self.table["value"].dtype, "float64")
        self.assertEqual(self.table["state"].dtype, "Int64")
        self.assertEqual(self.table["molecule"].dtype, "category")
        self.assertEqual(self.table["principal"].dtype, "bool")

    def test_content(self):
        # 4 rows from multi_step.xml, 4 from h2o.xml and 1 each from dft_dispersion.xml and casscf_frozen_core.xml; invalid.xml does not contribute
        self.assertEqual(len(self.table), 10)
        cmrcc = self.table[self.table["command"] == "DF-CMRCC"]
        self.assertEqual(list(cmrcc["property"]), ["Total energy", "Exc. energy"])
        self.assertEqual(list(cmrcc["irrep"]), ["a1", "b1"])
        self.assertEqual(set(cmrcc["basis_set"]), {"cc-pVDZ"})
        self.assertEqual(set(cmrcc["unit"]), {"E_h"})
        self.assertIn("Reference energies differ", list(cmrcc["messages"])[0])

    def test_molecules_and_basis_sets_share_one_table(self):
        # h2o.xml does not name its molecules
        self.assertEqual(
            set(self.table["molecule"].dropna()), {"ch", "water", "C4H8_opt"}
        )
        self.assertEqual(
            set(self.table["basis_set"]),
            {"cc-pVDZ", "cc-pVTZ", "def2-SVP", "DEF2-TZVP"},
        )
        by_molecule = self.table.pivot_table(
            index="molecule", columns="basis_set", values="value", observed=True
        )
        self.assertEqual(by_molecule.shape, (3, 4))

    def test_date_is_utc_datetime(self):
        dtype = self.table["date"].dtype
        self.assertIsInstance(dtype, pd.DatetimeTZDtype)
        self.assertEqual(str(getattr(dtype, "tz")), "UTC")
        dates = self.table["date"]
        self.assertEqual(
            set(dates[self.table["molecule"] == "ch"]),
            {pd.Timestamp("2026-11-19T13:07:21", tz="UTC")},
        )
        self.assertTrue(
            all(pd.isna(d) for d in dates[self.table["molecule"] == "water"])
        )

    def test_charge_and_formula_columns(self):
        self.assertEqual(self.table["charge"].dtype, "Int64")
        self.assertEqual(self.table["molecular_formula"].dtype, "category")
        self.assertEqual(
            set(self.table["molecular_formula"]), {"CH", "H2O", "H2O+", "C4H8"}
        )
        # Except for h2o.xml and casscf_frozen_core.xml (with its output file), the test data does not tell the charges
        others = self.table[
            ~self.table["source_path"].str.endswith(
                ("h2o.xml", "casscf_frozen_core.xml")
            )
        ]
        self.assertTrue(pd.isna(others["charge"]).all())

    def test_charges_of_fixed_multi(self):
        # Molpro 2027.1 reports formalCharge and state_nelec of MULTI in the same way as for RHF
        h2o = self.table[self.table["source_path"].str.endswith("h2o.xml")]
        self.assertEqual(list(h2o["command"]), ["HF", "CASSCF", "CASSCF", "CASSCF"])
        self.assertEqual(list(h2o["charge"]), [0, 0, 1, 0])
        self.assertEqual(list(h2o["multiplicity"]), [1, 1, 2, 1])
        self.assertEqual(list(h2o["molecular_formula"]), ["H2O", "H2O", "H2O+", "H2O"])

    def test_unknown_charges_are_reported(self):
        problems = {
            os.path.basename(path): text
            for path, text in self.extraction.problems
            if "charge" in text
        }
        self.assertEqual(set(problems), {"multi_step.xml", "dft_dispersion.xml"})
        self.assertIn("step(s) 0, 1, 4", problems["multi_step.xml"])

    def test_label_column(self):
        self.assertTrue(self.table["label"].isna().all())
        table = extract_table([data_dir], ExtractionSpec(label="CAS(1,1)")).table
        self.assertEqual(set(table["label"]), {"CAS(1,1)"})

    def test_problems_are_collected(self):
        problems = {
            (os.path.basename(path), text) for path, text in self.extraction.problems
        }
        self.assertTrue(
            any(
                name == "invalid.xml" and text.startswith("Invalid XML")
                for name, text in problems
            )
        )
        self.assertTrue(
            any(
                name == "multi_step.xml" and "Reference energies differ" in text
                for name, text in problems
            )
        )

    def test_job_alerts_count_problems_of_the_job(self):
        for name, group in self.table.groupby(
            self.table["source_path"].map(os.path.basename)
        ):
            problems = [
                text
                for path, text in self.extraction.problems
                if os.path.basename(path) == name
            ]
            alerts = set(group["job_alerts"])
            self.assertEqual(len(alerts), 1, name)
            if name == "multi_step.xml":
                self.assertGreater(alerts.pop(), 0)
            else:
                self.assertEqual(
                    alerts.pop(),
                    len([p for p in problems if not p.startswith("The charge")]),
                    name,
                )

    def test_spec_is_applied(self):
        table = extract_table(
            [data_dir], ExtractionSpec(properties=("Exc. energy",))
        ).table
        self.assertEqual(list(table["value"]), [0.25])

    def test_empty_table_has_all_columns(self):
        table = to_dataframe([])
        self.assertEqual(list(table.columns), list(COLUMNS))
        self.assertEqual(len(table), 0)

    def test_units(self):
        self.assertEqual(unit_of("Exc. energy"), "E_h")
        self.assertEqual(unit_of("Dipole moment"), "a.u.")
        self.assertIsNone(unit_of("Virial quotient"))


if __name__ == "__main__":
    unittest.main()
