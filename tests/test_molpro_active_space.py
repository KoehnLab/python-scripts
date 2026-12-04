#!/usr/bin/env python3

import os
import unittest
from typing import Optional

from koehnlab.io.molpro_output import ActiveSpace, parse_molpro_output

from .test_molpro_charge import BANNER, DATA_DIR, ChargeTestCase, section

MULTI = "MULTI (Direct Multiconfiguration SCF)"


def orbital_counts(**counts) -> tuple:
    """Lines like 'Number of closed-shell orbitals:  40 ( 16 10 10 4 )' for e.g. closed_shell=(16, 10, 10, 4)"""
    return tuple(
        "Number of %s orbitals:  %d (  %s )" % (kind.replace("_shell", "-shell").replace("_", " "), sum(n), "  ".join(map(str, n)))
        for kind, n in counts.items()
    )


def active_electrons(n: int) -> str:
    return "Number of active electrons:   %d    Spin symmetry=Singlet   Space symmetry=1" % n


class TestActiveSpaceFromOutput(ChargeTestCase):
    def active_space(self, header: str, *lines: str) -> Optional[ActiveSpace]:
        path = self.write("a.out", BANNER + section("X", *lines, header=header))
        return parse_molpro_output(path)[-1].active_space

    def test_multi_with_symmetry(self):
        lines = orbital_counts(closed_shell=(16, 10, 10, 4), active=(2, 1, 1, 1)) + (active_electrons(6), active_electrons(6))
        self.assertEqual(self.active_space(MULTI, *lines), ActiveSpace((2, 1, 1, 1), (16, 10, 10, 4), 6))

    def test_multi_with_frozen_core(self):
        lines = orbital_counts(frozen_core=(4,), closed_shell=(11,), active=(2,)) + (active_electrons(2),)
        self.assertEqual(self.active_space(MULTI, *lines), ActiveSpace((2,), (15,), 2))

    def test_different_numbers_of_electrons(self):
        lines = orbital_counts(closed_shell=(11,), active=(2,)) + (active_electrons(2), active_electrons(1))
        self.assertEqual(self.active_space(MULTI, *lines), ActiveSpace((2,), (11,), None))

    def test_correlation_programs(self):
        lines = ("Number of electrons:                 86",) + orbital_counts(
            core=(10, 6, 6, 2), closed_shell=(6, 4, 4, 2), active=(2, 1, 1, 1)
        )
        # NEVPT prints further counts without distribution over irreps or with a different meaning
        later = ("Number of inactive orbitals:  16  10  10   4", "Number of core orbitals:       16")
        for header in ("RS2C (Multireference RS Perturbation Theory)", "CMRCC (Internally contracted)", "NEVPT (Multireference)"):
            self.assertEqual(self.active_space(header, *lines, *later), ActiveSpace((2, 1, 1, 1), (16, 10, 10, 4), 6))

    def test_gecco(self):
        lines = orbital_counts(core=(6,), inactive=(18,), active=(2,)) + ("         electrons = 50",)
        self.assertEqual(self.active_space("CMRCC (Interface to GeCCo)", *lines), ActiveSpace((2,), (24,), 2))

    def test_mrci_without_number_of_electrons(self):
        lines = orbital_counts(core=(4, 0, 2, 0), closed_shell=(6, 2, 4, 1), active=(1, 0, 1, 0))
        space = self.active_space("CIC (Multireference CI, CW-contracted)", *lines)
        self.assertEqual(space, ActiveSpace((1, 0, 1, 0), (10, 2, 6, 1), None))

    def test_other_programs(self):
        lines = orbital_counts(core=(1,), closed_shell=(3,), active=(1,))
        self.assertIsNone(self.active_space("CCSD (Unrestricted open-shell coupled cluster)", *lines))
        self.assertIsNone(self.active_space("AVAS", *lines))
        self.assertIsNone(self.active_space(MULTI, *orbital_counts(closed_shell=(5,), active=(0,))))

    def test_real_output(self):
        # Molpro 2022.2
        segments = parse_molpro_output(os.path.join(DATA_DIR, "casscf_frozen_core.out"))
        expected = ActiveSpace((2,), (15,), 2)
        self.assertEqual([s.active_space for s in segments], [None, expected, expected])


if __name__ == "__main__":
    unittest.main()
