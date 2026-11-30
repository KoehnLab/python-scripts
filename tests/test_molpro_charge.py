#!/usr/bin/env python3

import os
import tempfile
import unittest
from typing import Optional

from koehnlab.io.molpro_output import find_output_file, normalize_program, parse_molpro_output

BANNER = " ***  PROGRAM SYSTEM MOLPRO  ***\n"


def integrals(nuclear_charge: int) -> str:
    return " Nuclear charge:                   %d\n PROGRAMS   *        TOTAL         INT\n" % nuclear_charge


def section(program: str, *lines: str, header: Optional[str] = None) -> str:
    """The output of a single program, terminated by the timing summary"""
    return " PROGRAM * %s   Authors: somebody\n%s PROGRAMS   *        TOTAL  %s       INT\n" % (
        header or program, "".join(" %s\n" % line for line in lines), program
    )


def scf(electrons: int, program: str = "DF-RHF") -> str:
    return section(program, "NELEC=   %d   SYM=1   MS2= 0" % electrons, header="Restricted Hartree-Fock")


class ChargeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name: str, content: str) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path


class TestOutputParser(ChargeTestCase):
    def segments(self, text: str) -> list:
        return parse_molpro_output(self.write("a.out", BANNER + text))

    def charge(self, nuclear_charge: int, header: str, *lines: str) -> Optional[int]:
        segment = self.segments(integrals(nuclear_charge) + section("X", *lines, header=header))[-1]
        return segment.charge

    def test_normalize_program(self):
        self.assertEqual(normalize_program("DF-RHF-SCF"), "DF-RHF")
        self.assertEqual(normalize_program("PNO-LCCSD(T)-F12"), "LCCSD(T)")

    def test_hartree_fock(self):
        self.assertEqual(self.charge(30, "Restricted Hartree-Fock", "NELEC=   29   SYM=4   MS2= 1"), 1)
        line = "NUMBER OF ELECTRONS:       8+    8-    SPACE SYMMETRY=1"
        self.assertEqual(self.charge(15, "RKS-SCF (Restricted closed shell Kohn-Sham)", line), -1)

    def test_total_number_of_electrons(self):
        lines = ("Number of electrons:                 29", "Number of electrons in valence space:   21")
        self.assertEqual(self.charge(30, "RS2C (Multireference RS Perturbation Theory)", *lines), 1)
        self.assertEqual(self.charge(15, "CMRCC (Interface to GeCCo)", "         electrons = 15", "molecular charge = 0"), 0)

    def test_multi(self):
        lines = (
            "Number of closed-shell orbitals:  21 (    6    1)",
            "Number of active electrons:   2    Spin symmetry=Triplet   Space symmetry=5",
            "Number of active electrons:   2    Spin symmetry=Singlet   Space symmetry=1",
        )
        self.assertEqual(self.charge(44, "MULTI (Direct Multiconfiguration SCF)", *lines), 0)

    def test_different_numbers_of_electrons_are_ambiguous(self):
        lines = (
            "Number of closed-shell orbitals:  21",
            "Number of active electrons:   2    Spin symmetry=Triplet",
            "Number of active electrons:   1    Spin symmetry=Doublet",
        )
        segment = self.segments(integrals(44) + section("CASSCF", *lines, header="MULTI (Direct)"))[-1]
        self.assertIsNone(segment.charge)
        self.assertTrue(segment.ambiguous)

    def test_coupled_cluster(self):
        lines = (
            "Number of core orbitals:           2 (   2 )",
            "Number of closed-shell orbitals:   5 (   5 )",
            "Number of active  orbitals:        1 (   1 )",
        )
        self.assertEqual(self.charge(15, "CCSD (Unrestricted open-shell coupled cluster)", *lines), 0)
        lines = ("Number of core orbitals:  27", "Number of closed-shell orbitals:  65", "Number of open-shell orbitals:     0")
        self.assertEqual(self.charge(185, "Closed-shell PNO-LCCSD(T)-F12", *lines), 1)
        self.assertEqual(self.charge(184, "MP2 (Closed-shell)", *lines[:2]), 0)

    def test_coupled_cluster_without_core_orbitals(self):
        lines = ("Number of closed-shell orbitals:   4 (   4 )", "Number of active  orbitals:        1 (   1 )")
        self.assertEqual(self.charge(9, "CCSD (Unrestricted open-shell coupled cluster)", *lines), 0)

    def test_effective_core_potentials(self):
        # Molpro reports the nuclear charge without the core electrons of the ECP, e.g. 85 instead of 113 for RhCl4
        text = " NUCLEAR CHARGE:                   85\n PROGRAMS   *        TOTAL       INT\n" + scf(86)
        self.assertEqual(self.segments(text)[-1].charge, -1)

    def test_unknown_without_electrons_or_nuclear_charge(self):
        self.assertIsNone(self.charge(30, "CI (Multireference internally contracted CI)"))
        self.assertIsNone(self.segments(scf(29))[0].charge)

    def test_charge_setting(self):
        text = " CHARGE          =      -1.00000000     \n" + integrals(8) + " SETTING CHARGE         =   0.2D+01\n" + scf(6)
        self.assertEqual([s.charge_setting for s in self.segments(text)], [-1, 2])

    def test_input_echo_is_ignored(self):
        path = self.write("a.out", " CHARGE=5\n" + BANNER + integrals(8))
        self.assertEqual([s.charge_setting for s in parse_molpro_output(path)], [None])

    def test_not_a_molpro_output(self):
        self.assertEqual(parse_molpro_output(self.write("a.out", integrals(8))), [])
        self.assertEqual(parse_molpro_output(os.path.join(self.tmp.name, "missing.out")), [])

    def test_find_output_file(self):
        xml = self.write("calc.1-2.xml", "")
        # An output with a similar name may belong to a different run
        self.write("calc.out", "")
        self.assertIsNone(find_output_file(xml))
        out = self.write("calc.1-2.out", "")
        self.assertEqual(find_output_file(xml), out)


if __name__ == "__main__":
    unittest.main()
