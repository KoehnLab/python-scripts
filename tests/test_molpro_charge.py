#!/usr/bin/env python3

import os
import tempfile
import unittest
from typing import Optional

from koehnlab.io.molpro_output import (
    find_output_file,
    normalize_program,
    parse_molpro_output,
)
from koehnlab.io.molpro_table import extract_table
from koehnlab.io.molpro_xml import parse_molpro_xml

BANNER = " ***  PROGRAM SYSTEM MOLPRO  ***\n"
DATA_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "data", "molpro_xml"
)


def integrals(nuclear_charge: int) -> str:
    return (
        " Nuclear charge:                   %d\n PROGRAMS   *        TOTAL         INT\n"
        % nuclear_charge
    )


def section(program: str, *lines: str, header: Optional[str] = None) -> str:
    """The output of a single program, terminated by the timing summary"""
    return (
        " PROGRAM * %s   Authors: somebody\n%s PROGRAMS   *        TOTAL  %s       INT\n"
        % (header or program, "".join(" %s\n" % line for line in lines), program)
    )


def scf(electrons: int, program: str = "DF-RHF") -> str:
    return section(
        program,
        "NELEC=   %d   SYM=1   MS2= 0" % electrons,
        header="Restricted Hartree-Fock",
    )


def orbitals(
    formal_charge: int, state_electrons: int, occupations, spin: str = "closed"
) -> str:
    """The orbital dump of a job step as written to the XML file"""
    return (
        '<molecule><cml:molecule formalCharge="%d"/><orbitals spin="%s" state_nelec="%d">%s</orbitals></molecule>'
        % (
            formal_charge,
            spin,
            state_electrons,
            "".join('<orbital occupation="%s"/>' % o for o in occupations),
        )
    )


def jobstep(command: str, content: str = "", nested: str = "") -> str:
    return (
        '<jobstep command="%s"><property name="Energy" principal="true" value="-1.0"/>%s%s</jobstep>'
        % (command, content, nested)
    )


class ChargeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name: str, content: str) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def parse(
        self, steps, output: Optional[str] = None, input_text: Optional[str] = "hf"
    ):
        input_element = ""
        if input_text is not None:
            input_element = "<input>%s</input>" % "".join(
                "<p>%s</p>" % line for line in input_text.splitlines()
            )
        xml = self.write(
            "calc.1-2.xml",
            '<molpro xmlns="http://www.molpro.net/schema/molpro-output" xmlns:cml="http://www.xml-cml.org/schema"><job>%s%s</job>'
            "</molpro>" % ("".join(steps), input_element),
        )
        if output is not None:
            self.write("calc.1-2.out", BANNER + output)
        return parse_molpro_xml(xml)

    def charges(self, *args, **kwargs) -> list:
        return [r.charge for r in self.parse(*args, **kwargs).records]


class TestOutputParser(ChargeTestCase):
    def segments(self, text: str) -> list:
        return parse_molpro_output(self.write("a.out", BANNER + text))

    def charge(self, nuclear_charge: int, header: str, *lines: str) -> Optional[int]:
        segment = self.segments(
            integrals(nuclear_charge) + section("X", *lines, header=header)
        )[-1]
        return segment.charge

    def test_normalize_program(self):
        self.assertEqual(normalize_program("DF-RHF-SCF"), "DF-RHF")
        self.assertEqual(normalize_program("PNO-LCCSD(T)-F12"), "LCCSD(T)")

    def test_hartree_fock(self):
        self.assertEqual(
            self.charge(30, "Restricted Hartree-Fock", "NELEC=   29   SYM=4   MS2= 1"),
            1,
        )
        line = "NUMBER OF ELECTRONS:       8+    8-    SPACE SYMMETRY=1"
        self.assertEqual(
            self.charge(15, "RKS-SCF (Restricted closed shell Kohn-Sham)", line), -1
        )

    def test_total_number_of_electrons(self):
        lines = (
            "Number of electrons:                 29",
            "Number of electrons in valence space:   21",
        )
        self.assertEqual(
            self.charge(30, "RS2C (Multireference RS Perturbation Theory)", *lines), 1
        )
        self.assertEqual(
            self.charge(
                15,
                "CMRCC (Interface to GeCCo)",
                "         electrons = 15",
                "molecular charge = 0",
            ),
            0,
        )

    def test_multi(self):
        lines = (
            "Number of closed-shell orbitals:  21 (    6    1)",
            "Number of active electrons:   2    Spin symmetry=Triplet   Space symmetry=5",
            "Number of active electrons:   2    Spin symmetry=Singlet   Space symmetry=1",
        )
        self.assertEqual(
            self.charge(44, "MULTI (Direct Multiconfiguration SCF)", *lines), 0
        )

    def test_multi_with_frozen_core(self):
        lines = (
            "Number of frozen core orbitals:    4 (    4)",
            "Number of closed-shell orbitals:  11 (   11)",
            "Number of active electrons:   2    Spin symmetry=Singlet   Space symmetry=1",
        )
        self.assertEqual(
            self.charge(32, "MULTI (Direct Multiconfiguration SCF)", *lines), 0
        )

    def test_different_numbers_of_electrons_are_ambiguous(self):
        lines = (
            "Number of closed-shell orbitals:  21",
            "Number of active electrons:   2    Spin symmetry=Triplet",
            "Number of active electrons:   1    Spin symmetry=Doublet",
        )
        segment = self.segments(
            integrals(44) + section("CASSCF", *lines, header="MULTI (Direct)")
        )[-1]
        self.assertIsNone(segment.charge)
        self.assertTrue(segment.ambiguous)

    def test_coupled_cluster(self):
        lines = (
            "Number of core orbitals:           2 (   2 )",
            "Number of closed-shell orbitals:   5 (   5 )",
            "Number of active  orbitals:        1 (   1 )",
        )
        self.assertEqual(
            self.charge(15, "CCSD (Unrestricted open-shell coupled cluster)", *lines), 0
        )
        lines = (
            "Number of core orbitals:  27",
            "Number of closed-shell orbitals:  65",
            "Number of open-shell orbitals:     0",
        )
        self.assertEqual(self.charge(185, "Closed-shell PNO-LCCSD(T)-F12", *lines), 1)
        self.assertEqual(self.charge(184, "MP2 (Closed-shell)", *lines[:2]), 0)

    def test_coupled_cluster_without_core_orbitals(self):
        lines = (
            "Number of closed-shell orbitals:   4 (   4 )",
            "Number of active  orbitals:        1 (   1 )",
        )
        self.assertEqual(
            self.charge(9, "CCSD (Unrestricted open-shell coupled cluster)", *lines), 0
        )

    def test_effective_core_potentials(self):
        # Molpro reports the nuclear charge without the core electrons of the ECP, e.g. 85 instead of 113 for RhCl4
        text = (
            " NUCLEAR CHARGE:                   85\n PROGRAMS   *        TOTAL       INT\n"
            + scf(86)
        )
        self.assertEqual(self.segments(text)[-1].charge, -1)

    def test_unknown_without_electrons_or_nuclear_charge(self):
        self.assertIsNone(
            self.charge(30, "CI (Multireference internally contracted CI)")
        )
        self.assertIsNone(self.segments(scf(29))[0].charge)

    def test_charge_setting(self):
        text = (
            " CHARGE          =      -1.00000000     \n"
            + integrals(8)
            + " SETTING CHARGE         =   0.2D+01\n"
            + scf(6)
        )
        self.assertEqual([s.charge_setting for s in self.segments(text)], [-1, 2])

    def test_input_echo_is_ignored(self):
        path = self.write("a.out", " CHARGE=5\n" + BANNER + integrals(8))
        self.assertEqual([s.charge_setting for s in parse_molpro_output(path)], [None])

    def test_not_a_molpro_output(self):
        self.assertEqual(parse_molpro_output(self.write("a.out", integrals(8))), [])
        self.assertEqual(
            parse_molpro_output(os.path.join(self.tmp.name, "missing.out")), []
        )

    def test_find_output_file(self):
        xml = self.write("calc.1-2.xml", "")
        # An output with a similar name may belong to a different run
        self.write("calc.out", "")
        self.assertIsNone(find_output_file(xml))
        out = self.write("calc.1-2.out", "")
        self.assertEqual(find_output_file(xml), out)


class TestChargesFromXml(ChargeTestCase):
    def test_scf(self):
        self.assertEqual(
            self.charges([jobstep("RHF-SCF", orbitals(1, 3, [2.0, 1.0]))]), [1]
        )

    def test_formal_charge_of_casscf_is_corrected(self):
        # formalCharge only considers the 2 active electrons; the natural orbitals contain all 44
        step = jobstep("CASSCF", orbitals(42, 2, [2.0] * 21 + [1.000001, 0.999999]))
        self.assertEqual(self.charges([step]), [0])

    def test_formal_charge_of_casscf_without_bug(self):
        # Newer versions of MULTI count all 44 electrons in state_nelec and formalCharge
        step = jobstep("CASSCF", orbitals(0, 44, [2.0] * 21 + [1.000001, 0.999999]))
        self.assertEqual(self.charges([step]), [0])

    def test_malformed_orbitals_are_reported(self):
        result = self.parse([jobstep("CASSCF", orbitals(0, 2, ["****"]))])
        self.assertIsNone(result.records[0].charge)
        self.assertIn("invalid orbital data", result.problems[0])

    def test_unusable_orbitals(self):
        self.assertEqual(
            self.charges([jobstep("RHF-SCF", orbitals(1, 3, [2.0, 0.4]))]), [None]
        )
        self.assertEqual(
            self.charges(
                [jobstep("UHF-SCF", orbitals(1, 3, [1.0, 1.0], spin="alpha"))]
            ),
            [None],
        )

    def test_nothing_known(self):
        self.assertEqual(self.charges([jobstep("RHF-SCF")]), [None])

    def test_inherited_without_output(self):
        steps = [jobstep("DF-RHF-SCF", orbitals(1, 3, [2.0, 1.0])), jobstep("DF-CMRCC")]
        for input_text in (
            "hf",
            "charge=1\n{df-rhf; wf,,sym=1,spin=1}\ndf-cmrcc",
            "set,charge=1\n{df-rhf}\n! nelec=3",
        ):
            self.assertEqual(
                self.charges(steps, input_text=input_text), [1, 1], input_text
            )

    def test_not_inherited_if_the_input_may_change_the_charge(self):
        steps = [jobstep("DF-RHF-SCF", orbitals(1, 3, [2.0, 1.0])), jobstep("DF-CMRCC")]
        for input_text in (
            "{df-rhf}\ncharge=1\ndf-cmrcc",
            "{df-rhf}\nset,charge=1\ndf-cmrcc",
            "{df-rhf}\n{df-cmrcc; wf,15,1,1}",
            "{df-rhf}\n{df-cmrcc; wf,charge=1}",
            "charge=1\nccsd\ncharge=0",
            # With a fixed number of electrons, the charge changes along with the molecule
            "wf,3,1,1\nhf",
            "set,nelec=3\nhf",
            None,
        ):
            self.assertEqual(
                self.charges(steps, input_text=input_text), [1, None], input_text
            )


class TestChargesFromOutput(ChargeTestCase):
    def test_casscf_with_frozen_core(self):
        # Molpro 2022.2
        result = parse_molpro_xml(os.path.join(DATA_DIR, "casscf_frozen_core.xml"))
        self.assertEqual([r.charge for r in result.records], [0, 0])
        self.assertEqual(result.problems, [])

    def test_charge_changes_within_the_job(self):
        steps = [
            jobstep("DF-RHF-SCF"),
            jobstep("DF-CMRCC"),
            jobstep("DF-RHF-SCF"),
            jobstep("DF-CMRCC"),
        ]
        output = (
            integrals(10) + scf(10) + section("DF-CMRCC", "Number of electrons:  10")
        )
        output += scf(9) + section("DF-CMRCC", "Number of electrons:  9")
        self.assertEqual(self.charges(steps, output), [0, 0, 1, 1])

    def test_inherited_by_subsequent_programs(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("CI"), jobstep("CI")]
        output = integrals(10) + scf(9) + section("CI") + section("CI")
        self.assertEqual(
            self.charges(steps, output, input_text="hf\nwf,9\nci\nci"), [1, 1, 1]
        )

    def test_change_of_the_charge_variable(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("CI")]
        output = (
            integrals(10)
            + scf(10)
            + " SETTING CHARGE         =   -1.00000000\n"
            + section("CI")
        )
        self.assertEqual(self.charges(steps, output), [0, -1])

    def test_charge_variable_without_electron_count(self):
        output = " CHARGE          =       1.00000000\n" + section("CI")
        self.assertEqual(self.charges([jobstep("CI")], output), [1])

    def test_ambiguous_charge_is_not_inherited(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("CMRCC"), jobstep("CI")]
        output = integrals(10) + scf(10)
        output += section(
            "CMRCC", "Number of electrons:  10", "Number of electrons:  9"
        ) + section("CI")
        self.assertEqual(self.charges(steps, output), [0, None, None])

    def test_nested_steps_inherit(self):
        nested = jobstep("DF-RHF-SCF")
        steps = [
            jobstep("DF-RHF-SCF"),
            jobstep("OPTG", nested=nested),
            jobstep("DF-RHF-SCF"),
        ]
        output = integrals(10) + scf(9) + section("OPTG") + scf(8)
        # The step after the optimization still finds its own output
        self.assertEqual(
            self.charges(steps, output, input_text="hf\noptg\ncharge=2\nhf"),
            [1, 1, 1, 2],
        )

    def test_step_without_output(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("DF-CMRCC")]
        output = integrals(10) + scf(9)
        self.assertEqual(self.charges(steps, output), [1, 1])
        self.assertEqual(
            self.charges(steps, output, input_text="hf\ncharge=0\nci"), [1, None]
        )

    def test_step_without_output_does_not_take_that_of_a_later_one(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("CI"), jobstep("DF-RHF-SCF")]
        output = (
            integrals(10)
            + section("CI")
            + " SETTING CHARGE         =   1.00000000\n"
            + scf(9)
        )
        # The first step lacks its timing summary. The only one of its kind belongs to the last step
        self.assertEqual(
            self.charges(steps, output, input_text="hf\nci\ncharge=1\nhf"),
            [None, None, 1],
        )

    def test_missing_output_of_the_last_step(self):
        steps = [jobstep("DF-RHF-SCF"), jobstep("DF-RHF-SCF")]
        output = integrals(10) + scf(9)
        self.assertEqual(
            self.charges(steps, output, input_text="hf\ncharge=0\nhf"), [1, None]
        )

    def test_unrelated_output_file(self):
        steps = [jobstep("DF-RHF-SCF")]
        self.assertEqual(self.charges(steps, "nothing of interest\n"), [None])

    def test_xml_takes_precedence_and_contradictions_are_reported(self):
        result = self.parse(
            [jobstep("DF-RHF-SCF", orbitals(1, 3, [2.0, 1.0]))], integrals(10) + scf(10)
        )
        self.assertEqual([r.charge for r in result.records], [1])
        self.assertEqual(len(result.problems), 1)
        self.assertIn("according to the output file", result.problems[0])

    def test_jobs_do_not_inherit_from_each_other(self):
        xml = self.write(
            "calc.1-2.xml",
            '<molpro xmlns="http://www.molpro.net/schema/molpro-output"><job>%s<input><p>hf</p></input></job>'
            "<job>%s<input><p>ci</p></input></job></molpro>"
            % (jobstep("DF-RHF-SCF"), jobstep("CI")),
        )
        self.write("calc.1-2.out", BANNER + integrals(10) + scf(9) + section("CI"))
        self.assertEqual([r.charge for r in parse_molpro_xml(xml).records], [1, None])

    def test_table(self):
        geometry = '<cml:molecule><cml:atomArray><cml:atom elementType="O"/><cml:atom elementType="H"/></cml:atomArray></cml:molecule>'
        self.parse(
            [jobstep("DF-RHF-SCF", geometry)],
            integrals(9) + scf(10),
            input_text="geometry=oh.xyz\ncharge=-1\nhf",
        )
        extraction = extract_table([self.tmp.name])
        row = extraction.table.iloc[0]
        self.assertEqual(
            (row["molecule"], row["molecular_formula"], row["charge"]),
            ("oh", "HO-", -1),
        )
        self.assertEqual(extraction.problems, [])


if __name__ == "__main__":
    unittest.main()
