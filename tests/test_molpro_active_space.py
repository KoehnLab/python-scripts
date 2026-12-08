#!/usr/bin/env python3

import os
import unittest
from typing import Optional

from koehnlab.io.molpro_output import ActiveSpace, parse_molpro_output
from koehnlab.io.molpro_table import extract_table

from .test_molpro_charge import (
    BANNER,
    DATA_DIR,
    ChargeTestCase,
    integrals,
    jobstep,
    section,
)

MULTI = "MULTI (Direct Multiconfiguration SCF)"


def orbital_counts(**counts) -> tuple:
    """Lines like 'Number of closed-shell orbitals:  40 ( 16 10 10 4 )' for e.g. closed_shell=(16, 10, 10, 4)"""
    return tuple(
        "Number of %s orbitals:  %d (  %s )"
        % (
            kind.replace("_shell", "-shell").replace("_", " "),
            sum(n),
            "  ".join(map(str, n)),
        )
        for kind, n in counts.items()
    )


def active_electrons(n: int) -> str:
    return (
        "Number of active electrons:   %d    Spin symmetry=Singlet   Space symmetry=1"
        % n
    )


class TestActiveSpaceFromOutput(ChargeTestCase):
    def active_space(self, header: str, *lines: str) -> Optional[ActiveSpace]:
        path = self.write("a.out", BANNER + section("X", *lines, header=header))
        return parse_molpro_output(path)[-1].active_space

    def test_multi_with_symmetry(self):
        lines = orbital_counts(closed_shell=(16, 10, 10, 4), active=(2, 1, 1, 1)) + (
            active_electrons(6),
            active_electrons(6),
        )
        self.assertEqual(
            self.active_space(MULTI, *lines),
            ActiveSpace((2, 1, 1, 1), (16, 10, 10, 4), 6),
        )

    def test_multi_with_frozen_core(self):
        lines = orbital_counts(frozen_core=(4,), closed_shell=(11,), active=(2,)) + (
            active_electrons(2),
        )
        self.assertEqual(self.active_space(MULTI, *lines), ActiveSpace((2,), (15,), 2))

    def test_different_numbers_of_electrons(self):
        lines = orbital_counts(closed_shell=(11,), active=(2,)) + (
            active_electrons(2),
            active_electrons(1),
        )
        self.assertEqual(
            self.active_space(MULTI, *lines),
            ActiveSpace((2,), (11,), None, ambiguous=True),
        )

    def test_correlation_programs(self):
        lines = ("Number of electrons:                 86",) + orbital_counts(
            core=(10, 6, 6, 2), closed_shell=(6, 4, 4, 2), active=(2, 1, 1, 1)
        )
        # NEVPT prints further counts without distribution over irreps or with a different meaning
        later = (
            "Number of inactive orbitals:  16  10  10   4",
            "Number of core orbitals:       16",
        )
        for header in (
            "RS2C (Multireference RS Perturbation Theory)",
            "CMRCC (Internally contracted)",
            "NEVPT (Multireference)",
        ):
            self.assertEqual(
                self.active_space(header, *lines, *later),
                ActiveSpace((2, 1, 1, 1), (16, 10, 10, 4), 6),
            )

    def test_gecco(self):
        lines = orbital_counts(core=(6,), inactive=(18,), active=(2,)) + (
            "         electrons = 50",
        )
        self.assertEqual(
            self.active_space("CMRCC (Interface to GeCCo)", *lines),
            ActiveSpace((2,), (24,), 2),
        )

    def test_mrci_without_number_of_electrons(self):
        lines = orbital_counts(
            core=(4, 0, 2, 0), closed_shell=(6, 2, 4, 1), active=(1, 0, 1, 0)
        )
        space = self.active_space("CIC (Multireference CI, CW-contracted)", *lines)
        self.assertEqual(space, ActiveSpace((1, 0, 1, 0), (10, 2, 6, 1), None))

    def test_other_programs(self):
        lines = orbital_counts(core=(1,), closed_shell=(3,), active=(1,))
        self.assertIsNone(
            self.active_space("CCSD (Unrestricted open-shell coupled cluster)", *lines)
        )
        self.assertIsNone(self.active_space("AVAS", *lines))
        self.assertIsNone(
            self.active_space(MULTI, *orbital_counts(closed_shell=(5,), active=(0,)))
        )

    def test_real_output(self):
        # Molpro 2022.2
        segments = parse_molpro_output(os.path.join(DATA_DIR, "casscf_frozen_core.out"))
        expected = ActiveSpace((2,), (15,), 2)
        self.assertEqual([s.active_space for s in segments], [None, expected, expected])


def multi(program: str, electrons: int, active: int, closed: int) -> str:
    return section(
        program,
        *orbital_counts(closed_shell=(closed,), active=(active,)),
        active_electrons(electrons),
        header=MULTI
    )


def mrci(active: int, core: int, closed: int) -> str:
    return section(
        "CIC",
        *orbital_counts(core=(core,), closed_shell=(closed,), active=(active,)),
        header="CIC (Multireference CI)"
    )


class TestActiveSpaceOfSteps(ChargeTestCase):
    def spaces(self, steps, output: Optional[str], input_text: str = "hf") -> list:
        records = self.parse(
            steps, None if output is None else integrals(16) + output, input_text
        ).records
        return [(r.active_space, r.active_occ, r.inactive_occ) for r in records]

    def test_mrci_takes_electrons_of_the_same_orbitals(self):
        spaces = self.spaces(
            [jobstep("MULTI"), jobstep("CIC"), jobstep("CIC")],
            multi("MULTI", 2, 2, 7) + mrci(2, 3, 4) + mrci(3, 3, 4),
        )
        self.assertEqual(
            spaces, [("CAS(2,2)", "2", "7"), ("CAS(2,2)", "2", "7"), (None, "3", "7")]
        )

    def test_mrci_electrons_unknown_if_earlier_steps_disagree(self):
        output = multi("MULTI", 2, 2, 7) + multi("MULTI", 1, 2, 7) + mrci(2, 3, 4)
        spaces = self.spaces(
            [jobstep("MULTI"), jobstep("MULTI"), jobstep("CIC")], output
        )
        self.assertEqual(spaces[-1], (None, "2", "7"))

    def test_mrci_electrons_unknown_after_ambiguous_multi(self):
        ambiguous = section(
            "MULTI",
            *orbital_counts(closed_shell=(7,), active=(2,)),
            active_electrons(2),
            active_electrons(1),
            header=MULTI
        )
        steps = [jobstep("MULTI"), jobstep("MULTI"), jobstep("CIC")]
        self.assertEqual(
            self.spaces(steps, multi("MULTI", 2, 2, 7) + ambiguous + mrci(2, 3, 4))[-1],
            (None, "2", "7"),
        )

    def test_mrci_with_own_wavefunction(self):
        steps = [jobstep("MULTI"), jobstep("CIC")]
        output = multi("MULTI", 2, 2, 7) + mrci(2, 3, 4)
        for block in ("{ci;wf,15,1,1}", "{mrci\nwf,charge=1}", "ci;wf,nelec=15"):
            with self.subTest(block):
                self.assertEqual(
                    self.spaces(steps, output, "{multi}\n" + block)[-1],
                    (None, "2", "7"),
                )
        # Setting only symmetry and spin does not change the number of electrons
        self.assertEqual(
            self.spaces(steps, output, "{multi;wf,16,1,0}\n{ci;wf,sym=1,spin=0}")[-1],
            ("CAS(2,2)", "2", "7"),
        )

    def test_mrci_electrons_unknown_for_another_charge(self):
        output = (
            multi("MULTI", 2, 2, 7)
            + " SETTING CHARGE         =   1.0\n"
            + mrci(2, 3, 4)
        )
        self.assertEqual(
            self.spaces([jobstep("MULTI"), jobstep("CIC")], output)[-1],
            (None, "2", "7"),
        )

    def test_nested_steps_inherit_from_the_same_command(self):
        optimization = jobstep("OPTG", nested=jobstep("CASSCF"))
        spaces = self.spaces(
            [jobstep("CASSCF"), optimization],
            multi("CASSCF", 2, 2, 7) + section("OPTG"),
        )
        self.assertEqual(
            spaces, [("CAS(2,2)", "2", "7"), (None, None, None), ("CAS(2,2)", "2", "7")]
        )

    def test_nested_steps_do_not_inherit_if_ambiguous(self):
        optimization = jobstep("OPTG", nested=jobstep("CASSCF"))
        output = multi("CASSCF", 2, 2, 7) + multi("CASSCF", 4, 4, 6) + section("OPTG")
        self.assertEqual(
            self.spaces([jobstep("CASSCF"), jobstep("CASSCF"), optimization], output)[
                -1
            ],
            (None, None, None),
        )

    def test_without_output(self):
        self.assertEqual(self.spaces([jobstep("CASSCF")], None), [(None, None, None)])

    def test_table(self):
        # Molpro 2022.2
        table = extract_table([os.path.join(DATA_DIR, "casscf_frozen_core.xml")]).table
        self.assertEqual(list(table["active_space"]), ["CAS(2,2)"])
        self.assertEqual(list(table["active_occ"]), ["2"])
        self.assertEqual(list(table["inactive_occ"]), ["15"])


def natural_orbitals(*orbitals) -> str:
    """The orbital dump of a MULTI step, given as (occupation, irrep) pairs"""
    content = "".join(
        '<orbital occupation="%s" symmetryID="%d"/>' % o for o in orbitals
    )
    return (
        '<molecule><orbitals method="MCSCF" spin="closed">%s</orbitals></molecule>'
        % content
    )


def mcscf_step(content: str) -> str:
    return jobstep("CASSCF", content).replace(
        'command="CASSCF"', 'command="CASSCF" commandset="MULTI"'
    )


class TestActiveSpaceFromOrbitals(ChargeTestCase):
    C2V = '<cml:molecule><cml:symmetry pointGroup="C2v"/></cml:molecule>'

    def spaces(self, orbitals: str, output: Optional[str] = None) -> list:
        records = self.parse([mcscf_step(self.C2V + orbitals)], output).records
        return [(r.active_space, r.active_occ, r.inactive_occ) for r in records]

    def test_occupation_numbers(self):
        orbitals = natural_orbitals(
            ("2.0", 1), ("2.0", 3), ("1.9", 1), ("1.0", 2), ("0.1", 1)
        )
        self.assertEqual(self.spaces(orbitals), [("CAS(3,3)", "2,1,0,0", "1,0,1,0")])

    def test_exactly_doubly_occupied_active_orbitals_are_not_recognized(self):
        self.assertEqual(
            self.spaces(natural_orbitals(("2.0", 1), ("2.0", 1))), [(None, None, None)]
        )

    def test_malformed_orbitals_are_reported(self):
        for orbital in (("****", 1), ("1.0", "")):
            with self.subTest(orbital):
                content = (
                    '<molecule><orbitals method="MCSCF"><orbital occupation="%s" symmetryID="%s"/></orbitals></molecule>'
                    % orbital
                )
                result = self.parse([mcscf_step(content)])
                self.assertIsNone(result.records[0].active_occ)
                self.assertIn("invalid orbital data", result.problems[0])
                self.assertEqual(result.records[0].job_alerts, len(result.problems))

    def test_output_takes_precedence(self):
        output = integrals(10) + multi("CASSCF", 4, 4, 3)
        self.assertEqual(
            self.spaces(natural_orbitals(("2.0", 1), ("1.0", 2)), output),
            [("CAS(4,4)", "4", "3")],
        )

    def test_real_xml(self):
        # Molpro 2027.1; agrees with closed,... and occ,... of the input
        table = extract_table([os.path.join(DATA_DIR, "h2o.xml")]).table
        casscf = table[table["command"] == "CASSCF"]
        self.assertEqual(list(casscf["active_occ"]), ["2,1,1,0", "2,1,1,0", "3,1,1,0"])
        self.assertEqual(
            list(casscf["active_space"]), ["CAS(4,4)", "CAS(3,4)", "CAS(6,5)"]
        )


if __name__ == "__main__":
    unittest.main()
