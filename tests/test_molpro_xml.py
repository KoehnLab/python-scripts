#!/usr/bin/env python3

import os
import tempfile
import unittest

from koehnlab.io.molpro_extract import ExtractionSpec, select_records
from koehnlab.io.molpro_xml import (
    parse_molpro_xml,
    find_xml_files,
    find_input_file,
    hill_formula,
    xyz_names_from_input,
    xyz_sequence_from_input,
    charge_suffix,
    name_molecules,
    ParseResult,
    Record,
)

script_dir: str = os.path.dirname(os.path.realpath(__file__))
data_dir: str = os.path.join(script_dir, "data", "molpro_xml")


# Trimmed from a Molpro job: singlet and triplet geometry of one molecule (same formula)
TWO_GEOMETRIES_XML = """<?xml version="1.0"?>
<molpro xmlns="http://www.molpro.net/schema/molpro-output"
  xmlns:cml="http://www.xml-cml.org/schema" xmlns:stm="http://www.xml-cml.org/schema" xmlns:xhtml="http://www.w3.org/1999/xhtml">
 <job>
  <jobstep command="DF-CASSCF" commandset="MULTI">
   <cml:molecule>
    <cml:atomArray>
     <cml:atom id="a1" elementType="C" x3="0.0" y3="0.0" z3="0.0"/>
     <cml:atom id="a2" elementType="H" x3="0.0" y3="0.0" z3="1.1"/>
    </cml:atomArray>
   </cml:molecule>
   <property name="Energy" method="CASSCF" principal="true" stateSymmetry="1" stateNumber="1" stateMultiplicity="1" value="-38.0"/>
   <summary method="DF-CASSCF" basis="cc-pVDZ" overall_method="DF-CASSCF/cc-pVDZ"/>
  </jobstep>
  <jobstep command="DF-CASSCF" commandset="MULTI">
   <cml:molecule>
    <cml:atomArray>
     <cml:atom id="a1" elementType="C" x3="0.0" y3="0.0" z3="0.0"/>
     <cml:atom id="a2" elementType="H" x3="0.0" y3="0.0" z3="1.2"/>
    </cml:atomArray>
   </cml:molecule>
   <property name="Energy" method="CASSCF" principal="true" stateSymmetry="1" stateNumber="1" stateMultiplicity="3" value="-37.9"/>
   <summary method="DF-CASSCF" basis="cc-pVDZ" overall_method="DF-CASSCF/cc-pVDZ"/>
  </jobstep>
  <input>
   <p>geometry=diphenylcarbene_singlet.xyz</p>
   <p>{df-casscf}</p>
   <p>geometry=diphenylcarbene_triplet.xyz</p>
   <p>{df-casscf}</p>
  </input>
 </job>
</molpro>
"""


# Trimmed from a Molpro 2026.2 job: the CASSCF step has its geometry only inside Molpro's molecule element
WRAPPED_GEOMETRY_XML = """<?xml version="1.0"?>
<molpro xmlns="http://www.molpro.net/schema/molpro-output" xmlns:cml="http://www.xml-cml.org/schema">
 <job>
  <jobstep command="CASSCF" commandset="MULTI">
   <property name="Energy" method="MCSCF" principal="true" stateSymmetry="4" stateNumber="1" stateMultiplicity="2" value="-116.459737356564"/>
   <molecule id="M4C798D6" method="CASSCF">
    <cml:molecule id="M4C798D6" spinMultiplicity="2">
     <cml:symmetry pointGroup="C2v" irreducibleRepresentation="4"/>
     <cml:atomArray>
      <cml:atom id="a1" elementType="C" x3="0.0" y3="0.0" z3="0.439486"/>
      <cml:atom id="a2" elementType="H" x3="0.0" y3="0.0" z3="1.521633"/>
     </cml:atomArray>
    </cml:molecule>
   </molecule>
  </jobstep>
  <jobstep command="CMRCC" commandset="CMRCC">
   <property name="Energy" method="MRCC2" principal="true" stateSymmetry="4" stateNumber="1" stateMultiplicity="2" value="-116.884997099324"/>
  </jobstep>
 </job>
</molpro>
"""


class TestMolproXmlParser(unittest.TestCase):
    def setUp(self):
        self.result = parse_molpro_xml(os.path.join(data_dir, "multi_step.xml"))

    def test_all_properties_are_read(self):
        self.assertEqual(len(self.result.records), 7)

    def test_property_attributes(self):
        energy = self.result.records[0]
        self.assertEqual(energy.property, "Energy")
        self.assertEqual(energy.method, "RHF")
        self.assertEqual(energy.value, -38.0)
        self.assertTrue(energy.principal)
        self.assertEqual(
            (energy.state, energy.irrep, energy.multiplicity), (1, "a1", 2)
        )
        self.assertEqual(energy.point_group, "C2v")
        self.assertEqual(energy.command, "DF-RHF-SCF")
        self.assertEqual(energy.elements, ("C", "H"))

    def test_non_principal_and_non_scalar(self):
        kinetic = self.result.records[1]
        self.assertFalse(kinetic.principal)
        self.assertIsNone(kinetic.state)
        dipole = self.result.records[2]
        self.assertIsNone(dipole.value)
        self.assertEqual(dipole.raw_value, "0.0 0.0 0.115880219390735E-01")

    def test_context_is_inherited_by_steps_without_summary(self):
        # The summary comes after the properties and the CMRCC step has none at all
        cmrcc = [r for r in self.result.records if r.command == "DF-CMRCC"]
        self.assertEqual(len(cmrcc), 2)
        for r in cmrcc:
            self.assertEqual(r.basis_set, "cc-pVDZ")
            self.assertEqual(r.elements, ("C", "H"))
            self.assertIsNone(r.functional)
        self.assertEqual(self.result.records[0].basis_set, "cc-pVDZ")

    def test_messages(self):
        cmrcc = [r for r in self.result.records if r.command == "DF-CMRCC"]
        self.assertEqual(cmrcc[0].messages, ("Warning: Reference energies differ",))
        self.assertFalse(cmrcc[0].errored)
        self.assertTrue(
            any("Reference energies differ" in p for p in self.result.problems)
        )

    def test_nested_steps(self):
        nested = [r for r in self.result.records if r.parent_command == "OPTG"]
        self.assertEqual([r.value for r in nested], [-1.0, -1.5])
        self.assertEqual([r.last_nested for r in nested], [False, True])
        self.assertEqual({r.functional for r in nested}, {"B3LYP"})
        self.assertEqual({r.basis_set for r in nested}, {"def2-SVP"})
        # step_index counts nested steps as well
        self.assertEqual([r.step_index for r in nested], [3, 4])

    def test_basis_from_overall_method(self):
        result = parse_molpro_xml(os.path.join(data_dir, "dft_dispersion.xml"))
        self.assertEqual({r.basis_set for r in result.records}, {"DEF2-TZVP"})

    def test_date(self):
        self.assertEqual(
            {r.date for r in self.result.records}, {"2026-11-19T14:07:21+01:00"}
        )
        result = parse_molpro_xml(os.path.join(data_dir, "dft_dispersion.xml"))
        self.assertEqual({r.date for r in result.records}, {None})

    def test_input_is_available(self):
        text = self.result.inputs[0]
        self.assertIn("geometry=/some/path/ch.xyz", text)
        self.assertIn("include /some/path/ch.xyz", text)

    def test_invalid_xml_is_reported(self):
        result = parse_molpro_xml(os.path.join(data_dir, "invalid.xml"))
        self.assertEqual(result.records, [])
        self.assertEqual(len(result.problems), 1)

    def test_missing_file_is_reported(self):
        result = parse_molpro_xml(os.path.join(data_dir, "does_not_exist.xml"))
        self.assertEqual(len(result.problems), 1)

    def test_find_xml_files(self):
        found = find_xml_files(data_dir)
        self.assertEqual(
            [os.path.basename(f) for f in found],
            [
                "casscf_frozen_core.xml",
                "dft_dispersion.xml",
                "h2o.xml",
                "invalid.xml",
                "multi_step.xml",
            ],
        )
        self.assertEqual(find_xml_files(found[4]), [found[4]])


def _record(job_index=0, elements=(), charge=None):
    return Record(
        source_path="x",
        job_index=job_index,
        step_index=0,
        command="C",
        commandset=None,
        parent_command=None,
        last_nested=False,
        property="Energy",
        method=None,
        value=1.0,
        raw_value="1.0",
        principal=True,
        state=None,
        irrep=None,
        multiplicity=None,
        basis_set=None,
        functional=None,
        elements=elements,
        charge=charge,
    )


_SYMMETRY_XML = """<?xml version="1.0"?>
<molpro xmlns="http://www.molpro.net/schema/molpro-output" xmlns:cml="http://www.xml-cml.org/schema">
 <job>
  <jobstep command="RHF-SCF"><cml:molecule>%s</cml:molecule>
   <property name="Energy" stateSymmetry="%d" stateNumber="1" value="-1.0"/>
  </jobstep>
  <jobstep command="CCSD"><property name="Energy" stateSymmetry="%d" stateNumber="1" value="-2.0"/></jobstep>
  %s
 </job>
</molpro>
"""


class TestSymmetry(unittest.TestCase):
    def _parse(self, symmetry, state_symmetry, second_symmetry, tail=""):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.xml")
            with open(path, "w") as f:
                f.write(
                    _SYMMETRY_XML % (symmetry, state_symmetry, second_symmetry, tail)
                )
            return parse_molpro_xml(path)

    def test_point_group_and_irreps_from_the_table(self):
        tail = (
            '<molecule><cml:molecule><cml:symmetry pointGroup="D2h"/></cml:molecule><symmetry>'
            '<irreducibleRepresentation index="1" id="Ag"/><irreducibleRepresentation index="2" id="B3u"/>'
            "</symmetry></molecule>"
        )
        result = self._parse('<cml:symmetry pointGroup="D2H"/>', 1, 2, tail)
        self.assertEqual(
            [(r.point_group, r.irrep) for r in result.records],
            [("D2h", "ag"), ("D2h", "b3u")],
        )

    def test_double_quote_becomes_double_prime(self):
        tail = (
            '<molecule><cml:molecule><cml:symmetry pointGroup="Cs"/></cml:molecule><symmetry>'
            '<irreducibleRepresentation index="1" id="A\'"/><irreducibleRepresentation index="2" id="A&quot;"/>'
            "</symmetry></molecule>"
        )
        result = self._parse('<cml:symmetry pointGroup="Cs"/>', 1, 2, tail)
        self.assertEqual([r.irrep for r in result.records], ["a'", "a''"])
        # Without a table, the standard irreps are used
        result = self._parse('<cml:symmetry pointGroup="Cs"/>', 1, 2)
        self.assertEqual([r.irrep for r in result.records], ["a'", "a''"])

    def test_c1_and_standard_irreps_without_table(self):
        result = self._parse('<cml:symmetry pointGroup="C1"/>', 1, 1)
        self.assertEqual(
            [(r.point_group, r.irrep) for r in result.records], [("C1", "a")] * 2
        )
        result = self._parse('<cml:symmetry pointGroup="C2v"/>', 2, 4)
        self.assertEqual([r.irrep for r in result.records], ["b1", "a2"])

    def test_molecule_inside_the_step_and_numbered_irreps(self):
        # As written by some Molpro versions: molecule element nested in the step, irreps without names
        xml = """<?xml version="1.0"?>
<molpro xmlns="http://www.molpro.net/schema/molpro-output" xmlns:cml="http://www.xml-cml.org/schema">
 <job>
  <jobstep command="CASSCF">
   <property name="Energy" stateSymmetry="4" stateNumber="1" value="-1.0"/>
   <molecule id="M1"><cml:molecule id="M1"><cml:symmetry pointGroup="C2v" irreducibleRepresentation="4"/></cml:molecule>
    <symmetry><irreducibleRepresentation index="1" id="1"/><irreducibleRepresentation index="4" id="4"/></symmetry>
   </molecule>
  </jobstep>
  <jobstep command="CMRCC"><property name="Energy" stateSymmetry="1" stateNumber="1" value="-2.0"/></jobstep>
 </job>
</molpro>
"""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.xml")
            with open(path, "w") as f:
                f.write(xml)
            result = parse_molpro_xml(path)
        self.assertEqual(
            [(r.point_group, r.irrep) for r in result.records],
            [("C2v", "a2"), ("C2v", "a1")],
        )
        self.assertFalse([p for p in result.problems if "irrep" in p])

    def test_unknown_irrep_is_reported(self):
        result = self._parse('<cml:symmetry pointGroup="C1"/>', 1, 3)
        self.assertEqual(result.records[1].irrep, None)
        self.assertTrue(any("unknown irrep 3" in p for p in result.problems))


class TestMoleculeNaming(unittest.TestCase):
    def test_hill_formula(self):
        self.assertEqual(
            hill_formula(["H", "C", "C", "C", "H", "H", "H", "H", "H"]), "C3H6"
        )
        self.assertEqual(hill_formula(["O", "H", "H"]), "H2O")
        self.assertEqual(hill_formula(["N", "O", "O", "C", "H", "H", "H"]), "CH3NO2")
        self.assertEqual(hill_formula(["Cl", "Na"]), "ClNa")
        self.assertEqual(hill_formula(["Zn"]), "Zn")

    def test_xyz_names(self):
        self.assertEqual(
            xyz_names_from_input("basis=vdz\ngeometry=/a/b/allyl.xyz\nhf"), ["allyl"]
        )
        self.assertEqual(
            xyz_names_from_input("geom=a.xyz\nhf\ngeometry=b.xyz\ngeometry=a.xyz"),
            ["a", "b"],
        )
        # Inline geometries and other formats do not give a name
        self.assertEqual(
            xyz_names_from_input("geometry={O;H,O,1.0}\ngeometry=foo.zmat"), []
        )

    def test_geometry_inside_molpro_molecule_element(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "wrapped.xml")
            with open(path, "w") as file:
                file.write(WRAPPED_GEOMETRY_XML)
            result = parse_molpro_xml(path)
        name_molecules(result)

        # The CMRCC step has no geometry of its own and inherits that of the CASSCF step
        self.assertEqual([r.command for r in result.records], ["CASSCF", "CMRCC"])
        for record in result.records:
            self.assertEqual(record.molecular_formula, "CH")
            self.assertEqual(record.point_group, "C2v")

    def test_charge_suffix(self):
        self.assertEqual(
            [charge_suffix(c) for c in (None, 0, 1, -1, 2, -2, 12)],
            ["", "", "+", "-", "2+", "2-", "12+"],
        )

    def test_formula_carries_the_charge(self):
        water = ("O", "H", "H")
        records = [_record(elements=water, charge=c) for c in (0, 1, -2, None)]
        result = ParseResult(
            path="a.xml", inputs={0: "geometry=water.xyz"}, records=records
        )
        name_molecules(result)
        self.assertEqual(
            [r.molecular_formula for r in records], ["H2O", "H2O+", "H2O2-", "H2O"]
        )
        # The charge does not matter for the assignment of the name
        self.assertEqual({r.molecule for r in records}, {"water"})

    def test_xyz_name_is_preferred(self):
        result = parse_molpro_xml(os.path.join(data_dir, "multi_step.xml"))
        name_molecules(result)
        self.assertEqual({r.molecule for r in result.records}, {"ch"})
        self.assertEqual(result.records[0].molecular_formula, "CH")

    def test_no_name_for_inline_geometry(self):
        result = ParseResult(
            path="a.1-2.xml",
            inputs={0: "geometry={O;H,O,1.0}"},
            records=[_record(elements=("O", "H", "H"))],
        )
        name_molecules(result)
        self.assertIsNone(result.records[0].molecule)
        self.assertEqual(result.records[0].molecular_formula, "H2O")

    def test_multiple_molecules_in_one_job(self):
        records = [
            _record(elements=("O", "H", "H")),
            _record(elements=("O", "H", "H")),
            _record(elements=("C", "O", "O")),
        ]
        result = ParseResult(
            path="a.xml",
            inputs={0: "geometry=water.xyz\ngeometry=co2.xyz"},
            records=records,
        )
        name_molecules(result)
        self.assertEqual([r.molecule for r in records], ["water", "water", "co2"])
        self.assertEqual([r.molecular_formula for r in records], ["H2O", "H2O", "CO2"])

    def test_same_formula_geometries_get_their_own_names(self):
        # Singlet and triplet geometry of one molecule: same formula, different coordinates
        atoms = ("C", "H", "H")
        records = [
            _record(elements=atoms),
            _record(elements=atoms),
            _record(elements=atoms),
            _record(elements=atoms),
        ]
        for record, index in zip(records, (0, 0, 1, 1)):
            record.geometry_index = index
        result = ParseResult(
            path="a.xml",
            inputs={0: "geometry=s.xyz\n{casscf}\ngeometry=t.xyz\n{casscf}"},
            records=records,
        )
        name_molecules(result)
        self.assertEqual([r.molecule for r in records], ["s", "s", "t", "t"])

    def test_repeated_geometry_file_is_one_geometry(self):
        self.assertEqual(
            xyz_sequence_from_input("geometry=a.xyz\ngeometry=a.xyz\ngeometry=b.xyz"),
            ["a", "b"],
        )
        self.assertEqual(
            xyz_sequence_from_input("geometry=a.xyz\ngeometry=b.xyz\ngeometry=a.xyz"),
            ["a", "b", "a"],
        )

    def test_geometry_index_follows_coordinate_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "two_geometries.xml")
            with open(path, "w") as f:
                f.write(TWO_GEOMETRIES_XML)
            result = parse_molpro_xml(path)
        self.assertEqual(
            [r.geometry_index for r in result.records],
            sorted(r.geometry_index for r in result.records),
        )
        name_molecules(result)
        self.assertEqual(
            {r.molecule for r in result.records},
            {"diphenylcarbene_singlet", "diphenylcarbene_triplet"},
        )

    def test_ambiguous_xyz_names_give_no_name(self):
        records = [_record(elements=("O", "H", "H"))]
        result = ParseResult(
            path="a.xml", inputs={0: "geometry=a.xyz\ngeometry=b.xyz"}, records=records
        )
        name_molecules(result)
        self.assertIsNone(records[0].molecule)

    def test_no_name_without_geometry_and_xyz_file(self):
        records = [_record()]
        result = ParseResult(path="/x/foo.20261119-130642-ab12.xml", records=records)
        name_molecules(result)
        self.assertIsNone(records[0].molecule)
        self.assertIsNone(records[0].molecular_formula)

    def test_xyz_name_without_geometry(self):
        records = [_record()]
        name_molecules(
            ParseResult(path="a.xml", inputs={0: "geometry=water.xyz"}, records=records)
        )
        self.assertEqual(records[0].molecule, "water")

    def test_jobs_are_named_independently(self):
        records = [
            _record(job_index=0, elements=("O", "H", "H")),
            _record(job_index=1, elements=("C", "O", "O")),
        ]
        result = ParseResult(
            path="a.xml",
            inputs={0: "geometry=water.xyz", 1: "geometry=co2.xyz"},
            records=records,
        )
        name_molecules(result)
        self.assertEqual([r.molecule for r in records], ["water", "co2"])


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.result = parse_molpro_xml(os.path.join(data_dir, "multi_step.xml"))
        name_molecules(self.result)

    def select(self, **kwargs):
        return select_records(self.result, ExtractionSpec(**kwargs))

    def test_default_selection(self):
        selected = self.select()
        # RHF energy, CMRCC total and excitation energy, and only the last RKS energy of the geometry optimization
        self.assertEqual([r.value for r in selected], [-38.0, -38.5, 0.25, -1.5])

    def test_nested_steps(self):
        self.assertEqual(
            [r.value for r in self.select(nested_steps="none")], [-38.0, -38.5, 0.25]
        )
        self.assertEqual(
            [r.value for r in self.select(nested_steps="all")],
            [-38.0, -38.5, 0.25, -1.0, -1.5],
        )
        with self.assertRaises(ValueError):
            ExtractionSpec(nested_steps="first")

    def test_property_selection(self):
        self.assertEqual(
            [r.property for r in self.select(properties=("exc. energy",))],
            ["Exc. energy"],
        )
        # None selects everything that is principal
        self.assertEqual(len(self.select(properties=None)), 5)
        self.assertEqual(
            len(self.select(properties=None, principal_only=False, nested_steps="all")),
            7,
        )

    def test_scf_suffix_is_only_stripped_if_not_in_input(self):
        self.assertEqual(self.select()[0].command, "DF-RHF")
        self.result.inputs[0] += "\n{df-rhf-scf}"
        self.assertEqual(self.select()[0].command, "DF-RHF-SCF")
        self.assertEqual(self.select(strip_scf_suffix=False)[0].command, "DF-RHF-SCF")

    def test_dispersion_correction(self):
        result = parse_molpro_xml(os.path.join(data_dir, "dft_dispersion.xml"))
        selected = select_records(result)
        self.assertEqual(
            [(r.property, r.method) for r in selected], [("Energy", "RKS+D4")]
        )
        selected = select_records(result, ExtractionSpec(merge_dispersion=False))
        self.assertEqual(selected[0].method, "RKS")
        # The correction is available as a property of its own
        selected = select_records(
            result,
            ExtractionSpec(properties=("dispersion correction",), principal_only=False),
        )
        self.assertEqual(selected[0].method, "PBE D4")

    def test_errored_steps_are_skipped(self):
        for r in self.result.records:
            if r.command == "DF-CMRCC":
                r.errored = True
        self.assertEqual([r.value for r in self.select()], [-38.0, -1.5])
        self.assertEqual(len(self.select(skip_errored_steps=False)), 4)

    def test_no_label_by_default(self):
        self.assertEqual({r.label for r in self.select()}, {None})

    def test_fixed_label(self):
        self.assertEqual({r.label for r in self.select(label="CAS(3,3)")}, {"CAS(3,3)"})
        self.assertEqual({r.label for r in self.select(label="")}, {None})

    def test_label_from_path(self):
        self.result.path = "/data/active_space/run.1-2.xml"
        self.assertEqual(
            {r.label for r in self.select(label_from_path=r"/([^/]+)/[^/]+$")},
            {"active_space"},
        )
        # Without capture group the whole match is used
        self.assertEqual(
            {r.label for r in self.select(label_from_path="old_data|active_space")},
            {"active_space"},
        )
        self.assertEqual(
            {r.label for r in self.select(label_from_path="old_data")}, {None}
        )

    def test_label_from_input(self):
        self.assertEqual(
            {r.label for r in self.select(label_from_input=r"^basis=(\S+)")},
            {"cc-pVDZ"},
        )
        self.assertEqual(
            {r.label for r in self.select(label_from_input=r"nothing")}, {None}
        )
        # A capture group that does not take part in the match gives no label
        self.assertEqual(
            {r.label for r in self.select(label_from_input=r"(nothing)?basis")}, {None}
        )

    def test_label_parts_are_combined(self):
        self.result.path = "/data/ref/run.1-2.xml"
        selected = self.select(
            label="x", label_from_path="ref", label_from_input=r"basis=(\S+)"
        )
        self.assertEqual({r.label for r in selected}, {"x | ref | cc-pVDZ"})

    def test_label_is_per_job(self):
        self.result.records[0].job_index = 1
        self.result.inputs[1] = "basis=vtz"
        labels = {
            (r.job_index, r.label) for r in self.select(label_from_input=r"basis=(\S+)")
        }
        self.assertEqual(labels, {(0, "cc-pVDZ"), (1, "vtz")})

    def test_invalid_regular_expression(self):
        with self.assertRaises(ValueError):
            ExtractionSpec(label_from_path="(")

    def test_records_are_not_modified(self):
        self.select()
        self.assertEqual(self.result.records[0].command, "DF-RHF-SCF")


NO_INPUT_XML = """<?xml version="1.0"?>
<molpro xmlns="http://www.molpro.net/schema/molpro-output"><job>
 <jobstep command="DF-RHF-SCF"><property name="Energy" method="RHF" principal="true" value="-1.0"/></jobstep>
</job></molpro>
"""


class TestInputFileFallback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def touch(self, name, content=""):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_prefix_match(self):
        xml = self.touch("calc.20261119-130642-ab12.xml", NO_INPUT_XML)
        inp = self.touch("calc.inp", "basis=vdz\n  geometry=water.xyz\n")
        self.assertEqual(find_input_file(xml), inp)
        result = parse_molpro_xml(xml)
        self.assertEqual(result.inputs[0], "basis=vdz\ngeometry=water.xyz")
        self.assertEqual(result.problems, [])
        name_molecules(result)
        self.assertEqual(result.records[0].molecule, "water")

    def test_exact_match_and_longest_prefix(self):
        xml = self.touch("calc_dz.1-2.xml")
        self.touch("calc.inp")
        self.touch("calc_dz.inp")
        exact = self.touch("calc_dz.1-2.inp")
        self.assertEqual(find_input_file(xml), exact)
        os.remove(exact)
        self.assertEqual(
            find_input_file(xml), os.path.join(self.tmp.name, "calc_dz.inp")
        )

    def test_no_false_matches(self):
        xml = self.touch("calc_dz_gecco.1-2.xml")
        # Only '.' separates the base name from the scheduler ID; similar but different names must not match
        self.touch("calc.inp")
        self.touch("calc_dz_gecco_other.inp")
        self.assertIsNone(find_input_file(xml))

    def test_missing_input_is_reported(self):
        xml = self.touch("calc.xml", NO_INPUT_XML)
        result = parse_molpro_xml(xml)
        self.assertEqual(result.inputs, {})
        self.assertEqual(len(result.problems), 1)

    def test_output_echo_is_preferred_to_input_file(self):
        xml = self.touch("calc.xml", NO_INPUT_XML)
        self.touch("calc.inp", "geometry=wrong.xyz\n")
        self.touch(
            "calc.out",
            " Variables initialized (939), CPU time= 0.00 sec\n basis=vdz\n geometry=water.xyz\n"
            " Including file /a/water.xyz\n \n {hf}\n Commands  initialized (796), CPU time= 0.01 sec\n"
            "1\n  ***  PROGRAM SYSTEM MOLPRO  ***\n",
        )
        result = parse_molpro_xml(xml)
        self.assertEqual(
            result.inputs[0],
            "basis=vdz\ngeometry=water.xyz\ninclude /a/water.xyz\n\n{hf}",
        )
        self.assertEqual(result.problems, [])

    def test_output_without_echo_falls_back_to_input_file(self):
        xml = self.touch("calc.xml", NO_INPUT_XML)
        self.touch("calc.inp", "geometry=water.xyz\n")
        self.touch("calc.out", " no echo here\n")
        self.assertEqual(parse_molpro_xml(xml).inputs[0], "geometry=water.xyz")

    def test_input_in_xml_takes_precedence(self):
        xml = os.path.join(data_dir, "multi_step.xml")
        self.assertIn("geometry=/some/path/ch.xyz", parse_molpro_xml(xml).inputs[0])


if __name__ == "__main__":
    unittest.main()
