"""Parser for the XML output of Molpro.

The parser itself is independent of any table library and of any output format. It turns an XML file into a flat list of
:class:`Record` objects (one per ``<property>`` element) that carry the context in which the value was computed (job step,
basis set, geometry, warnings, ...). Further processing (filtering, naming molecules, building a table, writing files) is
done by other modules.
"""

import os
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import lxml.etree as etree

from .molpro_output import (
    ActiveSpace,
    find_output_file,
    normalize_program,
    parse_molpro_output,
    read_output_input,
)

MOLPRO_NS = "http://www.molpro.net/schema/molpro-output"
CML_NS = "http://www.xml-cml.org/schema"


def _q(tag: str, ns: str = MOLPRO_NS) -> str:
    return "{%s}%s" % (ns, tag)


@dataclass
class Record:
    """A single ``<property>`` element together with the context it was reported in"""

    source_path: str
    job_index: int
    # Index of the job step in document order (counting nested steps, e.g. from geometry optimizations, as well)
    step_index: int
    command: str
    commandset: Optional[str]
    # Command of the enclosing job step, if this step is nested (e.g. "OPTG"); None for top-level steps
    parent_command: Optional[str]
    # True if this is the last nested step of its parent
    last_nested: bool
    property: str
    method: Optional[str]
    # Scalar value. None for non-scalar properties (e.g. dipole moments), see raw_value
    value: Optional[float]
    raw_value: str
    principal: bool
    state: Optional[int]
    # Lowercase name of the irreducible representation of the state (e.g. "ag", "b3u"), see _irrep_name
    irrep: Optional[str]
    multiplicity: Optional[int]
    # Basis set and functional are taken from the <summary> of the step; steps without summary inherit from earlier steps
    basis_set: Optional[str]
    functional: Optional[str]
    # Chemical elements of the geometry that is active in this step (inherited from earlier steps if the step has none)
    elements: tuple = ()
    # Number of geometry changes in the job before this step (consecutive steps on the same coordinates share the number)
    geometry_index: int = 0
    # "<Type>: <message>" for all <error> elements of the step
    messages: tuple = ()
    errored: bool = False
    # Number of alerts (entries of ParseResult.problems) raised while processing the job of this record
    job_alerts: int = 0
    # Total charge of the step, None if unknown (see _ChargeTracker)
    charge: Optional[int] = None
    # Name of the (abelian) point group used in the step, e.g. "C2v" or "D2h"; "C1" without symmetry
    point_group: Optional[str] = None
    # Active space of multireference calculations (see _ActiveSpaceTracker): "CAS(<electrons>,<orbitals>)" and the numbers of
    # active and of doubly occupied orbitals per irrep, e.g. "2,1,1,1"
    active_space: Optional[str] = None
    active_occ: Optional[str] = None
    inactive_occ: Optional[str] = None
    # Filled in by name_molecules()
    molecule: Optional[str] = None
    molecular_formula: Optional[str] = None
    # ISO 8601 timestamp of the job (dc:date metadata), e.g. "2026-11-19T14:07:21+01:00"
    date: Optional[str] = None
    # Free text that distinguishes calculations on the same molecule and basis set (see ExtractionSpec). Set by select_records()
    label: Optional[str] = None


@dataclass
class ParseResult:
    path: str
    records: list = field(default_factory=list)
    # Text of the (original) input for each job, keyed by job index
    inputs: dict = field(default_factory=dict)
    # Human-readable descriptions of anything that went wrong (invalid file, steps with errors, ...)
    problems: list = field(default_factory=list)


def _int_or_none(value: Optional[str]) -> Optional[int]:
    return int(value) if value is not None else None


def _parse_scalar(raw: str) -> Optional[float]:
    try:
        return float(raw.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _basis_from_overall_method(overall_method: Optional[str]) -> Optional[str]:
    """Older Molpro versions only report e.g. overall_method="DF-RKS/DEF2-TZVP" in the summary"""
    if overall_method and "/" in overall_method:
        return overall_method.split("/", 1)[1]
    return None


INPUT_FILE_SUFFIXES = (".inp", ".com")


def find_input_file(xml_path: str) -> Optional[str]:
    """Looks for the Molpro input file belonging to an XML file in the same directory.

    The input file has the same base name as the XML file or a base name that is a prefix of it, followed by a '.', which
    accounts for IDs of the scheduler that are appended to the names of output files (e.g. 'calc.inp' for
    'calc.20261119-130642-ab12.xml'). The longest matching base name wins.
    """
    directory = os.path.dirname(xml_path) or "."
    xml_stem = os.path.splitext(os.path.basename(xml_path))[0]
    try:
        entries = os.listdir(directory)
    except OSError:
        return None

    best = None
    for entry in entries:
        stem, suffix = os.path.splitext(entry)
        if suffix not in INPUT_FILE_SUFFIXES or not (
            xml_stem == stem or xml_stem.startswith(stem + ".")
        ):
            continue
        key = (len(stem), -INPUT_FILE_SUFFIXES.index(suffix))
        if best is None or key > best[0]:
            best = (key, entry)
    return os.path.join(directory, best[1]) if best else None


def _read_input_file(path: str) -> Optional[str]:
    try:
        with open(path, errors="replace") as f:
            return "\n".join(line.strip() for line in f)
    except OSError:
        return None


def _job_date(job) -> Optional[str]:
    for metadata in job.iter(_q("metadata", CML_NS)):
        if metadata.get("name") == "dc:date":
            return metadata.get("content")
    return None


def _input_text(job) -> Optional[str]:
    input_elem = job.find(_q("input"))
    if input_elem is None:
        return None
    lines = []
    for child in input_elem:
        if child.tag == _q("p"):
            lines.append("".join(child.itertext()).strip())
        elif child.tag == _q("include"):
            # Keep includes as they carry the path to the used geometry file
            lines.append("include %s" % child.get("file", ""))
    return "\n".join(lines)


def _step_elements(job):
    """Yields (step element, parent command or None, is last nested step) in document order"""
    for step in job.iter(_q("jobstep")):
        parent = step.getparent()
        if parent.tag == _q("jobstep"):
            siblings = [s for s in parent if s.tag == _q("jobstep")]
            yield step, parent.get("command"), siblings[-1] is step
        else:
            yield step, None, False


def _cml_molecule_of_step(step):
    """CML molecule with the geometry of a step (None if it has none)"""
    molecule = step.find(_q("molecule", CML_NS))
    if molecule is None:
        # Some steps (e.g. CASSCF in Molpro 2026.2) only have it inside Molpro's own molecule element
        molecule = step.find("%s/%s" % (_q("molecule"), _q("molecule", CML_NS)))
    return molecule


def _atoms_of_step(step) -> list:
    molecule = _cml_molecule_of_step(step)
    if molecule is None:
        return []
    return molecule.findall("%s/%s" % (_q("atomArray", CML_NS), _q("atom", CML_NS)))


def _elements_of_step(step) -> tuple:
    return tuple(a.get("elementType") for a in _atoms_of_step(step))


def _coordinates_of_step(step) -> tuple:
    """Element symbols and raw coordinate strings of the geometry of a step (empty if it has none)"""
    return tuple(
        (a.get("elementType"), a.get("x3"), a.get("y3"), a.get("z3"))
        for a in _atoms_of_step(step)
    )


# Irreps of the abelian point groups in the order in which Molpro numbers them. Only used if the XML file lacks the table
STANDARD_IRREPS = {
    "C1": ("a",),
    "Ci": ("ag", "au"),
    "C2": ("a", "b"),
    "Cs": ("a'", "a''"),
    "D2": ("a", "b3", "b2", "b1"),
    "C2v": ("a1", "b1", "b2", "a2"),
    "C2h": ("ag", "au", "bu", "bg"),
    "D2h": ("ag", "b3u", "b2u", "b1g", "b1u", "b2g", "b3g", "au"),
}


def _normalize_irrep(name: str) -> str:
    """Lowercase irrep name; Molpro writes a double prime as a double quote (a"), which becomes two primes (a'')"""
    return name.strip().lower().replace('"', "''")


def _point_group_name(name: str) -> str:
    """Point group names have a capital first letter followed by lowercase letters, e.g. C2v"""
    return name.strip().capitalize()


def _point_group_of_step(step) -> Optional[str]:
    molecule = _cml_molecule_of_step(step)
    symmetry = None if molecule is None else molecule.find(_q("symmetry", CML_NS))
    if symmetry is not None and symmetry.get("pointGroup"):
        return _point_group_name(symmetry.get("pointGroup"))
    return None


def _irrep_tables_of_job(job) -> dict:
    """Irreps ({Molpro's index: lowercase name}) listed in the job, for each point group that occurs there"""
    tables: dict = {}
    # The molecule elements are children of the job or, in some Molpro versions, of the job step
    for molecule in job.iter(_q("molecule")):
        symmetry = molecule.find(_q("symmetry"))
        cml_symmetry = molecule.find(
            "%s/%s" % (_q("molecule", CML_NS), _q("symmetry", CML_NS))
        )
        if symmetry is None:
            continue
        table = {
            int(irrep.get("index")): _normalize_irrep(irrep.get("id", ""))
            for irrep in symmetry.findall(_q("irreducibleRepresentation"))
            # Some Molpro versions only number the irreps (id="1"), which is no name. These are taken from STANDARD_IRREPS
            if irrep.get("index", "").isdigit()
            and irrep.get("id", "").strip()
            and not irrep.get("id", "").strip().isdigit()
        }
        point_group = (
            _point_group_name(cml_symmetry.get("pointGroup"))
            if cml_symmetry is not None and cml_symmetry.get("pointGroup")
            else None
        )
        tables.setdefault(point_group, table)
    return tables


def _irrep_name(
    index: Optional[int], point_group: Optional[str], tables: dict
) -> Optional[str]:
    """Name of the irrep with Molpro's number index; None if unknown"""
    if index is None:
        return None
    table = tables.get(point_group)
    if table is None and point_group is None and len(tables) == 1:
        table = next(iter(tables.values()))
    if table is not None and index in table:
        return table[index]
    standard = STANDARD_IRREPS.get(point_group or "")
    if standard is not None and 1 <= index <= len(standard):
        return standard[index - 1]
    return None


def _charge_from_orbitals(step) -> Optional[int]:
    """Total charge according to the orbitals that the step wrote to the XML file (many steps don't write any).

    The reported formalCharge is the effective nuclear charge (nuclear charge minus the electrons replaced by ECPs) minus the
    number of electrons "state_nelec" of the orbital set. Older versions of MULTI only count the active electrons in
    "state_nelec", which makes formalCharge wrong. Hence the total number of electrons is taken from the occupations and
    formalCharge is corrected by the difference. For files without that bug the difference is zero.
    """
    charges: set = set()
    for molecule in step.findall(_q("molecule")):
        cml_molecule = molecule.find(_q("molecule", CML_NS))
        formal_charge = (
            None if cml_molecule is None else cml_molecule.get("formalCharge")
        )
        if formal_charge is None:
            continue
        for orbitals in molecule.findall(_q("orbitals")):
            state_electrons = orbitals.get("state_nelec")
            occupations = [
                orbital.get("occupation") for orbital in orbitals.findall(_q("orbital"))
            ]
            # Separate sets of alpha and beta orbitals are not supported
            if (
                orbitals.get("spin") in ("alpha", "beta")
                or state_electrons is None
                or not occupations
                or None in occupations
            ):
                return None
            charge = (
                int(formal_charge)
                + int(state_electrons)
                - sum(float(o) for o in occupations)
            )
            if abs(charge - round(charge)) > 0.01:
                return None
            charges.add(round(charge))
    return charges.pop() if len(charges) == 1 else None


def _active_space_from_orbitals(
    step, point_group: Optional[str]
) -> Optional[ActiveSpace]:
    """Active space according to the occupation numbers of the (natural) orbitals that a MULTI step wrote to the XML file.

    Orbitals that are neither empty nor doubly occupied are active. Hence, active orbitals that happen to be exactly empty or
    doubly occupied are not recognized as such. Many steps don't write any orbitals.
    """
    if step.get("commandset") != "MULTI":
        return None
    spaces: set = set()
    for orbitals in step.findall("%s/%s" % (_q("molecule"), _q("orbitals"))):
        if orbitals.get("method") != "MCSCF":
            continue
        entries = [
            (o.get("occupation"), o.get("symmetryID"))
            for o in orbitals.findall(_q("orbital"))
        ]
        # Separate sets of alpha and beta orbitals are not supported
        if (
            orbitals.get("spin") in ("alpha", "beta")
            or not entries
            or any(None in entry for entry in entries)
        ):
            return None
        occupations = [(float(occupation), int(irrep)) for occupation, irrep in entries]
        n_irreps = len(STANDARD_IRREPS.get(point_group or "", ())) or max(
            irrep for _, irrep in occupations
        )
        active = [0] * n_irreps
        inactive = [0] * n_irreps
        electrons = 0.0
        for occupation, irrep in occupations:
            if not 1 <= irrep <= n_irreps:
                return None
            if occupation > 2 - _OCCUPATION_TOLERANCE:
                inactive[irrep - 1] += 1
            elif occupation > _OCCUPATION_TOLERANCE:
                active[irrep - 1] += 1
                electrons += occupation
        if not sum(active) or abs(electrons - round(electrons)) > 0.01:
            return None
        spaces.add(ActiveSpace(tuple(active), tuple(inactive), round(electrons)))
    return spaces.pop() if len(spaces) == 1 else None


_OCCUPATION_TOLERANCE = 1e-6


# Input blocks of MRCI, either in braces or on a single line
_MRCI_BLOCK_REGEX = re.compile(
    r"\{\s*(?:df-)?(?:mrci|cic?)\b[^}]*\}|^\s*(?:df-)?(?:mrci|cic?)\s*[;,][^{}\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _mrci_specifies_electrons(input_text: Optional[str]) -> bool:
    """Whether an MRCI block of the input sets the number of electrons or the charge of its wavefunction"""
    if input_text is None:
        return False
    text = "\n".join(line.split("!", 1)[0] for line in input_text.splitlines())
    return any(
        _ELECTRONS_SPEC_REGEX.search(block) or _CHARGE_SPEC_REGEX.search(block)
        for block in _MRCI_BLOCK_REGEX.findall(text)
    )


def _from_orbitals(
    evaluate, result: "ParseResult", step_index: int, command: str, *args
):
    """Evaluates the orbitals of a step; malformed numbers are reported as problem and give None"""
    try:
        return evaluate(*args)
    except ValueError as e:
        problem = "Step %d (%s): invalid orbital data: %s" % (step_index, command, e)
        if problem not in result.problems:
            result.problems.append(problem)
        return None


# Statements of the input that specify the number of electrons, or the charge
_ELECTRONS_SPEC_REGEX = re.compile(
    r"\bnelec\s*=|\bwf\s*,\s*(?!sym\b|spin\b|charge\b)[^,;}\s]", re.IGNORECASE
)
_CHARGE_SPEC_REGEX = re.compile(r"\bcharge\s*=", re.IGNORECASE)
# Commands that compute reference wavefunctions (HF, KS, MCSCF)
_REFERENCE_REGEX = re.compile(
    r"(?<![\w\-/.=])(?:l?df-)?(?:[ru]?(?:hf|ks)|multi|mcscf|casscf|casci)(?:-scf)?(?![\w\-/.=])",
    re.IGNORECASE,
)


def _has_constant_charge(input_text: Optional[str]) -> bool:
    """Whether the input rules out that the charge changes in the course of the job.

    This is the case if it does not specify numbers of electrons (the charge would change along with the molecule) and all
    specifications of the charge precede the first calculation of a reference wavefunction.
    """
    if input_text is None:
        return False
    text = "\n".join(line.split("!", 1)[0] for line in input_text.splitlines())
    if _ELECTRONS_SPEC_REGEX.search(text):
        return False
    specifications = [match.start() for match in _CHARGE_SPEC_REGEX.finditer(text)]
    if not specifications:
        return True
    reference = _REFERENCE_REGEX.search(text)
    return reference is not None and max(specifications) < reference.start()


def _align(commands: list, programs: list) -> dict:
    """Assigns output segments to job steps: maps indices of commands to indices of programs.

    Both are lists of normalized names in the order of execution. The result is a longest common subsequence, such that a step
    without segment (e.g. because it failed) does not take the one of a later step. If several steps could get a segment, the
    first one does.
    """
    # length[i][j]: length of the longest common subsequence of commands[i:] and programs[j:]
    length = [[0] * (len(programs) + 1) for _ in range(len(commands) + 1)]
    for i in reversed(range(len(commands))):
        for j in reversed(range(len(programs))):
            if commands[i] == programs[j]:
                length[i][j] = length[i + 1][j + 1] + 1
            else:
                length[i][j] = max(length[i + 1][j], length[i][j + 1])

    assigned: dict = {}
    i = j = 0
    while i < len(commands) and j < len(programs):
        if commands[i] == programs[j]:
            assigned[i] = j
            i += 1
            j += 1
        elif length[i + 1][j] > length[i][j + 1]:
            i += 1
        else:
            j += 1
    return assigned


class _ChargeTracker:
    """Determines the charges of the job steps, which have to be passed to charge_of() in the order of execution.

    The commands of all steps that are not nested in other steps have to be known in advance, in order to find their parts of
    the output.

    The charge of a step is taken from the XML file or else from the output file. If neither tells it, the step inherits the
    charge of the preceding one, unless the CHARGE variable was set in between. Without output file, such a change would go
    unnoticed. Therefore, steps then only inherit the charge if the input shows that it is the same for the whole job.
    """

    def __init__(self, segments: list, commands: list):
        self.segments = segments
        self.assigned = _align(
            [normalize_program(c) for c in commands], [s.program for s in segments]
        )
        # Number of non-nested steps seen so far and of output segments applied so far
        self.step = 0
        self.position = 0
        self.current: Optional[int] = None
        self.may_inherit = False
        # Output segment of the step that was last passed to charge_of(), if it has one
        self.segment = None

    def start_job(self, input_text: Optional[str]) -> None:
        self.current = None
        self.may_inherit = _has_constant_charge(input_text)

    def _consume_output(self):
        """Returns the output segment of the next step, if there is one, and applies everything up to it to the current charge"""
        index = self.assigned.get(self.step)
        self.step += 1
        if index is None:
            return None
        for segment in self.segments[self.position : index + 1]:
            if segment.charge_setting is not None:
                self.current = segment.charge_setting
            if segment.ambiguous:
                self.current = None
            elif segment.charge is not None:
                self.current = segment.charge
        self.position = index + 1
        return self.segments[index]

    def charge_of(self, nested: bool, xml_charge: Optional[int]) -> tuple:
        """Returns (charge or None, description of a contradiction between the sources or None)"""
        # Nested steps (e.g. of geometry optimizations) have no output of their own
        segment = None if nested else self._consume_output()
        self.segment = segment
        output_charge = None if segment is None else segment.charge

        conflict = None
        if (
            xml_charge is not None
            and output_charge is not None
            and xml_charge != output_charge
        ):
            conflict = (
                "The charge is %d according to the XML file but %d according to the output file; using the former"
                % (
                    xml_charge,
                    output_charge,
                )
            )
        if xml_charge is not None:
            self.current = xml_charge
            return xml_charge, conflict
        covered_by_output = segment is not None or (nested and bool(self.segments))
        if output_charge is None and not covered_by_output and not self.may_inherit:
            return None, conflict
        return self.current, conflict


class _ActiveSpaceTracker:
    """Determines the active spaces of the job steps, which have to be passed to active_space_of() in the order of execution"""

    def __init__(self):
        self.start_job()

    def start_job(self, input_text: Optional[str] = None) -> None:
        # MRCI may then treat another number of electrons than the preceding steps
        self.may_reuse = not _mrci_specifies_electrons(input_text)
        # Command -> active spaces (or None) of the steps with this command that are not nested in other steps
        self.by_command: dict = {}
        # (active_occ, inactive_occ) -> set of (number of active electrons or None, charge) of the steps reporting these orbital spaces
        self.electrons: dict = {}

    def _reused_electrons(
        self, orbitals: tuple, charge: Optional[int]
    ) -> Optional[int]:
        """The number of active electrons of earlier steps with these orbital spaces, if they agree and fit the charge"""
        seen = self.electrons.get(orbitals, set())
        numbers = {number for number, _ in seen}
        if (
            not self.may_reuse
            or len(numbers) != 1
            or charge not in {c for _, c in seen}
        ):
            return None
        return numbers.pop()

    def active_space_of(
        self,
        command: str,
        nested: bool,
        charge: Optional[int],
        reported: Optional[ActiveSpace],
    ) -> Optional[ActiveSpace]:
        """The active space of a step, given what is reported for the step itself"""
        command = normalize_program(command)
        space = reported
        if space is not None:
            orbitals = (space.active_occ, space.inactive_occ)
            if space.electrons is not None or space.ambiguous:
                self.electrons.setdefault(orbitals, set()).add(
                    (space.electrons, charge)
                )
            else:
                # MRCI does not print the number of electrons
                space = replace(
                    space, electrons=self._reused_electrons(orbitals, charge)
                )
        if not nested:
            self.by_command.setdefault(command, set()).add(space)
        elif space is None:
            # Nested steps (e.g. of geometry optimizations) have no output of their own. They repeat earlier steps
            candidates = self.by_command.get(command, set())
            if len(candidates) == 1:
                space = next(iter(candidates))
        return space


def _active_space_columns(space: Optional[ActiveSpace]) -> dict:
    if space is None:
        return {}
    return {
        "active_space": (
            None
            if space.electrons is None
            else "CAS(%d,%d)" % (space.electrons, sum(space.active_occ))
        ),
        "active_occ": ",".join(str(n) for n in space.active_occ),
        "inactive_occ": ",".join(str(n) for n in space.inactive_occ),
    }


def parse_molpro_xml(path: str) -> ParseResult:
    """Parses the given Molpro XML file. Never raises for malformed content, but reports it in ParseResult.problems."""
    result = ParseResult(path=path)
    try:
        tree = etree.parse(path)
    except (etree.XMLSyntaxError, OSError) as e:
        result.problems.append("Invalid XML: %s" % e)
        return result

    output_file = find_output_file(path)
    commands = [
        step.get("command", "")
        for job in tree.getroot().iter(_q("job"))
        for step, parent_command, _ in _step_elements(job)
        if parent_command is None
    ]
    charges = _ChargeTracker(
        parse_molpro_output(output_file) if output_file else [], commands
    )

    active_spaces = _ActiveSpaceTracker()

    step_index = 0
    for job_index, job in enumerate(tree.getroot().iter(_q("job"))):
        first_record = len(result.records)
        problems_before = len(result.problems)
        job_date = _job_date(job)
        input_text = _input_text(job)
        if input_text is None and output_file:
            # The echo in the output is guaranteed to belong to the same run as the XML file
            input_text = read_output_input(output_file)
        if input_text is None:
            input_file = find_input_file(path)
            if input_file is None:
                result.problems.append(
                    "Job %d is missing the input element and no input file was found"
                    % job_index
                )
            else:
                input_text = _read_input_file(input_file)
                if input_text is None:
                    result.problems.append(
                        "Job %d: could not read input file '%s'"
                        % (job_index, input_file)
                    )
        if input_text is not None:
            result.inputs[job_index] = input_text

        charges.start_job(input_text)
        active_spaces.start_job(input_text)
        basis_set = None
        functional = None
        elements: tuple = ()
        coordinates: tuple = ()
        geometry_index = 0
        irrep_tables = _irrep_tables_of_job(job)
        point_group = next((pg for pg in irrep_tables if pg is not None), None)
        for step, parent_command, last_nested in _step_elements(job):
            command = step.get("command", "")

            step_elements = _elements_of_step(step)
            if step_elements:
                elements = step_elements
            step_coordinates = _coordinates_of_step(step)
            if step_coordinates:
                if coordinates and step_coordinates != coordinates:
                    geometry_index += 1
                coordinates = step_coordinates
            point_group = _point_group_of_step(step) or point_group
            summary = step.find(_q("summary"))
            if summary is not None:
                basis_set = (
                    summary.get("basis")
                    or _basis_from_overall_method(summary.get("overall_method"))
                    or basis_set
                )
                functional = summary.get("density_functional")

            messages = tuple(
                "%s: %s" % (e.get("type", "Error"), e.get("message", ""))
                for e in step.findall(_q("error"))
            )
            errored = any(m.startswith("Error") for m in messages)
            for message in messages:
                result.problems.append(
                    "Step %d (%s): %s" % (step_index, command, message)
                )

            xml_charge = _from_orbitals(
                _charge_from_orbitals, result, step_index, command, step
            )
            charge, conflict = charges.charge_of(parent_command is not None, xml_charge)
            if conflict:
                result.problems.append(
                    "Step %d (%s): %s" % (step_index, command, conflict)
                )

            # The output takes precedence over the occupation numbers
            reported = None if charges.segment is None else charges.segment.active_space
            reported = reported or _from_orbitals(
                _active_space_from_orbitals,
                result,
                step_index,
                command,
                step,
                point_group,
            )
            active_space = active_spaces.active_space_of(
                command, parent_command is not None, charge, reported
            )

            for prop in step.findall(_q("property")):
                raw_value = prop.get("value", "")
                state_symmetry = _int_or_none(prop.get("stateSymmetry"))
                irrep = _irrep_name(state_symmetry, point_group, irrep_tables)
                if state_symmetry is not None and irrep is None:
                    problem = "Step %d (%s): unknown irrep %d in point group %s" % (
                        step_index,
                        command,
                        state_symmetry,
                        point_group,
                    )
                    if problem not in result.problems:
                        result.problems.append(problem)
                result.records.append(
                    Record(
                        source_path=path,
                        job_index=job_index,
                        step_index=step_index,
                        command=command,
                        commandset=step.get("commandset"),
                        parent_command=parent_command,
                        last_nested=last_nested,
                        property=prop.get("name", ""),
                        method=prop.get("method"),
                        value=_parse_scalar(raw_value),
                        raw_value=raw_value,
                        principal=prop.get("principal", "false").lower() == "true",
                        state=_int_or_none(prop.get("stateNumber")),
                        irrep=irrep,
                        multiplicity=_int_or_none(prop.get("stateMultiplicity")),
                        basis_set=basis_set,
                        functional=functional,
                        elements=elements,
                        geometry_index=geometry_index,
                        messages=messages,
                        errored=errored,
                        date=job_date,
                        charge=charge,
                        point_group=point_group,
                        **_active_space_columns(active_space),
                    )
                )
            step_index += 1

        job_alerts = len(result.problems) - problems_before
        for record in result.records[first_record:]:
            record.job_alerts = job_alerts

    return result


def find_xml_files(search_path: str) -> list:
    """Returns all XML files below the given directory (recursively) or the path itself, if it is a file"""
    if os.path.isfile(search_path):
        return [search_path]
    found = []
    for root, _dirs, files in os.walk(search_path):
        found.extend(os.path.join(root, f) for f in files if f.endswith(".xml"))
    return sorted(found)


def hill_formula(elements) -> str:
    """Molecular formula in Hill order (C first, then H, then alphabetical; purely alphabetical if there is no carbon)"""
    counts: dict = {}
    for element in elements:
        counts[element] = counts.get(element, 0) + 1
    if "C" in counts:
        order = [e for e in ("C", "H") if e in counts] + sorted(
            e for e in counts if e not in ("C", "H")
        )
    else:
        order = sorted(counts)
    return "".join(e if counts[e] == 1 else "%s%d" % (e, counts[e]) for e in order)


_GEOMETRY_REGEX = re.compile(r"\bgeom(?:etry)?\s*=\s*([^\s,;{}]+)", re.IGNORECASE)


def xyz_sequence_from_input(input_text: str) -> list:
    """Names of the XYZ files referenced by geometry=... in the input in order, without immediate repetitions"""
    names: list = []
    for match in _GEOMETRY_REGEX.finditer(input_text):
        base = os.path.basename(match.group(1))
        if base.lower().endswith(".xyz") and (not names or names[-1] != base[:-4]):
            names.append(base[:-4])
    return names


def xyz_names_from_input(input_text: str) -> list:
    """Names (basename without extension) of all distinct XYZ files referenced by geometry=... in the input, in order"""
    names: list = []
    for match in _GEOMETRY_REGEX.finditer(input_text):
        base = os.path.basename(match.group(1))
        if base.lower().endswith(".xyz") and base[:-4] not in names:
            names.append(base[:-4])
    return names


def charge_suffix(charge: Optional[int]) -> str:
    """Suffix of a molecular formula: "" for neutral or unknown, else "+", "-", "2+", "2-", ..."""
    if not charge:
        return ""
    sign = "+" if charge > 0 else "-"
    return sign if abs(charge) == 1 else "%d%s" % (abs(charge), sign)


def name_molecules(result: ParseResult) -> None:
    """Sets Record.molecule and Record.molecular_formula for all records of the parse result (in place).

    The molecular formula is the Hill formula of the geometry followed by the charge, if there is one (e.g. 'C3H5+').

    The molecule name is the name of the XYZ file given in the input via geometry=<file>.xyz. If the input references several
    files, they are assigned in order to the successive geometries (coordinates) of the job steps, which also distinguishes
    molecules with the same formula (e.g. singlet and triplet geometry). If the numbers do not match, they are assigned to the
    distinct formulas (disregarding charges) in the order in which these occur in the job steps, provided that these numbers
    match. Otherwise this would be ambiguous and, as without any XYZ file, the name is None.
    """
    for job_index in sorted({r.job_index for r in result.records}):
        job_records = [r for r in result.records if r.job_index == job_index]
        formulas = [
            hill_formula(r.elements) if r.elements else None for r in job_records
        ]
        distinct = list(dict.fromkeys(f for f in formulas if f is not None))
        xyz_names = xyz_names_from_input(result.inputs.get(job_index, ""))

        geometry_indices = list(
            dict.fromkeys(r.geometry_index for r, f in zip(job_records, formulas) if f)
        )
        sequence = xyz_sequence_from_input(result.inputs.get(job_index, ""))
        by_geometry: dict = {}
        if len(sequence) == len(geometry_indices):
            by_geometry = dict(zip(geometry_indices, sequence))

        by_formula: dict = {}
        if len(xyz_names) == len(distinct):
            by_formula = dict(zip(distinct, xyz_names))
        # Without any geometry in the file, a single XYZ file still gives the name
        single_xyz = xyz_names[0] if len(xyz_names) == 1 and not distinct else None

        for record, formula in zip(job_records, formulas):
            record.molecular_formula = (
                None if formula is None else formula + charge_suffix(record.charge)
            )
            if formula is None:
                record.molecule = single_xyz
            elif by_geometry:
                record.molecule = by_geometry.get(record.geometry_index)
            else:
                record.molecule = by_formula.get(formula)
