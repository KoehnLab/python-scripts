"""Charges and active spaces from the plain text output of Molpro.

The XML file reports the number of electrons only for few job steps, whereas the text output does so for most programs. The
output is split at the timing summaries ("PROGRAMS * TOTAL ...") that Molpro prints whenever a program has finished. The
charge of such a segment is the nuclear charge minus the number of electrons. Molpro reports the nuclear charge without the
electrons that are replaced by effective core potentials, so that ECPs need no special treatment.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ActiveSpace:
    """Orbital spaces of a multireference calculation"""

    # Numbers of active and of doubly occupied (core and closed-shell) orbitals per irrep, in Molpro's order of the irreps
    active_occ: tuple
    inactive_occ: tuple
    # Number of active electrons, None if unknown
    electrons: Optional[int] = None
    # True if the number is unknown although the program reports on it, e.g. contradicting numbers. It must not be taken from elsewhere then
    ambiguous: bool = False


@dataclass
class OutputSegment:
    """What was printed up to one timing summary, i.e. by one program"""

    # Normalized name of the program that has finished (see normalize_program), e.g. "DF-RHF" or "INT"
    program: str
    # Nuclear charge minus number of electrons. None if the segment does not tell
    charge: Optional[int] = None
    # True if the segment reports different numbers of electrons, such that it has no single charge
    ambiguous: bool = False
    # Value that the CHARGE variable was (last) set to within this segment
    charge_setting: Optional[int] = None
    # Only set for multireference programs
    active_space: Optional[ActiveSpace] = None


_BANNER = "PROGRAM SYSTEM MOLPRO"
_TIMING_REGEX = re.compile(r"^\s*PROGRAMS\s+\*\s+TOTAL\s+(\S+)")
_HEADER_REGEX = re.compile(r"^1?\s*(?:PROGRAM|Program) \* (.+)")
_NUCLEAR_CHARGE_REGEX = re.compile(
    r"^\s*(?:NUCLEAR CHARGE|Nuclear charge):\s+(\d+)\s*$"
)
_CHARGE_SETTING_REGEX = re.compile(
    r"^\s*(?:SETTING\s+)?CHARGE\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[DE][-+]?\d+)?)(?:\s|$)"
)
# Hartree-Fock and Kohn-Sham programs
_SCF_REGEXES = (
    re.compile(r"^\s*NELEC=\s*(\d+)\s+SYM="),
    re.compile(r"^\s*NUMBER OF ELECTRONS:\s*(\d+)\+\s*(\d+)-"),
)
# Programs that print the total number of electrons (CMRCC, RS2C, NEVPT2, ...); the second form is used by GeCCo
_TOTAL_REGEXES = (
    re.compile(r"^\s*Number of electrons:\s+(\d+)\s*$"),
    re.compile(r"^\s*electrons\s*=\s*(\d+)\s*$"),
)
_ORBITAL_REGEX = re.compile(
    r"^\s*Number of (frozen core|core|closed-shell|open-shell|active)\s+orbitals:\s+(\d+)"
)
# Numbers of orbitals followed by their distribution over the irreps
_IRREP_ORBITALS_REGEX = re.compile(
    r"^\s*Number of (frozen core|core|closed-shell|inactive|active)\s+orbitals:\s+\d+\s*\(([\d\s]+)\)"
)
# First word of the headers of multireference programs. Others print active orbitals as well, e.g. open-shell CCSD or AVAS
_MULTIREFERENCE_PROGRAMS = (
    "MULTI",
    "CI",
    "CIC",
    "MRCI",
    "RS2",
    "RS2C",
    "CASPT2",
    "PNO-CASPT2",
    "NEVPT",
    "NEVPT2",
    "CMRCC",
)
_ACTIVE_ELECTRONS_REGEX = re.compile(r"^\s*Number of active electrons:\s+(\d+)")


def normalize_program(name: str) -> str:
    """Brings command names of the XML file and program names of the timing summaries into a common form.

    E.g. both "DF-RHF-SCF" and "DF-RHF" become "DF-RHF" and both "PNO-LCCSD(T)-F12" and "LCCSD(T)" become "LCCSD(T)".
    """
    name = name.upper().replace("PNO-", "").replace("-F12", "")
    return name[: -len("-SCF")] if name.endswith("-SCF") else name


class _SegmentData:
    """Collects the information about electrons printed within one segment"""

    def __init__(self):
        self.headers: list = []
        self.scf: set = set()
        self.total: set = set()
        # Orbital kind -> set of the reported numbers
        self.orbitals: dict = {}
        # Orbital kind -> numbers per irrep, as reported first (some programs print differently defined counts later on)
        self.irrep_orbitals: dict = {}
        self.active_electrons: set = set()
        self.charge_setting: Optional[int] = None

    def read(self, line: str) -> None:
        header = _HEADER_REGEX.match(line)
        if header:
            self.headers.append(header.group(1))
            return
        setting = _CHARGE_SETTING_REGEX.match(line)
        if setting:
            value = float(setting.group(1).replace("D", "E"))
            if value.is_integer():
                self.charge_setting = int(value)
            return
        for regexes, found in ((_SCF_REGEXES, self.scf), (_TOTAL_REGEXES, self.total)):
            for regex in regexes:
                match = regex.match(line)
                if match:
                    found.add(sum(int(g) for g in match.groups()))
                    return
        match = _IRREP_ORBITALS_REGEX.match(line)
        if match:
            self.irrep_orbitals.setdefault(
                match.group(1), tuple(int(n) for n in match.group(2).split())
            )
        match = _ORBITAL_REGEX.match(line)
        if match:
            self.orbitals.setdefault(match.group(1), set()).add(int(match.group(2)))
            return
        match = _ACTIVE_ELECTRONS_REGEX.match(line)
        if match:
            self.active_electrons.add(int(match.group(1)))

    def _program_is(self, *names: str) -> bool:
        return any(name in header for header in self.headers for name in names)

    def electrons(self) -> set:
        """All numbers of electrons that the segment reports; more than one element means that they contradict each other"""
        if self.scf or self.total:
            return self.scf or self.total
        closed = self.orbitals.get("closed-shell", set())
        if self._program_is("MULTI "):
            # The closed-shell orbitals of MULTI include the core orbitals, except for frozen ones, which are listed separately
            frozen = self.orbitals.get("frozen core", {0})
            return {
                2 * (f + c) + a
                for f in frozen
                for c in closed
                for a in self.active_electrons
            }
        if self._program_is("CCSD", "MP2"):
            # Here they do not. The line about core orbitals is omitted if there are none
            core = self.orbitals.get("core", {0})
            singly = self.orbitals.get("open-shell", set()) | self.orbitals.get(
                "active", set()
            )
            return {
                2 * (n + c) + s for n in core for c in closed for s in (singly or {0})
            }
        return set()

    def active_space(self) -> Optional[ActiveSpace]:
        """The active space of a multireference program, None for other programs or if there are no active orbitals"""
        programs = [header.split()[0] for header in self.headers if header.split()]
        active = self.irrep_orbitals.get("active")
        if (
            active is None
            or not sum(active)
            or not any(p in _MULTIREFERENCE_PROGRAMS for p in programs)
        ):
            return None
        multi = "MULTI" in programs
        # MULTI lists frozen core orbitals in addition to the closed-shell ones, the other programs core orbitals
        kinds = (
            ("frozen core", "closed-shell")
            if multi
            else ("core", "closed-shell", "inactive")
        )
        counts = [
            self.irrep_orbitals[kind] for kind in kinds if kind in self.irrep_orbitals
        ]
        if any(len(c) != len(active) for c in counts):
            return None
        inactive = tuple(sum(c[i] for c in counts) for i in range(len(active)))

        if multi:
            electrons = set(self.active_electrons)
        else:
            electrons = {total - 2 * sum(inactive) for total in self.total}
        number = electrons.pop() if len(electrons) == 1 else None
        if number is not None and not 0 <= number <= 2 * sum(active):
            number = None
        # MULTI always prints the number of active electrons, such that it is never to be taken from another step
        ambiguous = number is None and (multi or bool(electrons))
        return ActiveSpace(
            active_occ=active,
            inactive_occ=inactive,
            electrons=number,
            ambiguous=ambiguous,
        )


def parse_molpro_output(path: str) -> list:
    """Returns the segments (OutputSegment) of a Molpro output file in the order of execution.

    The list is empty if the file can't be read or is not a Molpro output.
    """
    segments: list = []
    nuclear_charge: Optional[int] = None
    data = _SegmentData()
    started = False
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if not started:
                    # Everything before the banner, in particular the echo of the input, is ignored
                    started = _BANNER in line
                    continue
                match = _NUCLEAR_CHARGE_REGEX.match(line)
                if match:
                    nuclear_charge = int(match.group(1))
                    continue
                match = _TIMING_REGEX.match(line)
                if match is None:
                    data.read(line)
                    continue
                electrons = data.electrons()
                charge = None
                if len(electrons) == 1 and nuclear_charge is not None:
                    charge = nuclear_charge - next(iter(electrons))
                segments.append(
                    OutputSegment(
                        program=normalize_program(match.group(1)),
                        charge=charge,
                        ambiguous=len(electrons) > 1,
                        charge_setting=data.charge_setting,
                        active_space=data.active_space(),
                    )
                )
                data = _SegmentData()
    except OSError:
        return []
    return segments


_INPUT_START_REGEX = re.compile(r"^\s*Variables initialized")
_INPUT_END_REGEX = re.compile(r"^\s*Commands\s+initialized")
_INCLUDE_REGEX = re.compile(r"^\s*Including file\s+(.*?)\s*$")


def read_output_input(path: str) -> Optional[str]:
    """Returns the input of the job as echoed at the top of a Molpro output file, None if there is no such echo.

    The format matches the input from the XML file: one stripped line per input line, and included files as 'include <file>'.
    """
    lines: list = []
    inside = False
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if not inside:
                    inside = _INPUT_START_REGEX.match(line) is not None
                elif _INPUT_END_REGEX.match(line):
                    return "\n".join(lines)
                elif _BANNER in line:
                    return None
                else:
                    include = _INCLUDE_REGEX.match(line)
                    lines.append(
                        "include %s" % include.group(1) if include else line.strip()
                    )
    except OSError:
        return None
    return None


def find_output_file(xml_path: str) -> Optional[str]:
    """The Molpro output file belonging to an XML file: same directory and base name, suffix '.out'"""
    path = os.path.splitext(xml_path)[0] + ".out"
    return path if os.path.isfile(path) else None
