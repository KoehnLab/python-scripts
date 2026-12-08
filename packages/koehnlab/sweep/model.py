"""Data model of a parameter sweep: axes with choices that are combined to cases"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Keys that are provided by the framework itself and can therefore not be used by axes or derived quantities
BUILTIN_KEYS = ("case_dir", "case_index", "input_file", "basename")

# Parameters with these names are the resources of a case for the job submission (they are mapped to the options of qjob submit)
RESOURCE_OPTIONS = {
    "cores": "-n",
    "nodes": "-N",
    "mem_per_core": "-m",
    "walltime": "-t",
    "queue": "-q",
    "disk": "--disk",
}

KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9._+-]+$")


def is_valid_key(key: Any) -> bool:
    return (
        isinstance(key, str)
        and KEY_PATTERN.match(key) is not None
        and key not in BUILTIN_KEYS
    )


def is_valid_name(name: Any) -> bool:
    """Names end up in directory names, so only a conservative set of characters is allowed (and not '.' or '..')"""
    return (
        isinstance(name, str)
        and NAME_PATTERN.match(name) is not None
        and name.strip(".") != ""
    )


@dataclass
class Choice:
    """One value of an axis. The name is used for the directory name, the value in the templates. `extra` sets further
    parameters at the same time (linked values)"""

    name: str
    value: Any
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Axis:
    """A varied quantity. If `when` is given, the axis only applies to the cases matching these conditions (see `matches`).
    `inactive` are the names of choices that are left out for now. An axis that is not `active` is not varied: only its first
    (active) choice is used. The names of the cases are not affected by any of this, so the left out cases can be added later
    """

    key: str
    choices: List[Choice]
    when: Optional[Dict[str, Any]] = None
    active: bool = True
    inactive: List[str] = field(default_factory=list)

    def used_choices(self, include_inactive: bool = False) -> List[Choice]:
        if include_inactive:
            return self.choices
        remaining = [c for c in self.choices if c.name not in self.inactive]
        return remaining if self.active else remaining[:1]


@dataclass
class ExplicitCase:
    """A case that is specified directly instead of resulting from the axes"""

    name: str
    parameters: Dict[str, Any]


@dataclass
class Sweep:
    axes: List[Axis] = field(default_factory=list)
    exclude: List[Dict[str, Any]] = field(default_factory=list)
    include: List[ExplicitCase] = field(
        default_factory=list
    )  # explicit cases, added to the generated ones
    # Declarative definitions of derived quantities (validated by derived.validate_derived), evaluated in order
    derived: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Case:
    """One concrete combination of choices. `labels` holds the name of the choice per axis key, `names` the names in axis order"""

    parameters: Dict[str, Any] = field(default_factory=dict)
    labels: Dict[str, str] = field(default_factory=dict)
    names: List[str] = field(default_factory=list)

    def copy(self) -> "Case":
        return Case(dict(self.parameters), dict(self.labels), list(self.names))

    @property
    def name(self) -> str:
        return "_".join(self.names)


def candidates(
    parameters: Dict[str, Any], labels: Dict[str, str], key: str
) -> List[Any]:
    """The things a condition on `key` can be compared to: the name of the choice and the value, also as string"""
    result: List[Any] = []
    if key in labels:
        result.append(labels[key])
    if key in parameters:
        result.append(parameters[key])
        result.append(str(parameters[key]))
    return result


def matches(
    parameters: Dict[str, Any], labels: Dict[str, str], conditions: Dict[str, Any]
) -> bool:
    """Whether all conditions hold. A condition is `key: allowed` where allowed is a single value or a list of values (any of them).
    It is fulfilled if the name or the value of the parameter `key` equals one of them
    """
    for key, allowed in conditions.items():
        allowed_values = allowed if isinstance(allowed, list) else [allowed]
        found = candidates(parameters, labels, key)
        if not any(a == f or str(a) == f for a in allowed_values for f in found):
            return False
    return True
