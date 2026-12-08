"""Parsing and validation of the sweep description (a JSON-like dictionary)"""

from typing import Any, Dict, List, Tuple

from .derived import validate_derived
from .model import Axis, Choice, ExplicitCase, Sweep, is_valid_key, is_valid_name

AXIS_FIELDS = {
    "key",
    "values",
    "choices",
    "range",
    "format",
    "when",
    "active",
    "inactive",
}
CHOICE_FIELDS = {"name", "value", "set"}
RANGE_FIELDS = {"start", "stop", "num", "step"}


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def range_values(spec: Dict[str, Any], where: str, problems: List[str]) -> List[Any]:
    """Values of a range specification: start and stop (inclusive) and either num (evenly spaced) or step"""
    for field_name in spec:
        if field_name not in RANGE_FIELDS:
            problems.append("%s: unknown field '%s'" % (where, field_name))
    start: Any = spec.get("start")
    stop: Any = spec.get("stop")
    if not _is_number(start) or not _is_number(stop):
        problems.append("%s: 'start' and 'stop' must be numbers" % where)
        return []
    if ("num" in spec) == ("step" in spec):
        problems.append("%s: specify exactly one of 'num' and 'step'" % where)
        return []
    if "num" in spec:
        num = spec["num"]
        if not isinstance(num, int) or isinstance(num, bool) or num < 1:
            problems.append("%s: 'num' must be a positive integer" % where)
            return []
        if num == 1:
            return [start]
        return [round(start + i * (stop - start) / (num - 1), 12) for i in range(num)]
    step = spec["step"]
    if not _is_number(step) or step == 0 or (stop - start) * step < 0:
        problems.append(
            "%s: 'step' must be a non-zero number that leads from 'start' towards 'stop'"
            % where
        )
        return []
    count = int(abs((stop - start) / step) + 1e-9) + 1
    values = [start + i * step for i in range(count)]
    if all(isinstance(x, int) for x in (start, stop, step)):
        return values
    return [round(v, 12) for v in values]


def _parse_choice(data: Any, where: str, problems: List[str]) -> Any:
    if isinstance(data, dict):
        for field_name in data:
            if field_name not in CHOICE_FIELDS:
                problems.append("%s: unknown field '%s'" % (where, field_name))
        if "name" not in data:
            problems.append("%s: missing 'name'" % where)
            return None
        name = data["name"]
        value = data.get("value", name)
        extra = data.get("set", {})
        if not isinstance(extra, dict) or not all(is_valid_key(k) for k in extra):
            problems.append(
                "%s: 'set' must be an object with valid parameter names as keys" % where
            )
            extra = {}
        return Choice(name, value, extra)
    if isinstance(data, (str, int, float)) and not isinstance(data, bool):
        return Choice(str(data), data)
    problems.append("%s: a choice must be a string, a number or an object" % where)
    return None


def _parse_axis(data: Any, index: int, problems: List[str]) -> Any:
    where = "axes[%d]" % index
    if not isinstance(data, dict):
        problems.append("%s: expected an object" % where)
        return None
    key: Any = data.get("key")
    if not isinstance(key, str) or not is_valid_key(key):
        problems.append(
            "%s: missing or invalid 'key' (letters, digits and underscores, not starting with a digit, not one of the "
            "built-in keys)" % where
        )
        return None
    where = "axis '%s'" % key
    for field_name in data:
        if field_name not in AXIS_FIELDS:
            problems.append("%s: unknown field '%s'" % (where, field_name))

    kinds = [k for k in ("values", "choices", "range") if k in data]
    if len(kinds) != 1:
        problems.append(
            "%s: specify exactly one of 'values', 'choices' and 'range'" % where
        )
        return None
    kind = kinds[0]

    choices: List[Choice] = []
    if kind == "range":
        if not isinstance(data["range"], dict):
            problems.append("%s: 'range' must be an object" % where)
            return None
        number_format = data.get("format", "g")
        for value in range_values(data["range"], where, problems):
            try:
                choices.append(Choice(format(value, number_format), value))
            except (ValueError, TypeError):
                problems.append(
                    "%s: invalid number format '%s'" % (where, number_format)
                )
                return None
    else:
        if "format" in data:
            problems.append("%s: 'format' is only used with 'range'" % where)
        entries = data[kind]
        if not isinstance(entries, list):
            problems.append("%s: '%s' must be a list" % (where, kind))
            return None
        for i, entry in enumerate(entries):
            if kind == "values" and not (_is_number(entry) or isinstance(entry, str)):
                problems.append(
                    "%s: values must be strings or numbers (use 'choices' for more)"
                    % where
                )
                continue
            choice = _parse_choice(entry, "%s, entry %d" % (where, i), problems)
            if choice is not None:
                choices.append(choice)

    if not choices:
        problems.append("%s: no choices" % where)
        return None
    seen = set()
    for choice in choices:
        if not is_valid_name(choice.name):
            problems.append(
                "%s: invalid choice name %r (allowed are letters, digits and '._+-')"
                % (where, choice.name)
            )
            continue
        if choice.name in seen:
            problems.append("%s: duplicate choice name '%s'" % (where, choice.name))
        seen.add(choice.name)
        if key in choice.extra:
            problems.append(
                "%s: choice '%s' sets '%s' itself in 'set'" % (where, choice.name, key)
            )

    when = data.get("when")
    if when is not None and (not isinstance(when, dict) or not when):
        problems.append("%s: 'when' must be a non-empty object" % where)
        when = None
    active = data.get("active", True)
    if not isinstance(active, bool):
        problems.append("%s: 'active' must be true or false" % where)
        active = True
    inactive = data.get("inactive", [])
    if not isinstance(inactive, list) or not all(isinstance(n, str) for n in inactive):
        problems.append(
            "%s: 'inactive' must be a list of choice names (strings)" % where
        )
        inactive = []
    for name in inactive:
        if name not in seen:
            problems.append(
                "%s: 'inactive' lists '%s', which is not a choice of the axis"
                % (where, name)
            )
    return Axis(key, choices, when, active, inactive)


def parse_sweep(data: Any) -> Tuple[Sweep, List[str]]:
    """Builds a Sweep from the description. Problems are returned as strings, the Sweep contains everything that could be understood"""
    problems: List[str] = []
    sweep = Sweep()
    if not isinstance(data, dict):
        return sweep, ["The sweep description must be a JSON object"]
    for field_name in data:
        if field_name not in ("axes", "exclude", "include", "derived"):
            problems.append("Unknown top-level field '%s'" % field_name)

    axes = data.get("axes", [])
    if not isinstance(axes, list):
        problems.append("'axes' must be a list")
        axes = []
    known_keys: set = set()
    for i, axis_data in enumerate(axes):
        axis = _parse_axis(axis_data, i, problems)
        if axis is None:
            continue
        if axis.when is not None:
            for key in axis.when:
                if key not in known_keys:
                    problems.append(
                        "axis '%s': 'when' refers to '%s', which is not set by an earlier axis"
                        % (axis.key, key)
                    )
        known_keys.add(axis.key)
        for choice in axis.choices:
            known_keys.update(choice.extra)
        sweep.axes.append(axis)

    exclude = data.get("exclude", [])
    if not isinstance(exclude, list) or not all(
        isinstance(e, dict) and e for e in exclude
    ):
        problems.append("'exclude' must be a list of non-empty objects")
    else:
        sweep.exclude = exclude

    included = data.get("include", [])
    if not isinstance(included, list):
        problems.append("'include' must be a list")
        included = []
    for i, case in enumerate(included):
        where = "include[%d]" % i
        if not isinstance(case, dict) or set(case) - {"name", "parameters"}:
            problems.append(
                "%s: expected an object with the fields 'name' and 'parameters'" % where
            )
        elif not is_valid_name(case.get("name")):
            problems.append(
                "%s: missing or invalid 'name' (allowed are letters, digits and '._+-')"
                % where
            )
        elif not isinstance(case.get("parameters"), dict) or not all(
            is_valid_key(k) for k in case["parameters"]
        ):
            problems.append(
                "%s: 'parameters' must be an object with valid parameter names as keys"
                % where
            )
        else:
            sweep.include.append(ExplicitCase(case["name"], case["parameters"]))

    derived = data.get("derived", {})
    if not isinstance(derived, dict):
        problems.append("'derived' must be an object")
    else:
        for key, definition in derived.items():
            if not is_valid_key(key):
                problems.append("derived: invalid name '%s'" % key)
                continue
            before = len(problems)
            validate_derived(definition, "derived '%s'" % key, problems)
            if len(problems) == before:
                sweep.derived[key] = definition

    if not sweep.axes and not sweep.include and not problems:
        problems.append("The sweep defines no cases (neither 'axes' nor 'include')")
    return sweep, problems
