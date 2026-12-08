"""Declarative derived quantities (e.g. resource estimates) computed from the parameters of a case

A definition is one of
    {"from": key, "table": {choice: value, ...}, "default": value}    lookup on one parameter (default is optional)
    {"rules": [{"when": {...}, "value": v}, ..., {"value": fallback}]}   the first rule whose conditions hold
    {"sum": [definition, ...]} or {"product": [definition, ...]}      combination of numeric definitions
"""

import math
from typing import Any, Dict, List

from .model import candidates, matches


class DerivedError(ValueError):
    """The definition cannot be evaluated for the given parameters"""


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_derived(definition: Any, where: str, problems: List[str]) -> None:
    if not isinstance(definition, dict):
        problems.append("%s: expected an object" % where)
        return
    forms = [f for f in ("table", "rules", "sum", "product") if f in definition]
    if len(forms) != 1:
        problems.append(
            "%s: specify exactly one of 'table' (with 'from'), 'rules', 'sum' and 'product'"
            % where
        )
        return
    form = forms[0]
    allowed = {
        "table": {"table", "from", "default"},
        "rules": {"rules"},
        "sum": {"sum"},
        "product": {"product"},
    }[form]
    for field_name in definition:
        if field_name not in allowed:
            problems.append("%s: unknown field '%s'" % (where, field_name))
    if form == "table":
        if not isinstance(definition["table"], dict) or not isinstance(
            definition.get("from"), str
        ):
            problems.append(
                "%s: 'table' must be an object and 'from' the name of a parameter"
                % where
            )
    elif form == "rules":
        rules = definition["rules"]
        if not isinstance(rules, list) or not rules:
            problems.append("%s: 'rules' must be a non-empty list" % where)
            return
        for i, rule in enumerate(rules):
            if (
                not isinstance(rule, dict)
                or "value" not in rule
                or set(rule) - {"when", "value"}
            ):
                problems.append(
                    "%s: rule %d must be an object with 'value' and optionally 'when'"
                    % (where, i)
                )
            elif "when" in rule and (
                not isinstance(rule["when"], dict) or not rule["when"]
            ):
                problems.append(
                    "%s: 'when' of rule %d must be a non-empty object" % (where, i)
                )
    else:
        parts = definition[form]
        if not isinstance(parts, list) or not parts:
            problems.append("%s: '%s' must be a non-empty list" % (where, form))
            return
        for i, part in enumerate(parts):
            validate_derived(part, "%s, %s[%d]" % (where, form, i), problems)


def evaluate_derived(
    definition: Dict[str, Any], parameters: Dict[str, Any], labels: Dict[str, str]
) -> Any:
    """Evaluates a validated definition. Raises DerivedError if no value can be determined"""
    if "table" in definition:
        key = definition["from"]
        if key not in parameters:
            raise DerivedError("'%s' is not a parameter of this case" % key)
        for candidate in candidates(parameters, labels, key):
            if isinstance(candidate, str) and candidate in definition["table"]:
                return definition["table"][candidate]
        if "default" in definition:
            return definition["default"]
        raise DerivedError(
            "no entry for %s=%s in the table" % (key, labels.get(key, parameters[key]))
        )
    if "rules" in definition:
        for rule in definition["rules"]:
            if "when" not in rule or matches(parameters, labels, rule["when"]):
                return rule["value"]
        raise DerivedError("no rule applies")
    form = "sum" if "sum" in definition else "product"
    values = [evaluate_derived(part, parameters, labels) for part in definition[form]]
    if not all(_is_number(v) for v in values):
        raise DerivedError("'%s' needs numbers but got %s" % (form, values))
    return sum(values) if form == "sum" else math.prod(values)
