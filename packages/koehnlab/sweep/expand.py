"""Expansion of a Sweep into its cases"""

from typing import Any, List, Tuple

from .model import Case, Sweep, matches


def inactive_notes(sweep: Sweep) -> List[str]:
    """Describes what is left out because of inactive axes and choices"""
    notes = []
    for axis in sweep.axes:
        used = [c.name for c in axis.used_choices()]
        left_out = [c.name for c in axis.choices if c.name not in used]
        if left_out:
            notes.append(
                "Axis '%s': left out %s (inactive)" % (axis.key, ", ".join(left_out))
            )
    return notes


def expand(
    sweep: Sweep, include_inactive: bool = False
) -> Tuple[List[Case], List[str]]:
    """Returns the cases of the cartesian product of the axes (in axis order, the last axis varies fastest) without the excluded ones,
    followed by the explicit cases. Cases whose parameters are set twice (axes with the same key whose conditions overlap) are reported
    and dropped. Inactive axes and choices are ignored unless `include_inactive` is set
    """
    problems: List[str] = []
    partial: List[Case] = [Case()] if sweep.axes else []

    for axis in sweep.axes:
        choices = axis.used_choices(include_inactive)
        if not choices and axis.when is None:
            problems.append("Axis '%s' has no active choices" % axis.key)
        extended: List[Case] = []
        for case in partial:
            if axis.when is not None and not matches(
                case.parameters, case.labels, axis.when
            ):
                extended.append(case)
                continue
            for choice in choices:
                new = case.copy()
                new.names.append(choice.name)
                new.labels[axis.key] = choice.name
                for key, value in [(axis.key, choice.value)] + list(
                    choice.extra.items()
                ):
                    if key in new.parameters:
                        problems.append(
                            "Parameter '%s' is set more than once (axis '%s' overlaps with an earlier one)"
                            % (key, axis.key)
                        )
                    new.parameters[key] = value
                extended.append(new)
        partial = extended

    result: List[Case] = []
    for case in partial:
        if any(
            matches(case.parameters, case.labels, condition)
            for condition in sweep.exclude
        ):
            continue
        result.append(case)

    for explicit in sweep.include:
        labels = {
            key: str(value)
            for key, value in explicit.parameters.items()
            if not isinstance(value, (dict, list))
        }
        result.append(Case(dict(explicit.parameters), labels, [explicit.name]))

    return result, list(dict.fromkeys(problems))
