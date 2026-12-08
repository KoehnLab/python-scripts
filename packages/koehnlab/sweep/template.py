"""Substitution of {{ key }} placeholders in template texts

The double braces were chosen because single braces are used by Molpro and `$` and `%` by shells and Molpro, so {{ }} practically never
occurs in an input by accident. All placeholders are replaced in a single pass: substituted values are not searched for placeholders again.
"""

import re
from typing import Any, Dict, List, Set, Tuple

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def placeholders(text: str) -> Set[str]:
    return set(PLACEHOLDER.findall(text))


def render(text: str, parameters: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Returns the text with all known placeholders replaced by str(value) and the keys of the unknown ones (which stay in the text)"""
    unknown: List[str] = []

    def replace(match: "re.Match[str]") -> str:
        key = match.group(1)
        if key in parameters:
            return str(parameters[key])
        if key not in unknown:
            unknown.append(key)
        return match.group(0)

    return PLACEHOLDER.sub(replace, text), unknown
