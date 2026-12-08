"""Optional user-supplied Python hooks for what the declarative description cannot express

The hook file may define
    derive(parameters: dict) -> dict      additional parameters (e.g. estimates) for a case; must not redefine existing ones
    exclude(parameters: dict) -> bool     True removes the case from the sweep
Both are called after the declarative exclusion and derived quantities, with the parameters of the case (values, not names).
"""

import importlib.util
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Hooks:
    derive: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    exclude: Optional[Callable[[Dict[str, Any]], bool]] = None


def load_hooks(path: str) -> Tuple[Hooks, List[str]]:
    """Loads the hook file. The module is not registered in sys.modules, so several files can be loaded without interfering"""
    hooks = Hooks()
    try:
        spec = importlib.util.spec_from_file_location("sweep_hooks", path)
        if spec is None or spec.loader is None:
            return hooks, ["Cannot load the hook file '%s'" % path]
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:  # the file is user code, anything can happen
        return hooks, [
            "Cannot load the hook file '%s': %s: %s" % (path, type(e).__name__, e)
        ]

    problems: List[str] = []
    for name in ("derive", "exclude"):
        function = getattr(module, name, None)
        if function is None:
            continue
        if not callable(function):
            problems.append(
                "'%s' in the hook file '%s' is not a function" % (name, path)
            )
        else:
            setattr(hooks, name, function)
    return hooks, problems
