"""Planning of a sweep: everything that is generated is determined and checked here, before anything is written to disk"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .derived import DerivedError, evaluate_derived
from .expand import expand, inactive_notes
from .hooks import Hooks
from .model import RESOURCE_OPTIONS, Sweep, is_valid_key, is_valid_name
from .template import invalid_placeholders, placeholders, render
from .templatedir import TemplateDirectory


@dataclass
class Templates:
    """What the files of every case are generated from: the text of the input file, the text of a run script and a template directory
    (all optional, but there has to be something)"""

    input: Optional[str] = None
    run_script: Optional[str] = None
    directory: Optional[TemplateDirectory] = None


@dataclass
class PlanOptions:
    basename: str = ""  # prefix of the case directories
    input_extension: str = (
        ".inp"  # the input file is called <case_dir><input_extension>
    )
    run_script_name: str = (
        "run"  # name of the (executable) run script in every case directory
    )
    include_inactive: bool = (
        False  # also use the axes and choices that are marked as inactive
    )


@dataclass
class PlannedCase:
    case_dir: str
    parameters: Dict[
        str, Any
    ]  # the values of the axes plus derived quantities (but not the built-in keys)
    labels: Dict[str, str]  # the chosen name per axis key
    files: Dict[str, str] = field(
        default_factory=dict
    )  # path relative to the case directory -> content
    copies: Dict[str, str] = field(
        default_factory=dict
    )  # path relative to the case directory -> file that is copied unchanged
    directories: List[str] = field(
        default_factory=list
    )  # (empty) subdirectories to create
    executable: List[str] = field(
        default_factory=list
    )  # paths of the generated files that get the executable flag
    resources: Dict[str, str] = field(
        default_factory=dict
    )  # the parameters named like RESOURCE_OPTIONS (as text)
    run_script: Optional[str] = None  # path of the run script, if there is one


@dataclass
class SweepPlan:
    cases: List[PlannedCase] = field(default_factory=list)
    problems: List[str] = field(
        default_factory=list
    )  # prevent the sweep from being written
    warnings: List[str] = field(default_factory=list)


def _apply_hooks(
    hooks: Hooks, case_name: str, parameters: Dict[str, Any], problems: List[str]
) -> bool:
    """Applies the derive hook (updating the parameters) and returns whether the case is kept"""
    if hooks.derive is not None:
        try:
            extra = hooks.derive(dict(parameters))
        except Exception as e:
            problems.append(
                "Case '%s': the derive hook failed: %s: %s"
                % (case_name, type(e).__name__, e)
            )
            return True
        if not isinstance(extra, dict):
            problems.append(
                "Case '%s': the derive hook must return a dictionary" % case_name
            )
        else:
            for key, value in extra.items():
                if not is_valid_key(key):
                    problems.append(
                        "Case '%s': the derive hook returned the invalid or reserved parameter name %r"
                        % (case_name, key)
                    )
                elif key in parameters:
                    problems.append(
                        "Case '%s': the derive hook redefines '%s'" % (case_name, key)
                    )
                else:
                    parameters[key] = value
    if hooks.exclude is not None:
        try:
            return not hooks.exclude(dict(parameters))
        except Exception as e:
            problems.append(
                "Case '%s': the exclude hook failed: %s: %s"
                % (case_name, type(e).__name__, e)
            )
    return True


def plan_sweep(
    sweep: Sweep,
    templates: Templates,
    options: Optional[PlanOptions] = None,
    hooks: Optional[Hooks] = None,
) -> SweepPlan:
    """Determines the cases (with derived quantities and hooks applied) and renders their files. Problems (also unknown placeholders and
    colliding directory names) are collected in the plan instead of raising"""
    options = options or PlanOptions()
    hooks = hooks or Hooks()
    plan = SweepPlan()
    problems = plan.problems

    if options.basename and not is_valid_name(options.basename):
        problems.append(
            "Invalid base name '%s' (allowed are letters, digits and '._+-')"
            % options.basename
        )
    if not is_valid_name(options.run_script_name):
        problems.append(
            "Invalid run script name '%s' (allowed are letters, digits and '._+-')"
            % options.run_script_name
        )
    if "/" in options.input_extension or "\0" in options.input_extension:
        problems.append("Invalid input extension '%s'" % options.input_extension)

    cases, expand_problems = expand(sweep, options.include_inactive)
    if not options.include_inactive:
        plan.warnings.extend(inactive_notes(sweep))
    problems.extend(expand_problems)
    if not cases and not problems:
        problems.append("The sweep contains no cases (all of them were excluded)")

    # Directory names, derived quantities and hooks
    kept: List[PlannedCase] = []
    seen: Dict[str, int] = {}
    for case in cases:
        case_dir = options.basename + "_" + case.name if options.basename else case.name
        parameters = dict(case.parameters)
        for key, definition in sweep.derived.items():
            if key in parameters:
                problems.append(
                    "Case '%s': derived quantity '%s' clashes with an existing parameter"
                    % (case_dir, key)
                )
                continue
            try:
                parameters[key] = evaluate_derived(definition, parameters, case.labels)
            except DerivedError as e:
                problems.append(
                    "Case '%s': cannot derive '%s': %s" % (case_dir, key, e)
                )
        if not _apply_hooks(hooks, case_dir, parameters, problems):
            continue
        if case_dir in seen:
            problems.append("Several cases would use the directory '%s'" % case_dir)
        seen[case_dir] = 1
        planned = PlannedCase(case_dir, parameters, dict(case.labels))
        for key in RESOURCE_OPTIONS:
            if key in parameters:
                value = parameters[key]
                text = str(value)
                wrong_type = isinstance(value, bool) or not isinstance(
                    value, (str, int, float)
                )
                if (
                    wrong_type
                    or not text
                    or text.startswith("-")
                    or re.search(r"\s", text)
                ):
                    problems.append(
                        "Case '%s': invalid value %r of '%s' (must be text or a number without spaces and not start with '-')"
                        % (case_dir, value, key)
                    )
                else:
                    planned.resources[key] = text
        kept.append(planned)
    plan.cases = kept

    # Rendering
    if templates.input is None and templates.directory is None:
        problems.append(
            "There is nothing to generate: neither an input skeleton nor a template directory was given"
        )
    texts: List[Tuple[str, str]] = (
        []
    )  # (description, text) of everything that is rendered, for the check of unused parameters
    if templates.input is not None:
        texts.append(("input template", templates.input))
    if templates.run_script is not None:
        texts.append(("run script template", templates.run_script))
    directory = templates.directory or TemplateDirectory()
    for template_file in directory.files:
        if template_file.text is not None:
            texts.append(
                ("template file '%s'" % template_file.path, template_file.text)
            )
    names: List[Tuple[str, str]] = [
        ("name '%s'" % path, path)
        for path in directory.directories + [f.path for f in directory.files]
    ]
    for label, text in texts + names:
        for invalid in invalid_placeholders(text):
            problems.append(
                "The %s contains '%s', which is not a valid placeholder (keys consist of letters, digits and underscores)"
                % (label, invalid)
            )
    unknown: Dict[Tuple[str, str], List[str]] = {}
    for index, planned in enumerate(kept):
        input_file = planned.case_dir + options.input_extension
        values = dict(planned.parameters)
        values.update(
            case_dir=planned.case_dir,
            case_index=index,
            input_file=input_file,
            basename=options.basename,
        )
        taken: Set[str] = set()

        def claim(path: str) -> None:
            if path in taken:
                problems.append(
                    "Case '%s': several files would be written to '%s'"
                    % (planned.case_dir, path)
                )
            taken.add(path)

        def render_path(path: str) -> str:
            parts = []
            for part in path.split("/"):
                rendered, unknown_keys = render(part, values)
                for key in unknown_keys:
                    unknown.setdefault(("name '%s'" % path, key), []).append(
                        planned.case_dir
                    )
                if rendered in ("", ".", "..") or "/" in rendered or "\0" in rendered:
                    problems.append(
                        "Case '%s': the name '%s' becomes the invalid path component '%s'"
                        % (planned.case_dir, path, rendered)
                    )
                parts.append(rendered)
            return "/".join(parts)

        def render_text(label: str, text: str) -> str:
            rendered, unknown_keys = render(text, values)
            for key in unknown_keys:
                unknown.setdefault((label, key), []).append(planned.case_dir)
            return rendered

        for sub in directory.directories:
            planned.directories.append(render_path(sub))
        for template_file in directory.files:
            target = render_path(template_file.path)
            claim(target)
            if template_file.text is None:
                planned.copies[target] = template_file.source
            else:
                planned.files[target] = render_text(
                    "template file '%s'" % template_file.path, template_file.text
                )
                if template_file.executable:
                    planned.executable.append(target)
        if templates.input is not None:
            claim(input_file)
            planned.files[input_file] = render_text("input template", templates.input)
        if templates.run_script is not None:
            claim(options.run_script_name)
            planned.files[options.run_script_name] = render_text(
                "run script template", templates.run_script
            )
            planned.executable.append(options.run_script_name)
            planned.run_script = options.run_script_name
    for (label, key), dirs in unknown.items():
        affected = (
            "all cases"
            if len(dirs) == len(kept)
            else "%d case(s), e.g. '%s'" % (len(dirs), dirs[0])
        )
        problems.append(
            "The %s uses '{{ %s }}', which is not defined for %s"
            % (label, key, affected)
        )

    used: Set[str] = set()
    for _, text in texts + names:
        used |= placeholders(text)
    all_keys = {key for planned in kept for key in planned.parameters}
    for key in sorted(all_keys - used - set(RESOURCE_OPTIONS)):
        plan.warnings.append("The parameter '%s' is not used in any template" % key)
    return plan
