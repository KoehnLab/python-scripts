#!/usr/bin/env python3

"""Creates the input files of a series of calculations that only differ in a few parameters (a parameter sweep).

The sweep is described in a JSON file (see docs/sweep.md): a list of axes, each with a number of choices. Every combination of choices is a
case. For every case a directory with the same name is created that contains the input file generated from the skeleton file (and optionally a
run script generated from a second skeleton and copies of auxiliary files). Instead of (or in addition to) a single skeleton file, a whole
template directory can be used (--template-dir), e.g. for programs like TURBOMOLE whose input consists of several files. In the skeleton
files, {{ key }} is replaced by the value of the parameter `key` of the case. Besides the axes, the built-in keys case_dir, case_index,
input_file and basename can be used.

The output directory also receives the manifest sweep.json, which records the parameters of every case, and run_all.sh, which runs the run
scripts of the newly created cases one after the other. If the cases have run scripts, it also receives submit_all.sh, which submits the new
cases to qjob as job arrays (one array per group of cases with the same resources; see docs/sweep.md). Nothing is written if there is any
problem with the description or the skeletons.
"""

from koehnlab.sweep import (
    MANIFEST_NAME,
    PlanOptions,
    SubmitOptions,
    Templates,
    describe_resources,
    group_by_resources,
    load_hooks,
    read_template_directory,
    parse_sweep,
    plan_sweep,
    write_sweep,
)
from koehnlab.sweep.hooks import Hooks

import argparse
import json
import sys
from typing import List, Optional

EXAMPLE = """\
Example description (two axes; the second one depends on the first; plus estimates derived from the basis set):

    {
      "axes": [
        {"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ"]},
        {"key": "scf", "choices": [{"name": "rhf", "value": "{rhf}"}, {"name": "mcscf", "value": "{mcscf}"}]},
        {"key": "corr", "when": {"scf": "rhf"}, "values": ["ccsd", "cic"]}
      ],
      "exclude": [{"basis": "cc-pVTZ", "scf": "mcscf"}],
      "derived": {"memory": {"from": "basis", "table": {"cc-pVDZ": 100, "cc-pVTZ": 800}}}
    }

and a skeleton file using it:

    memory,{{ memory }},m
    basis={{ basis }}
    {{ scf }}
    {{ corr }}

creates the directories cc-pVDZ_rhf_ccsd, cc-pVDZ_rhf_cic, cc-pVDZ_mcscf, cc-pVTZ_rhf_ccsd, cc-pVTZ_rhf_cic (with --basename calc: calc_cc-pVDZ_...).
"""


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=EXAMPLE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--spec",
        "-s",
        metavar="PATH",
        required=True,
        help="JSON file describing what to vary",
    )
    parser.add_argument(
        "--skeleton",
        "-i",
        metavar="PATH",
        help="Skeleton of the input file (the file <case directory><input extension>)",
    )
    parser.add_argument(
        "--template-dir",
        "-t",
        metavar="PATH",
        help="Template directory (e.g. a TURBOMOLE input): its whole content, including subdirectories, is copied into every case directory. "
        "{{ key }} is replaced in text files and in the names of files and directories; files that are not UTF-8 text are copied unchanged. "
        "Can be combined with --skeleton",
    )
    parser.add_argument(
        "--no-render",
        metavar="PATTERN",
        action="append",
        default=[],
        help="Copy the files of the template directory matching this pattern (shell wildcards, matched against the path relative to "
        "the template directory and the file name) unchanged. Can be given several times",
    )
    parser.add_argument(
        "--run-skeleton",
        "-r",
        metavar="PATH",
        help="Skeleton of a run script that is created (executable) in every case directory, e.g. to submit the calculation",
    )
    parser.add_argument(
        "--aux-dir",
        metavar="PATH",
        help="Directory whose contents (including subdirectories) are copied into every case directory",
    )
    parser.add_argument(
        "--hooks",
        metavar="PATH",
        help="Python file with the optional functions derive(parameters) -> dict (additional parameters) and exclude(parameters) -> bool",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        metavar="PATH",
        default=".",
        help="Where to create the case directories (default: %(default)s)",
    )
    parser.add_argument(
        "--basename",
        metavar="NAME",
        default="",
        help="Prefix of the names of the case directories",
    )
    parser.add_argument(
        "--input-extension",
        metavar="EXT",
        default=".inp",
        help="Extension of the input files, including the period (default: %(default)s)",
    )
    parser.add_argument(
        "--run-script-name",
        metavar="NAME",
        default="run",
        help="Name of the run scripts (default: %(default)s)",
    )
    parser.add_argument(
        "--job-name",
        metavar="NAME",
        help="Name of the qjob jobs in submit_all.sh (default: the base name, else 'sweep'); with several resource groups followed by _<number>",
    )
    parser.add_argument(
        "--max-running",
        metavar="N",
        type=positive_int,
        help="At most this many tasks of a job array run at once (default: no limit)",
    )
    parser.add_argument(
        "--no-submit-script",
        action="store_true",
        help="Don't write submit_all.sh and sweep_task.sh",
    )
    parser.add_argument(
        "--extend",
        action="store_true",
        help="The output directory may already contain cases of this sweep: only the missing ones are created (otherwise an existing "
        "case directory is an error). Cases are only compared by name, a warning is given if their recorded parameters differ",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ignore the markings of axes and choices as inactive in the description and create all cases",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Only list the cases and their parameters, don't write anything",
    )
    args = parser.parse_args(argv)

    problems: List[str] = []
    try:
        with open(args.spec, encoding="utf-8") as f:
            data = json.load(f)
        sweep, spec_problems = parse_sweep(data)
        problems.extend("%s: %s" % (args.spec, p) for p in spec_problems)
    except (OSError, ValueError) as e:
        sweep, data = None, None
        problems.append("Cannot read '%s': %s" % (args.spec, e))

    hooks = Hooks()
    if args.hooks is not None:
        hooks, hook_problems = load_hooks(args.hooks)
        problems.extend(hook_problems)

    templates: Optional[Templates] = None
    try:
        directory = None
        if args.template_dir is not None:
            directory, directory_problems = read_template_directory(
                args.template_dir, args.no_render
            )
            problems.extend(directory_problems)
        elif args.no_render:
            problems.append("--no-render only makes sense together with --template-dir")
        if args.skeleton is None and args.template_dir is None:
            problems.append("Specify --skeleton and/or --template-dir")
        templates = Templates(
            read_text(args.skeleton) if args.skeleton else None,
            read_text(args.run_skeleton) if args.run_skeleton else None,
            directory,
        )
    except (OSError, UnicodeDecodeError) as e:
        problems.append("Cannot read a skeleton file: %s" % e)

    if sweep is not None and templates is not None and not problems:
        options = PlanOptions(
            args.basename, args.input_extension, args.run_script_name, args.all
        )
        plan = plan_sweep(sweep, templates, options, hooks)
        problems.extend(plan.problems)
        for warning in plan.warnings:
            print("Warning: %s" % warning, file=sys.stderr)

        if not problems and args.dry_run:
            for case in plan.cases:
                print(case.case_dir)
                for key, value in case.parameters.items():
                    text = str(value).replace("\n", " ")
                    print(
                        "    %s = %s"
                        % (key, text if len(text) <= 60 else text[:57] + "...")
                    )
            print("%d case(s)" % len(plan.cases))
            groups = group_by_resources(plan.cases)
            if groups and not args.no_submit_script:
                summary = "; ".join(
                    "%d x %s" % (len(g.cases), describe_resources(g.resources))
                    for g in groups
                )
                print("Job arrays in submit_all.sh: %s" % summary)
            return 0

        if not problems:
            submit = (
                None
                if args.no_submit_script
                else SubmitOptions(
                    args.job_name or args.basename or "sweep", args.max_running
                )
            )
            result = write_sweep(
                plan,
                args.out_dir,
                extend=args.extend,
                aux_dir=args.aux_dir,
                submit=submit,
            )
            problems.extend(result.problems)
            for warning in result.warnings:
                print("Warning: %s" % warning, file=sys.stderr)
            if not problems:
                print(
                    "Created %d case(s) in %s (parameters recorded in %s)"
                    % (len(result.created), args.out_dir, MANIFEST_NAME)
                )
                if result.skipped:
                    print("Skipped %d existing case(s)" % len(result.skipped))
                if result.submit_script:
                    print("Submit them to qjob with %s" % result.submit_script)
                    print(
                        "(its arguments are passed on to qjob; --dry-run shows the job scripts)"
                    )
                return 0

    for problem in problems:
        print("Error: %s" % problem, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
