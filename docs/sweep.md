# Parameter sweeps

`scripts/create_sweep.py` sets up a series of calculations that only differ in a few parameters, e.g. the same Molpro calculation for several
basis sets and methods, or a molecule at several bond lengths. From **one skeleton input file** (or a whole **template directory**) and a **description of what to vary** it creates one
directory per combination, each with its own input file (and optionally a run script), plus a record of which parameters belong to which directory.

- [Quick start](#quick-start)
- [Terms](#terms)
- [The description file](#the-description-file)
- [Starting with a subset](#starting-with-a-subset)
- [Skeleton files](#skeleton-files)
- [Template directories](#template-directories)
- [Derived quantities](#derived-quantities)
- [Python hooks](#python-hooks)
- [Submitting with qjob](#submitting-with-qjob)
- [Output](#output)
- [Extending a sweep](#extending-a-sweep)
- [Command line reference](#command-line-reference)
- [Python API](#python-api)
- [Limitations](#limitations)

All example files used in this document are in [`examples/`](examples) and are tested.


## Quick start

`examples/sweep.json` describes the sweep, `examples/sweep_skeleton.inp` is the skeleton of the input file:

```bash
create_sweep.py --spec sweep.json --skeleton sweep_skeleton.inp --run-skeleton sweep_run.sh --basename calc --out-dir calculations --dry-run
```

lists the cases and their parameters without writing anything. Without `--dry-run` the directories (`calc_cc-pVDZ_rhf_ccsd`,
`calc_cc-pVDZ_rhf_cic`, ...) are created in `calculations/`, and `calculations/run_all.sh` runs all of them one after the other.
(The script is in `scripts/`; the `koehnlab` package has to be on your `PYTHONPATH`, see the main [README](../README.md).)


## Terms

| Term | Meaning |
| --- | --- |
| **axis** | A quantity that is varied, e.g. the basis set. Has a *key* (the name of the parameter). |
| **choice** | One value of an axis. Has a *name*, which is used in the directory name, and a *value*, which is what the templates get. |
| **case** | One combination of choices, i.e. one calculation. Has its own directory. |
| **parameter** | A key with its value in one case: the axes and the derived quantities. |

Names and values are separate because values can be long or contain characters that must not be part of a directory name
(`{cmrcc,max_en=4,max_res=2}`), whereas the name (`mrcc42`) is short and safe.


## The description file

A JSON file with the fields `axes`, `exclude`, `include` and `derived` (all optional, but there must be at least one case):

```json
{
  "axes": [
    {"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ"]},
    {"key": "scf", "choices": [
      {"name": "rhf",   "value": "{rhf; maxit,100}"},
      {"name": "mcscf", "value": "{mcscf; maxit,80}"}
    ]},
    {"key": "corr", "when": {"scf": "rhf"},   "values": ["ccsd", "cic"]},
    {"key": "corr", "when": {"scf": "mcscf"}, "choices": [{"name": "mrcc42", "value": "{cmrcc,max_en=4,max_res=2}"}]}
  ],
  "exclude": [
    {"basis": "cc-pVTZ", "scf": "mcscf"}
  ],
  "include": [
    {"name": "reference", "parameters": {"basis": "cc-pVQZ", "scf": "{rhf}", "corr": "ccsd"}}
  ]
}
```

### Axes

The axes are combined in the given order (cartesian product, the last axis varies fastest). The name of a case, and thereby its directory, is the
names of its choices joined by `_` (preceded by `--basename` if given). An axis has exactly one of

- `"values": [...]`: strings or numbers. Name and value are the same (`str(value)`).
- `"choices": [...]`: each choice is a string or number (like `values`) or an object with a `name`, an optional `value` (default: the name) and
  an optional `set` (see below).
- `"range": {"start": a, "stop": b, "num": n}` or `{"start": a, "stop": b, "step": s}`: numbers from `a` to `b` (both included), `n` evenly spaced
  or every `s`. The names are the numbers formatted with `"format"` (a Python format specification such as `".2f"`, default `"g"`):
  `{"key": "r", "range": {"start": 0.9, "stop": 1.1, "num": 5}, "format": ".2f"}` gives the names `0.90`, `0.95`, `1.00`, `1.05`, `1.10`.

Names may only consist of letters, digits and `. _ + -`. Keys must be valid identifiers (letters, digits, underscores) and must not be one of the
built-in keys (see [Skeleton files](#skeleton-files)).

**Linked parameters:** a choice can set further parameters at the same time via `"set"`, e.g. a basis set together with the matching ECP, so that
they cannot be combined wrongly:

```json
{
  "axes": [
    {"key": "heavy_atom", "choices": [
      {"name": "light", "value": "Zn", "set": {"basis": "def2-SVP", "ecp": "none"}},
      {"name": "heavy", "value": "Hg", "set": {"basis": "def2-TZVP", "ecp": "ecp60mdf"}}
    ]}
  ]
}
```

**Conditional axes:** `"when": {key: allowed, ...}` makes an axis apply only to cases where *all* conditions hold. A condition compares the name
or the value of an earlier parameter with `allowed`, a single value or a list of which one must match. For cases the axis does not apply to, the
parameter is simply not defined (and also does not contribute to the name). Several axes can have the same key if their conditions exclude each
other, as `corr` above; if they overlap the sweep is rejected. This is how non-rectangular grids are described: above, the methods that are
combined with `rhf` are different ones than those combined with `mcscf`.

### Excluding and adding cases

- `"exclude"`: a list of conditions (as in `when`); cases matching **all** conditions of **any** entry are dropped.
- `"include"`: explicit cases, each with a `name` (the directory name) and all `parameters`. This is the counterpart of `exclude`: it adds single
  cases, whereas `exclude` removes generated ones (so, unlike `exclude`, the entries are complete cases and not conditions). Included cases are added
  after the generated ones and are not affected by `exclude`. Use them for single special cases that don't fit the grid.


## Starting with a subset

A large sweep can be defined completely and be started in parts. In the description, an axis can list names of its choices as `"inactive"` (this
works for `values`, `choices` and `range`; use the names, i.e. `"2"` for the number 2), and a whole axis can be marked `"active": false`:

```json
{
  "axes": [
    {"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ", "cc-pVQZ"], "inactive": ["cc-pVTZ", "cc-pVQZ"]},
    {"key": "scf", "choices": [{"name": "rhf", "value": "{rhf}"}, {"name": "uhf", "value": "{uhf}"}], "active": false},
    {"key": "r", "range": {"start": 0.9, "stop": 1.1, "num": 5}, "format": ".2f", "inactive": ["0.95", "1.05"]}
  ]
}
```

- Inactive choices are left out. An axis that is not active is **not varied**: only its first choice (that is not inactive) is used, here `rhf`. It
  still takes part in the names of the cases (`cc-pVDZ_rhf_0.90`, ...), as does every other axis.
- Because the names of the cases do not depend on what is active, nothing changes for the cases you already created when you later remove the
  markings (or just some of them) and run the script again with `--extend`: only the additional cases are created.
- A note on what is left out is printed on every run (`Warning: Axis 'basis': left out cc-pVTZ, cc-pVQZ (inactive)`), `--all` ignores all markings.
- Inactive names that are not choices of the axis are rejected (typos). An axis without any active choice is an error, unless it has a `when`
  condition, in which case the cases it belongs to are dropped.
- `exclude` and `include` are not affected by this.


## Skeleton files

The input skeleton (`--skeleton`) and, optionally, the run script skeleton (`--run-skeleton`) are normal text files in which `{{ key }}`
(spaces are optional) is replaced by the value of the parameter `key`. Molpro's single braces, `$variables` and `%` are left alone.

```text
memory,{{ memory }},m
basis={{ basis }}
{{ scf }}
{{ corr }}
```

- Keys are **case sensitive** (`{{ Basis }}` is not `{{ basis }}`); spaces directly inside the braces don't matter: `{{basis}}`, `{{ basis }}` and
  `{{basis }}` are the same placeholder.
- Anything else between `{{` and `}}` on one line (`{{ my key }}`, `{{ 1x }}`, `{{ }}`) is not a valid placeholder and an error, so mistakes are not
  silently passed on to the calculation. If a text legitimately contains such braces, there is currently no way to escape them in a skeleton; in a
  template directory, exclude the file with `--no-render`.
- All placeholders are replaced in one pass, values are never searched for placeholders again.
- A placeholder that is not defined (typo, or a parameter that only exists for some cases) is an error that is reported with the affected
  cases, before anything is written. A parameter that no skeleton uses only gives a warning.
- Built-in keys: `case_dir` (name of the case directory), `case_index` (position in the sweep, starting at 0), `input_file` (name of the input
  file) and `basename` (the `--basename`).
- There is no way to write a literal `{{ key }}` into the output.

The run script skeleton typically starts the calculation or submits it to the queue. It gets the executable flag and the name `--run-script-name`.


## Template directories

Some programs need more than one input file, e.g. TURBOMOLE (`control`, `coord`, `basis`, ...). Instead of (or in addition to) a single skeleton
file, `--template-dir` takes a directory whose complete content is copied into every case directory:

```bash
create_sweep.py --spec sweep.json --template-dir template --out-dir calculations
```

with `examples/sweep_turbomole/` as an example (`sweep.json` and the directory `template/`). The rules are the same as for skeleton files:

- In **text files**, `{{ key }}` is replaced as described above. Line endings are kept as they are. TURBOMOLE's `$keywords` are not touched.
- In the **names of files and directories** `{{ key }}` is replaced as well (`scripts/run_{{functional}}.sh` becomes `scripts/run_pbe.sh`). The result
  must be a valid name (not empty, not `.` or `..`, no `/`), and two files must not end up with the same path.
- Files that are not valid UTF-8 text are copied unchanged, as are files matching a `--no-render PATTERN` (shell wildcards, matched against the path
  relative to the template directory and against the file name; the option can be repeated). Use it for text files that contain `{{` for other reasons.
- The **executable flag** of files is kept (the rendered file is executable if the template file was), empty subdirectories are created as well.
- Unknown placeholders are reported together with the file or file name they were found in, and nothing is written.

Together with `--skeleton` the generated input file (`<directory name><--input-extension>`) is written in addition to the template directory's content,
and a name that is used by both is an error. `--aux-dir` is still available for files that must be copied *without* any substitution, but
`--template-dir` with `--no-render` can do the same. The order is: auxiliary files, template directory, generated input and run script.

A `--run-skeleton` is optional and only needed for `run_all.sh`: that script runs the run script created from it. Scripts that come from the template
directory are not run by `run_all.sh`.


## Derived quantities

Simple relations such as resource estimates can be given in the description, in `"derived"`. Every entry defines a new parameter that can be used
in the skeletons like an axis. There are three forms, which can be combined:

```text
"memory": {"from": "basis", "table": {"cc-pVDZ": 100, "cc-pVTZ": 800}, "default": 2000}
```
a lookup on the name or value of the parameter `basis` (the entries of the table are always strings, also for numbers); `default` is optional, a
missing entry without default is an error for the cases concerned.

```text
"disk_space": {"rules": [
  {"when": {"basis": "cc-pVQZ", "scf": "mcscf"}, "value": 400},
  {"when": {"basis": "cc-pVQZ"}, "value": 200},
  {"value": 10}
]}
```
the value of the first rule whose `when` conditions (same as above) hold; a rule without `when` always applies. This is for dependences on several
parameters.

```text
"runtime": {"product": [
  {"from": "basis", "table": {"cc-pVDZ": 1, "cc-pVTZ": 5}},
  {"from": "scf", "table": {"mcscf": 3}, "default": 1}
]}
```
`sum` and `product` of numeric definitions of any of the three forms, e.g. a cost per basis set times a factor per method.

Derived quantities are evaluated in the order of the description and can use the ones before them. They cannot replace an existing parameter.
Everything more complicated (formulas, scaling with the size of the molecule) is a job for a [Python hook](#python-hooks).


## Python hooks

`--hooks FILE` loads a Python file that can define two functions (both optional). They get a dictionary with the parameters of the case (values,
including the declarative derived quantities):

```python
def derive(parameters):
    # Returns a dictionary with additional parameters (must not redefine existing ones)
    return {"memory_bytes": parameters["memory"] * 8 * 1024 * 1024}

def exclude(parameters):
    # Returns True to remove the case (called after derive)
    return parameters["basis"] == "cc-pVDZ" and parameters["scf"].startswith("{mcscf")
```

An exception in a hook is reported as a problem of the case concerned. See `examples/sweep_hooks.py`.


## Submitting with qjob

Sweeps are made for [job arrays](https://en.wikipedia.org/wiki/Job_array), and `create_sweep.py` prepares the submission with `qjob` for you
(it never submits anything itself). With a run script (`--run-skeleton`), the output directory also gets `submit_all.sh`:

```bash
create_sweep.py --spec sweep.json --skeleton skeleton.inp --run-skeleton run.sh --out-dir calculations --basename calc
calculations/submit_all.sh                  # submit all new cases
calculations/submit_all.sh --dry-run        # only show the job scripts that qjob would submit
calculations/submit_all.sh -c justus2 -q short   # arguments are passed on to qjob submit
```

**Run script:** it is run by qjob's `command` application inside the case directory (`sweep_task.sh` changes into it), so it can use the input file
by name and the job's environment: `$QJOB_NPROCS`, `$QJOB_SCRATCH` (a scratch directory of the task), `$QJOB_ARRAY_INDEX`. Everything that
qjob would do for you in an application like `molpro` (derive the memory from the input, name the output files) has to be done by the run script
itself, e.g. (`run.sh`, a [skeleton](#skeleton-files) like any other):

```text
#!/usr/bin/env bash
molpro -n "$QJOB_NPROCS" -d "$QJOB_SCRATCH" -W . {{ input_file }}
```

**Resources:** all tasks of a job array have the same resources, so the cases are *grouped*: the cases with the same resources form one array
(a group of a single case is submitted as an ordinary job). The resources of a case are the parameters with these reserved names, if the case has
them; they become the corresponding options of `qjob submit`:

| Parameter | qjob option | Example |
| --- | --- | --- |
| `cores` | `-n` | `8` |
| `nodes` | `-N` | `2` |
| `mem_per_core` | `-m` (GiB) | `4` |
| `walltime` | `-t` | `2h`, `1d`, `1h30m` |
| `queue` | `-q` | `short` |
| `disk` | `--disk` (GiB) | `100` |

Like all parameters they come from axes, [derived quantities](#derived-quantities) or [hooks](#python-hooks), so the demands can be inferred from the
other parameters:

```json
{
  "axes": [
    {"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ", "cc-pVQZ"]},
    {"key": "method", "values": ["ccsd", "ccsd_t"]}
  ],
  "derived": {
    "mem_per_core": {"from": "basis", "table": {"cc-pVDZ": 4, "cc-pVTZ": 8, "cc-pVQZ": 20}},
    "walltime": {"rules": [
      {"when": {"method": "ccsd_t", "basis": "cc-pVQZ"}, "value": "3d"},
      {"when": {"basis": "cc-pVQZ"}, "value": "1d"},
      {"when": {"basis": "cc-pVTZ"}, "value": "8h"},
      {"value": "2h"}
    ]}
  }
}
```

The values must be what qjob expects (`walltime` text such as `2h` or `1d`, not a bare number of hours). The example gives four groups: the
two `cc-pVDZ` cases and the two `cc-pVTZ` cases are one job array each, and the two `cc-pVQZ` cases differ in their walltime, so they are submitted as
ordinary jobs (an array needs at least two tasks). Cases without a reserved parameter get the defaults of qjob and the cluster. What applies to all cases (the cluster `-c`, the number of cores
`-n`, ...) is passed to `submit_all.sh`, or edit the script; `--dry-run` of `create_sweep.py` shows the arrays that will be created. The parameters are
also usable in the skeletons (e.g. `-m {{ mem_per_core }}`), and they don't give an "unused parameter" warning. A resource value must be text or a
number without spaces and not start with `-`.

**Details:**

- `--job-name` (default: `--basename`, else `sweep`) is the name of the jobs, followed by `_1`, `_2`, ... if there are several arrays.
  `--max-running N` limits the tasks of each array that run at once. `--no-submit-script` suppresses the files.
- Like `run_all.sh`, `submit_all.sh` only covers the cases created by this run of `create_sweep.py` and is replaced by the next one. With
  `--extend` you thus submit exactly the cases you have added. The case directories are written into the script, so batches don't interfere even
  if an earlier array is still waiting in the queue.
- `qjob list` and `qjob status` show the progress of the arrays. The output of qjob (`<job>.<tag>.<index>.console_out`) is in the output
  directory, the results of the calculations stay in their case directories (also on remote clusters, where the case directories are `--stage`d).
- Arrays need a scheduler that supports them (PBS, SLURM). Which cases failed is shown by `qjob status`; to rerun some of them, remove their
  directories (or all of them) and create them again with `--extend`, or run their run scripts by hand.

## Output

```
calculations/
    sweep.json                       manifest
    run_all.sh                       runs the new cases one after the other (only if run scripts exist)
    submit_all.sh, sweep_task.sh     submit the new cases to qjob as job arrays (only if run scripts exist)
    calc_cc-pVDZ_rhf_ccsd/
        calc_cc-pVDZ_rhf_ccsd.inp    input file (if --skeleton was given; <directory name><--input-extension>)
        run                          run script (executable, if --run-skeleton was given)
        ...                          the content of --template-dir (rendered) and of --aux-dir (also subdirectories)
```

`sweep.json` contains one entry per case with the directory, the chosen names (`labels`) and all `parameters`. It makes it possible to assign
results to parameters later, e.g. to join the table of `extract_data.py` (which knows the directory of every result) with the parameters.
Parameter values that cannot be represented in JSON are written as their string representation.

`run_all.sh` calls the run script of every newly created case in its directory, continues if one fails and lists the failed cases at the end
(exit status 1). How a case is run (directly, `qsub`, `sbatch`, ...) is up to the run script skeleton.

**Nothing is written** if the plan has any problem: invalid description, unknown placeholders, a hook that fails, cases that would end up in
the same directory, a missing auxiliary directory or an existing case directory (see below). Use `--dry-run` to check.


## Extending a sweep

If another basis set or method is added to the description later, run the script again with `--extend` and the same output directory: only the
cases whose directory does not exist yet are created. Existing directories are not touched (so results stay where they are), `sweep.json` keeps the
old entries and gets the new ones, and `run_all.sh` is replaced by one that only runs the new cases. Without `--extend` an existing case directory
is an error.

Existing cases are identified by their directory name only. If their recorded parameters differ from the current ones (e.g. because the value of
a choice was changed) or they are not in the manifest, a warning is printed, but nothing is changed.


## Command line reference

```
create_sweep.py --spec PATH [--skeleton PATH] [--template-dir PATH [--no-render PATTERN ...]] [--run-skeleton PATH] [--aux-dir PATH] [--hooks PATH] [--out-dir PATH]
                [--basename NAME] [--input-extension EXT] [--run-script-name NAME] [--job-name NAME] [--max-running N] [--no-submit-script]
                [--extend] [--all] [--dry-run]
```

| Option | Meaning |
| --- | --- |
| `--spec`, `-s` | The JSON description (required) |
| `--skeleton`, `-i` | Skeleton of the input file |
| `--template-dir`, `-t` | Template directory that is copied (with substitution) into every case directory. At least one of `--skeleton` and `--template-dir` is required |
| `--no-render` | Copy template directory files matching this pattern unchanged (repeatable) |
| `--run-skeleton`, `-r` | Skeleton of the run script |
| `--aux-dir` | Directory whose contents are copied unchanged (recursively) into every case directory before anything else is written |
| `--hooks` | Python file with `derive` and/or `exclude` |
| `--out-dir`, `-o` | Directory in which the case directories are created (default: `.`) |
| `--basename` | Prefix of the case directory names |
| `--input-extension` | Extension of the input files including the period (default: `.inp`) |
| `--run-script-name` | Name of the run scripts (default: `run`) |
| `--job-name` | Name of the qjob jobs in `submit_all.sh` (default: `--basename`, else `sweep`) |
| `--max-running` | Run at most this many tasks of each job array at once |
| `--no-submit-script` | Don't write `submit_all.sh` and `sweep_task.sh` |
| `--extend` | Keep existing case directories and only create the missing ones |
| `--all` | Ignore `active`/`inactive` markings in the description and create all cases |
| `--dry-run`, `-n` | Only list the cases and parameters |

The exit status is 0 on success and 1 if there were problems (they are printed to stderr). Warnings do not change the exit status.


## Python API

The script is a thin wrapper around `koehnlab.sweep`:

```python
from koehnlab.sweep import parse_sweep, plan_sweep, write_sweep, Templates, PlanOptions

sweep, problems = parse_sweep({"axes": [{"key": "basis", "values": ["cc-pVDZ", "cc-pVTZ"]}]})
plan = plan_sweep(sweep, Templates("basis={{ basis }}"), PlanOptions(basename="calc"))  # template directory: Templates(directory=read_template_directory(path)[0])
print([case.case_dir for case in plan.cases])  # ['calc_cc-pVDZ', 'calc_cc-pVTZ']
assert not problems and not plan.problems
# write_sweep(plan, "calculations")
```

`parse_sweep`, `plan_sweep` and `write_sweep` never raise on malformed user data but return their problems as lists of strings (`problems` of
`parse_sweep`, `SweepPlan.problems`, `WriteResult.problems`); `write_sweep` does nothing if the plan has problems. `Sweep`, `Axis` and `Choice`
can also be created directly in Python instead of from JSON.


## Limitations

- The description is JSON only (no comments); there is no YAML/TOML support in order to avoid dependencies.
- Only the full grid with conditions is supported. Axes cannot be varied "in lock-step" other than by linking parameters with `set`.
- Cases are identified by their directory name, which is the concatenation of the choice names: renaming a choice creates new directories.
- Directories of cases that were removed from the description are never deleted.
- `run_all.sh` runs the cases sequentially; use `submit_all.sh` (qjob job arrays) to run them in parallel. Other queueing systems than qjob are not supported by the generated scripts.
- Template directories: symbolic links are followed (their content is copied) and of the file modes only the executable flag is kept.
- Template substitution is textual: there are no conditionals or loops in the skeletons. Use a derived quantity or a hook to compute the text.
