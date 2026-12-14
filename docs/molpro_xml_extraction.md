# Extracting results from Molpro XML files

`scripts/extract_data.py` collects the results of Molpro calculations from their XML output files (`*.xml`) in one table. It works for any
number of files, molecules, basis sets, methods and states.

## Quick start

```bash
# Search directories recursively (or pass XML files directly) and print a table
extract_data.py path/to/calculations

# Write a file; the format follows the suffix (.csv, .tsv, .json, .jsonl, .md, .parquet, .xlsx)
extract_data.py path/to/calculations -o results.csv

# One column per basis set, e.g. to compare excitation energies
extract_data.py path/to/calculations -p "Exc. energy" --pivot basis_set
```

Example output:
```
molecule molecular_formula charge point_group basis_set  command     property method irrep state       value unit
    C4H6             C4H6+      1         C2h DEF2-TZVPP   DF-RHF       Energy    RHF    bu     1 -154.690521  E_h
    C4H6             C4H6+      1         C2h DEF2-TZVPP DF-CMRCC Total energy  MRCC2    bu     1 -155.301623  E_h
```

Warnings and errors that Molpro wrote to the XML files, as well as files that could not be read, are listed on stderr (silence with `-q`).

## The table

The result is a *tidy* table with one row per extracted value. All aspects of a value are columns:

| Column | Meaning |
|---|---|
| `molecule` | Name of the XYZ file given via `geometry=<name>.xyz` in the input. Empty if there is no such name |
| `molecular_formula` | Molecular (sum) formula of the geometry in Hill order, followed by the charge if there is one: `C3H5`, `C4H6+`, `Cl4Rh-`, `C6H62+` (charge 2+ of C6H6). Empty if the file contains no geometry |
| `charge` | Total charge, see "Charges" below. Empty if unknown, in which case the formula has no suffix |
| `point_group` | Abelian point group that Molpro used, capitalized as `C2v`, `D2h`, `D2`. Calculations without symmetry (`nosym`, or a molecule without any) are `C1`. Taken from the XML file; empty if it does not state one |
| `active_space` | Active space of multireference calculations as `CAS(<electrons>,<orbitals>)`, e.g. `CAS(6,5)`, see "Active spaces" below. Empty for other methods or if unknown |
| `active_occ`, `inactive_occ` | Numbers of active and of doubly occupied (core and closed-shell) orbitals per irrep, in Molpro's order of the irreps, e.g. `2,1,1,1` and `16,10,10,4`. A single number without symmetry |
| `label` | Optional text that tells apart calculations of the same molecule and basis set, see "Labels" below. Empty by default |
| `basis_set`, `functional` | From the `<summary>` of the job step; steps without a summary inherit the value of earlier steps |
| `command` | Molpro command of the job step. A trailing `-SCF` is dropped (`DF-RHF-SCF` -> `DF-RHF`) unless the input uses the long name |
| `property`, `method` | Name and method of the property, e.g. `Exc. energy` / `LR-MRCC2`. For energies of calculations with a dispersion correction the method gets a suffix, e.g. `RKS+D4` |
| `multiplicity`, `state` | State labels as reported by Molpro |
| `irrep` | Irreducible representation of the state as lowercase name (`ag`, `b3u`, `a1`, `a'`) instead of Molpro's number. Taken from the irrep table of the XML file, with Molpro's standard order for the point group as fallback |
| `value`, `unit` | Value (empty for non-scalar properties such as dipole moments) and its unit (atomic units) |
| `principal`, `messages` | Whether Molpro flags the property as principal; warnings/errors of the job step |
| `job_alerts` | Number of alerts (the problems reported for the file, e.g. step errors/warnings, missing input, charge conflicts, unknown irreps) raised while processing the job the value came from; 0 for a clean job. The same for all rows of a job |
| `date` | When the calculation was run (UTC, from the XML metadata; empty if missing) |
| `source_path`, `job_index`, `step_index` | Where the value came from |

If an XML file does not contain the input, the copy of the input at the top of the output file (`<name>.out`) is used, as it is guaranteed to belong to the same run. Failing that, the input file next to the XML file is used: `<name>.inp` (or `.com`) in the same directory, where `<name>` is the base name of the XML file or a prefix of it ending before a `.`, so `calc.inp` belongs to `calc.20261119-130642-ab12.xml`. The longest matching name wins.

Several molecules or basis sets in a single calculation are supported: the context is tracked per job step, and several `geometry=` entries in
the input are assigned to the geometries in the order they occur. A geometry is a run of job steps with the same coordinates, so molecules with
the same formula (e.g. a singlet and a triplet geometry of one molecule) get their own names. The same file named several times in a row counts
once. If the number of `geometry=` files does not match the number of geometries in the XML file, the files are assigned to the distinct
molecular formulas instead (if their numbers match), otherwise `molecule` stays empty.

## Charges

The charge can differ between the job steps of one calculation. As the XML file only reports it for few steps, **keep the Molpro output file
next to the XML file**, with the same base name and the suffix `.out`. The sources are, in this order:

1. The orbitals that a job step wrote to the XML file.
2. The output file: the nuclear charge minus the number of electrons that the program prints. The nuclear charge reported by Molpro already
   excludes the electrons replaced by effective core potentials (ECPs).
3. Otherwise a program inherits the charge of the preceding one, unless the `CHARGE` variable was set in between.

Without output file, a change of the charge would go unnoticed. Steps then only inherit a charge if the input specifies no numbers of electrons
(`nelec=` or in a `wf` card) and all `charge=` settings precede the first HF, KS or MCSCF command. Settings in included files are not detected.
The input is never used to determine the value of the charge,
and calculations are not assumed to be neutral. Results with unknown charge are reported on stderr.

## Active spaces

The active space is taken from the output file, so **keep it next to the XML file** as for the charges. Otherwise, MULTI steps that wrote
their natural orbitals to the XML file (many don't) get it from the occupation numbers: orbitals that are neither empty nor doubly occupied are
active. Active orbitals that are exactly empty or doubly occupied are missed this way. Without output file, the steps of other programs have no
active space, even if they follow such a MULTI step.

It is reported for the results of
MULTI (CASSCF, CASCI) and of the multireference programs MRCI, CASPT2 (RS2, RS2C), NEVPT2 and CMRCC. Single-reference MRCI or perturbation
theory with unpaired electrons counts as well, with these as active space. Results of other programs, e.g. open-shell coupled cluster, have none.

- `CAS(n,m)` only gives the numbers of active electrons and orbitals. Restrictions of the CI space (e.g. RAS) are not shown.
- `active_space` is empty if the number of electrons is not unique, e.g. for state averaging over different charges. The orbital numbers are
  still given.
- MRCI does not print the number of electrons. It is taken from earlier steps of the job with the same active and inactive orbitals, if these
  agree on it and one of them has the same charge. It stays unknown if an MRCI block of the input sets the number of electrons or the charge
  (`wf,<nelec>,...`, `nelec=`, `charge=`).
- Nested steps (e.g. of geometry optimizations) have no output of their own. Unless the occupation numbers tell their active space, they get the active space of the earlier steps of the job with
  the same command, provided that these all agree.

## Choosing what to extract

| Option | Effect |
|---|---|
| `-p NAME ...` / `--all-properties` | Properties to extract (default: `Energy`, `Total energy`, `Exc. energy`) |
| `--include-non-principal` | Also take properties that are not flagged as principal |
| `--nested-steps none\|last\|all` | Steps inside other steps, e.g. the single points of a geometry optimization (default: the last one) |
| `--keep-errored` | Do not skip job steps that reported an error |
| `--columns ...` / `--all-columns` | Columns to output |
| `--pivot COLUMN` | Spread the values of a column over several columns (the first value is kept if results are not unique). Pivoting on one of the active space columns ignores the other two when forming rows |

## Merging into an existing table

Results can be collected over time in a storage file instead of re-extracting everything every time:

```bash
# Creates results.csv or adds the new results to it (any format that can be read back: csv, tsv, json, jsonl, parquet, xlsx)
extract_data.py path/to/new_calculations --merge-into results.csv
```

A result is identified by `molecule`, `molecular_formula`, `charge`, `point_group`, `active_space`, `active_occ`, `inactive_occ`, `label`,
`basis_set`, `functional`, `command`, `property`, `method`, `multiplicity`, `irrep` and `state`. The file it came from does not matter, so several runs of the same calculation count as the same
result. Without a molecule name, calculations on e.g. isomers (same formula and charge) are only told apart if one of the other columns
differs. If they agree in all of them, they conflict (or are merged into one if the values are equal as well); use labels to keep them apart.

**Caution:** a file that contains no geometry and whose input names no XYZ file gives results with neither molecule name nor formula. Entirely
unrelated calculations then count as the same result, such that e.g. `--on-conflict newer` drops all but one of them. Label such results.

Tables written by earlier versions can still be read (the column `formula` is renamed, the numeric column `symmetry` is dropped), but their results lack the charge, point group and irrep and may have a
formula as molecule name. They are therefore not recognized as identical to new results, so it is best to extract them again. The same applies to multireference
results of tables without the active space columns.

- Results that already exist with the same value are not added again. Running the same command twice therefore changes nothing.
- Results with the same identity but a different value are a **conflict**. By default the script aborts with a list of the conflicts and does
  not touch the storage file. `--on-conflict` selects another policy: `newer` (keep the result with the latest `date`), `keep-existing`,
  `replace` (take the new one) or `keep-both`.
- The storage file is replaced only after the merged table was written successfully.
- Results are never removed. If a calculation is deleted or its settings change, edit the storage file.
- `--merge-into` always writes the complete table and cannot be combined with `-o`, `--pivot` or column selection.

### Labels

The identity does not contain everything that can differ between calculations, e.g. the Molpro options or the starting orbitals. If you run
such variants for the same molecule and basis set, they show up as conflicts. Give them different **labels** to keep them apart. The label
is part of the identity and empty by default, so nothing changes if you don't use it.

| Option | Label |
|---|---|
| `--label TEXT` | The given text for all results of this run |
| `--label-from-path REGEX` | First capture group (else the whole match) of the expression, searched in the path of the XML file |
| `--label-from-input REGEX` | The same, searched line by line in the Molpro input |

If several options are given, the parts are joined by ` | `, and a part that does not match is left out. Examples:

```bash
# Different directories for different variants: label = name of the directory
extract_data.py runs/ --label-from-path '/(active_space|old_data)/' --merge-into results.csv

# Name of the run (the file name without the scheduler ID), e.g. 'ch3_dz_gecco' for 'ch3_dz_gecco.20261119-132252-ab12.xml'
extract_data.py runs/ --label-from-path '/([^/]+?)\.\d+-\d+[^/]*\.xml$' --merge-into results.csv

# Number of states from the input line '{casscf; ...; state,3}'
extract_data.py runs/ --label-from-input 'state,(\d+)' --merge-into results.csv
```

Reruns of the same variant have the same label and still conflict, which is what `--on-conflict newer` is for.

## Using it from Python

The script is a thin wrapper around the `koehnlab.io` modules. These need `pandas` and `lxml`, and can be used directly (e.g. in a notebook):

```python
from koehnlab.io.molpro_table import extract_table
from koehnlab.io.molpro_extract import ExtractionSpec

extraction = extract_table(["path/to/calculations"], ExtractionSpec(properties=("Exc. energy",)))
table = extraction.table              # pandas.DataFrame
extraction.problems                   # [(path, description), ...]

table.pivot_table(index=["molecule", "state"], columns="basis_set", values="value", observed=True)

# Merging into stored results
from koehnlab.io.molpro_table import conform_table, merge_tables
from koehnlab.io.tabular_output import read_table, write_table

stored = conform_table(read_table("results.csv"))
write_table(merge_tables(stored, table, on_conflict="newer"), "results.csv")
```

| Module | Purpose |
|---|---|
| `molpro_xml` | Parser. Returns plain `Record` objects, no pandas needed. Also names molecules |
| `molpro_output` | Charges and active spaces from the text output (`.out`), used by the parser |
| `molpro_extract` | `ExtractionSpec` and `select_records`: which results to keep and how to normalize them |
| `molpro_table` | `to_dataframe` / `extract_table`: builds the DataFrame |
| `molpro_table` also | `merge_tables(existing, new, on_conflict)` merges two tables as described above; `conform_table` restores the column types of a table read from a file |
| `tabular_output` | `write_table`, `read_table` and a registry of output formats (`register_format` adds new ones). Parquet and Excel need `pyarrow`/`openpyxl` |
