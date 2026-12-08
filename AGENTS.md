# AGENTS.md

Guidance for AI coding agents working in this repository. The [README](README.md), [packages/koehnlab/README.md](packages/koehnlab/README.md) and
[tests/README.md](tests/README.md) are the authoritative human docs; read them too. This file summarizes them and adds general conventions.

## Layout

- `packages/koehnlab/`: reusable library code, imported as `koehnlab` (needs `PYTHONPATH=<repo>/packages`). Sub-packages: `finite_differences`,
  `io`, `molecular`, `print_utilities`, `spin_hamiltonians`, `sweep`, `utilities`.
- `scripts/`: executable command-line tools built on the package (e.g. `extract_data.py`, `build_structure.py`, `create_sweep.py`).
- `docs/`: user documentation for the larger tools (`molpro_xml_extraction.md`, `structure_builder.md`, `sweep.md`; index in `docs/README.md`),
  example files in `docs/examples/`.
- `tests/`: `unittest` tests, test data in `tests/data/`.

## Commands

```bash
export PYTHONPATH="$PWD/packages"
python3 -m unittest                                   # all tests; must pass before committing
python3 -m unittest tests.test_molpro_table           # a single module
pyright                                               # type check (CI runs it too)
black .                                               # format (CI runs `black --check`)
```

Use `unittest` for running tests. CI (`.github/workflows/checks.yml`) runs `python3 -m unittest`, pyright and `black --check` on every PR,
so all three must be clean. Fix pyright errors in tests as well as in library code. CI pins black to the 26.x releases; when that pin is
raised, reformat the whole repository in a separate commit.

## Code conventions

- Put library code in `packages/koehnlab/<subpackage>/`. Never put executable files there. Anything runnable goes in `scripts/`, with a `main()`
  guarded by `if __name__ == "__main__":`. The parts of a script that can be reused belong in the package, the script stays thin (argument parsing,
  printing, file I/O).
- New sub-packages need an `__init__.py` and an entry in `packages/koehnlab/__init__.py` (alphabetical). Export public symbols from the
  sub-package's `__init__.py`.
- Keep external dependencies minimal. A new dependency must be added to `requirements.txt` (and documented if it is not obvious).
- Match the surrounding style: type hints (`Optional[...]`), dataclasses for plain data, short docstrings stating what and, where non-obvious, why.
- All Python code is formatted with [black](https://pypi.org/project/black/) using its default settings (88 columns, no config file). Run
  `black` on files you change before committing and never commit unformatted code. Prose in Markdown files is wrapped at about 150 columns
  (tables and long links excepted).
- Parsers and extractors never raise on malformed user data. They report it as a problem (string in `ParseResult.problems`, collected as
  `(path, text)` in `Extraction.problems`) and carry on, so one bad file does not abort a batch.
- Keep the layers separate in the Molpro extraction: `molpro_xml.py` (parse to `Record`s, no pandas) -> `molpro_extract.py` (selection spec) ->
  `molpro_table.py` (DataFrame, merging) -> `tabular_output.py` (file formats). New per-result information goes through all of them: `Record`
  field, `COLUMNS`/dtype lists, `to_dataframe`, docs, tests.
- Table columns that identify a result are in `KEY_COLUMNS` (merge identity). Origin/bookkeeping columns (`source_path`, indices, `date`,
  `job_alerts`) are not. Old tables must still load through `conform_table`, so adding a column must not break existing CSV/Excel files.
- Normalize vendor quirks at the parsing boundary (e.g. Molpro's `a"` irrep names become `a''`), and handle several Molpro versions explicitly
  rather than assuming one XML layout.

## Tests

- Every new function or behavior gets a test; bug fixes get a regression test that fails without the fix.
- Files are `tests/test_<topic>.py` (letters, digits, underscores only), classes derive from `unittest.TestCase`.
- Use real, trimmed Molpro output in `tests/data/molpro_xml/` as fixtures and note the Molpro version when adding one. Prefer fixtures over
  mocking. Build small variants inline when a test needs a specific quirk.
- Tests that depend on the column set (`COLUMNS`) should derive from it, not hard-code it.
- Documentation examples are tested (`tests/test_docs_examples.py`), so keep code blocks in `docs/` runnable and correct.

## Documentation

- User-visible changes (new column, option, behavior) update the matching file in `docs/` in the same change, usually as one table row or short
  paragraph. Document edge cases and limits (for example what is deliberately not counted).
- New script options must show up in `--help` and in the docs.

## Git and commits

- Work on a topic branch (e.g. `molpro-irrep-point-group`), not `main`. Branches are merged through GitHub pull requests.
- Small, focused commits, each leaving tests and pyright green: one logical step each (parser, table, script option, docs). Implement a feature
  and its tests together; docs can be a follow-up commit but generally should go into the commit implementing the feature.
- Subject line: imperative, capitalized, no trailing period, about 70 characters or fewer ("Add ...", "Fix ...", "Document ...", "Normalize ...").
- Add a body only when the reason is not obvious, and explain why or which Molpro behavior prompted it, wrapped around 72-80 columns.
- Commits created with AI assistance end with the line `AI-assisted`. Never add any tool-attribution lines to commits. Particularly no
  `Co-Authored-By` lines.
- Do not commit unrelated, unstaged/ files or modifications (e.g. calculation data in the repo root or build caches (`.mypy_cache`, `__pycache__`).
  Stage files by name rather than with `git add -A`. Use `git add -p` in cases where you need to selectively stage parts of a file's modifications.
