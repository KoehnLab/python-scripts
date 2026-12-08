# Documentation

- [Structure builder](structure_builder.md): generating XYZ structures from bond lengths, angles and dihedral angles (including
  planar/linear molecules, symmetry and the standard orientation of the result). The example files used in the documentation are in
  [`examples/`](examples).
- [Extracting Molpro results](molpro_xml_extraction.md): collecting energies and excitation energies of many Molpro calculations
  (XML output) in a table, with output as text, CSV, JSON, Parquet, Excel or a pandas DataFrame.
- [Parameter sweeps](sweep.md): setting up a series of calculations that differ in a few parameters (basis sets, methods, bond lengths, ...)
  from one skeleton input or a template directory (e.g. TURBOMOLE) and a JSON description, with derived resource estimates, a manifest of the parameters per case, and extending an
  existing sweep. The example files are in [`examples/`](examples) (`sweep*`).
