# Dataset table for a paper

`write_dataset_table` turns the `datasets:` of a runcard into the LaTeX table
of datasets that every global-fit paper carries in an appendix:

```yaml
data_path: smefit_database/commondata
datasets:
  - {name: ATLAS_tt_8TeV_ljets_Mtt, order: NLO_QCD, group: LHC-top}
  - {name: LEP_eeWW_182GeV, order: LO, group: LEP}
fetch_bibtex: True                                       # optional: cite through INSPIRE
compile_pdf: True                                        # optional: also a PDF preview
dataset_table_caption: "Datasets included in the fit."   # optional
dataset_table_label: tab:datasets                        # optional
actions_:
  - write_dataset_table
```

It reads only `datasets` and `data_path`, so any fit runcard can run it as it
is, with no theory tables or coefficients involved. It writes
`<output>/dataset_table.tex`: an `xltabular` as wide as the text, with one row
per dataset (name, description, number of points, luminosity, reference) and
the total number of points. Datasets are listed under the heading of their
`group`, in the order of the runcard.

- References come from the `arxiv` field of each commondata file. By default
  each is written as a link to arXiv or INSPIRE, which needs no network and no
  `.bib` file.
- With `fetch_bibtex: True` the references are looked up on INSPIRE instead.
  The table `\cite`s them with INSPIRE keys, and
  `<output>/dataset_table.bib` holds the entries. A reference INSPIRE cannot
  resolve falls back to a link, with a warning.
- The paper needs `\usepackage{array,booktabs,xltabular,hyperref}`, plus
  `amsmath` for INSPIRE titles.
- With `compile_pdf: True` the table is also compiled with pdflatex into
  `<output>/dataset_table_preview.pdf`, to check it before it goes into the
  paper. Without pdflatex, a warning is logged and the `.tex` file is still
  written.

In a report, `{@dataset_table@}` shows the same rows as an HTML table, with
links.
