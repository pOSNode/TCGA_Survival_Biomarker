# Cancer gene-expression survival and biomarker analysis

Survival and biomarker analysis linking tumour gene expression to patient
outcome, using Kaplan-Meier estimation, the log-rank test and Cox proportional
hazards regression ([lifelines](https://lifelines.readthedocs.io/)). Designed
to run on **TCGA** cohorts pulled from the public
[cBioPortal](https://www.cbioportal.org/) API, with a modular pipeline and a
narrative notebook.

## Workflow

```
load cohort  ->  overall Kaplan-Meier  ->  univariate Cox screen
(HR per SD of expression, BH-FDR)  ->  Kaplan-Meier for top biomarker
(median high vs low, log-rank)  ->  multivariate Cox (adjusted for clinical
covariates)  ->  figures + result tables
```

## Example output

Figures below are from the offline validation cohort (see *Data*). Running with
internet reproduces the equivalent figures on a TCGA cohort.

Overall survival, and adjusted hazard ratios from the multivariate model:

![Overall KM](figures/km_overall.png)
![Forest](figures/forest_multivariate.png)

Top univariate prognostic genes, and survival split by the leading biomarker:

![Screen](figures/hr_screen.png)
![Biomarker KM](figures/km_biomarker.png)

## Data

By default (`--source auto`) the pipeline fetches a TCGA cohort from cBioPortal:
overall survival (`OS_MONTHS`, `OS_STATUS`) plus mRNA expression for a panel of
breast-cancer prognostic genes. Any cBioPortal study id works, for example:

```bash
python -m src.pipeline --source tcga --study luad_tcga_pan_can_atlas_2018
```

If cBioPortal is unreachable (offline / restricted network / CI), it falls back
to a **real breast-cancer expression-survival cohort** (Desmedt et al., 2007;
GSE7390; 198 patients, distant-metastasis outcome) bundled with this repository
as CSVs (`data/fallback_*.csv`), so no compiled dependencies are needed. The
analysis is identical either way, and the committed example
figures come from that cohort. Note that the fallback reports expression
features as Affymetrix probe IDs, whereas TCGA reports gene symbols.

You can also point the pipeline at data you have already downloaded, which is
the most reliable route. On a cBioPortal study page, use "Download" to get the
clinical table and an expression matrix, then:

```bash
python -m src.pipeline --source local \
    --expr expression.tsv --clinical clinical.tsv \
    --duration-col OS_MONTHS --event-col OS_STATUS
```

The loader accepts either genes-in-rows or samples-in-rows expression matrices,
and handles both numeric (0/1) and cBioPortal-style ("1:DECEASED") survival
status.

## Repository structure

```
tcga-survival-biomarker/
├── notebooks/
│   └── survival_analysis.ipynb   # narrative walkthrough
├── src/
│   ├── data.py                   # loaders: cBioPortal / local / fallback
│   └── pipeline.py               # KM, Cox screen, multivariate model, figures + CLI
├── figures/                      # example figures (from validation cohort)
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# notebook
jupyter lab notebooks/survival_analysis.ipynb

# command-line pipeline
python -m src.pipeline --source auto --figdir figures --outdir results
python -m src.pipeline --source fallback     # force the offline cohort
```

Outputs: `figures/` (km_overall, hr_screen, km_biomarker, forest_multivariate)
and `results/` (`univariate_screen.csv`, `multivariate_cox.csv`).

## Method notes

- **Hazard ratios per SD.** Expression is z-scored, so each hazard ratio is the
  change in risk per standard deviation of expression, comparable across genes.
- **Screening.** The univariate Cox screen is exploratory; Benjamini-Hochberg
  FDR is reported alongside raw p-values.
- **Adjusted effect.** The multivariate Cox model tests whether the leading
  biomarker carries prognostic information beyond standard clinical variables
  (age, tumour size, grade, ER status where available), with the concordance
  index summarising discrimination.
- **Biomarker dichotomy.** Median split is used for the Kaplan-Meier
  visualisation only; all modelling treats expression as continuous.

## Reproducibility

Deterministic throughout, result tables written to `results/`, and a pinned
environment in `requirements.txt`.
