"""
Data loading for the cancer expression-survival analysis.

Three sources, all returning the same standardised pair:
    clin : DataFrame indexed by sample id, with columns
           'duration' (months), 'event' (1 = event, 0 = censored) and any
           available clinical covariates.
    expr : DataFrame indexed by sample id, columns = genes / probes.

1. load_cbioportal(...)  -> pull a TCGA cohort from the public cBioPortal API
                            (run on a machine with internet).
2. load_local(...)       -> read expression and clinical matrices you have
                            already downloaded (e.g. from cBioPortal or UCSC
                            Xena).
3. load_fallback()       -> a real, packaged breast-cancer gene-expression
                            survival cohort (Desmedt et al., 2007; GSE7390),
                            used for offline / CI runs and the example figures.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

# A compact panel of well-known breast-cancer prognostic / proliferation genes.
DEFAULT_GENES = [
    "MKI67", "ESR1", "PGR", "ERBB2", "AURKA", "BIRC5", "CCNB1", "MYBL2",
    "EGFR", "BCL2", "CCND1", "MMP11", "GRB7", "CENPF", "TYMS",
]


# --------------------------------------------------------------------------- TCGA API
def load_cbioportal(
    study_id: str = "brca_tcga_pan_can_atlas_2018",
    genes: list[str] | None = None,
    timeout: int = 60,
):
    """Fetch a TCGA cohort (survival + selected gene expression) from cBioPortal.

    Requires internet. Uses overall survival (OS_MONTHS / OS_STATUS) and mRNA
    expression z-scores for the requested genes.
    """
    import requests

    genes = genes or DEFAULT_GENES
    base = "https://www.cbioportal.org/api"
    sample_list_id = f"{study_id}_all"

    # 1. HUGO symbols -> Entrez ids
    r = requests.post(f"{base}/genes/fetch",
                      params={"geneIdType": "HUGO_GENE_SYMBOL"},
                      json=genes, timeout=timeout)
    r.raise_for_status()
    gene_map = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in r.json()}
    entrez = list(gene_map.values())
    entrez_to_sym = {v: k for k, v in gene_map.items()}

    # 2. choose an mRNA expression molecular profile
    r = requests.get(f"{base}/studies/{study_id}/molecular-profiles", timeout=timeout)
    r.raise_for_status()
    profiles = r.json()
    prof = (
        next((p for p in profiles if "mrna" in p["molecularProfileId"].lower()
              and "zscores" in p["molecularProfileId"].lower()), None)
        or next((p for p in profiles
                 if p.get("molecularAlterationType") == "MRNA_EXPRESSION"), None)
    )
    if prof is None:
        raise RuntimeError(f"No mRNA expression profile found for {study_id}")
    prof_id = prof["molecularProfileId"]

    # 3. expression matrix
    r = requests.post(f"{base}/molecular-profiles/{prof_id}/molecular-data/fetch",
                      params={"sampleListId": sample_list_id},
                      json={"entrezGeneIds": entrez, "sampleListId": sample_list_id},
                      timeout=timeout)
    r.raise_for_status()
    edf = pd.DataFrame(r.json())
    if edf.empty:
        raise RuntimeError(
            f"No expression returned for {study_id} / profile {prof_id}. "
            f"Check the study id and that the genes exist in this cohort.")
    edf["gene"] = edf["entrezGeneId"].map(entrez_to_sym)
    expr = edf.pivot_table(index="sampleId", columns="gene", values="value")

    # 4. survival clinical (patient level). Use the GET endpoint with an
    #    attribute filter, one attribute at a time, which needs no id list.
    frames = []
    for attr in ["OS_MONTHS", "OS_STATUS", "AGE"]:
        rr = requests.get(f"{base}/studies/{study_id}/clinical-data",
                          params={"clinicalDataType": "PATIENT",
                                  "attributeId": attr,
                                  "projection": "SUMMARY",
                                  "pageSize": 100000},
                          timeout=timeout)
        if rr.status_code == 200 and rr.json():
            frames.append(pd.DataFrame(rr.json())[
                ["patientId", "clinicalAttributeId", "value"]])
    if not frames:
        raise RuntimeError(f"No patient clinical data returned for {study_id}")
    cdf = pd.concat(frames, ignore_index=True)
    wide = cdf.pivot_table(index="patientId", columns="clinicalAttributeId",
                           values="value", aggfunc="first")

    if "OS_MONTHS" not in wide or "OS_STATUS" not in wide:
        raise RuntimeError(
            f"{study_id} does not expose OS_MONTHS / OS_STATUS. "
            f"Available: {list(wide.columns)}")
    wide["duration"] = pd.to_numeric(wide["OS_MONTHS"], errors="coerce")
    wide["event"] = (wide["OS_STATUS"].astype(str)
                     .str.startswith(("1", "DECEASED")).astype(int))
    if "AGE" in wide:
        wide["age"] = pd.to_numeric(wide["AGE"], errors="coerce")

    # map sample id -> patient id (TCGA sample = patientId + '-01' etc.)
    expr.index = expr.index.str.rsplit("-", n=1).str[0]
    keep = ["duration", "event"] + (["age"] if "age" in wide else [])
    clin = wide[keep]
    common = expr.index.intersection(clin.index)
    if len(common) == 0:
        raise RuntimeError("No overlap between expression samples and clinical "
                           "patients after id mapping.")
    return clin.loc[common].copy(), expr.loc[common].copy()


# ------------------------------------------------------------------------- local files
def load_local(expr_path: str, clinical_path: str,
               duration_col: str, event_col: str, sep: str = "\t"):
    """Read expression (samples x genes) and clinical matrices from disk.

    `clinical_path` must contain `duration_col` and `event_col`. Rows are
    aligned on the sample index (first column of each file).
    """
    expr = pd.read_csv(expr_path, sep=sep, index_col=0)
    if expr.shape[0] < expr.shape[1]:        # genes-in-rows -> transpose
        expr = expr.T
    clin_raw = pd.read_csv(clinical_path, sep=sep, index_col=0)
    clin = pd.DataFrame(index=clin_raw.index)
    clin["duration"] = pd.to_numeric(clin_raw[duration_col], errors="coerce")
    ev = clin_raw[event_col]
    ev_num = pd.to_numeric(ev, errors="coerce")
    if ev_num.notna().any():                      # already 0/1 numeric
        clin["event"] = ev_num
    else:                                         # strings like "1:DECEASED"
        clin["event"] = (ev.astype(str)
                         .str.startswith(("1", "DECEASED")).astype(float))
    clin = clin.dropna(subset=["duration", "event"])
    clin["event"] = clin["event"].astype(int)
    common = expr.index.intersection(clin.index)
    return clin.loc[common].copy(), expr.loc[common].copy()


# ---------------------------------------------------------------------------- fallback
def load_fallback():
    """Real breast-cancer gene-expression survival cohort (Desmedt 2007,
    GSE7390; 198 patients, distant-metastasis outcome), bundled with this repo
    as CSVs. Used offline / in CI and for the example figures. No compiled
    dependencies required."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ddir = os.path.join(root, "data")
    clin = pd.read_csv(os.path.join(ddir, "fallback_clinical.csv"), index_col=0)
    expr = pd.read_csv(os.path.join(ddir, "fallback_expr.csv.gz"), index_col=0)
    return clin, expr


# ----------------------------------------------------------------------------- dispatch
def load_data(source: str = "auto", **kwargs):
    """source in {'auto','tcga','local','fallback'}. 'auto' tries TCGA then
    falls back to the packaged cohort if offline."""
    if source in ("auto", "tcga"):
        try:
            clin, expr = load_cbioportal(**{k: v for k, v in kwargs.items()
                                            if k in ("study_id", "genes")})
            return clin, expr, "tcga"
        except Exception as e:
            if source == "tcga":
                raise
            print(f"[data] TCGA fetch failed ({type(e).__name__}); "
                  f"using packaged breast-cancer cohort.")
    if source == "local":
        clin, expr = load_local(**kwargs)
        return clin, expr, "local"
    clin, expr = load_fallback()
    return clin, expr, "fallback"
