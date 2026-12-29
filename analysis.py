"""
analysis.py

Pure-Python statistical engine for the TCGA Microbiome Gene-List Enrichment
Streamlit webapp. Operates directly on compact arcsinh-quantized uint8 AUROC
matrices (1 byte/entry) with exact O(N) bincount Mann-Whitney gene-set AUROC
enrichment and tidy heatmap extraction.
"""

import io
import json
import lzma
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_ARCSINH_SCALE = 0.08
DEFAULT_ARCSINH_BINS = 120
NAN_CODE = 255

DEFAULT_PG_GENES = (
    "PAEP, KLC3, DEFB103B, CXCL8, IL24, CXCR1, S100A12, CBARP, "
    "TREM1, CXCL5, IL1B, UPP1, HEPHL1, PI3, MMP1, MMP3"
)


def load_encoding_config(data_dir: str) -> dict:
    cfg_path = os.path.join(data_dir, "encoding_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as fh:
            return json.load(fh)
    return {
        "encoding": "arcsinh_u8",
        "arcsinh_scale": DEFAULT_ARCSINH_SCALE,
        "arcsinh_bins": DEFAULT_ARCSINH_BINS,
        "nan_code": NAN_CODE,
    }


def build_arcsinh_lut(scale: float, bins: int) -> np.ndarray:
    """Build 256-entry float32 lookup table mapping uint8 code -> score in [0, 1]."""
    lut = np.full(256, np.nan, dtype=np.float32)
    arcsinh_max = float(np.arcsinh(0.5 / scale))
    codes = np.arange(bins + 1, dtype=np.float64)
    norm = codes / float(bins)
    y = norm * (2.0 * arcsinh_max) - arcsinh_max
    vals = np.clip(0.5 + scale * np.sinh(y), 0.0, 1.0)
    if bins % 2 == 0:
        vals[bins // 2] = 0.5
    lut[: bins + 1] = vals.astype(np.float32)
    return lut


def load_xz_array(path: str) -> np.ndarray:
    with lzma.open(path, "rb") as fh:
        raw = fh.read()
    return np.load(io.BytesIO(raw), allow_pickle=False)


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    m = int(np.sum(valid))
    if m == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj = ranked * (m / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = adj
    out[valid] = res
    return out


def load_cohort_metadata(data_dir: str, cohort: str) -> dict:
    """Load species QC, gene catalog, n_strata, and arcsinh decoding LUT."""
    enc = load_encoding_config(data_dir)
    bins = int(enc["arcsinh_bins"])
    scale = float(enc["arcsinh_scale"])
    lut = build_arcsinh_lut(scale=scale, bins=bins)

    genes_df = pd.read_csv(os.path.join(data_dir, f"{cohort}_genes.csv.gz"))
    species_df = pd.read_csv(
        os.path.join(data_dir, f"{cohort}_species.csv.gz"),
        dtype={"top_center": str, "tan_body_site": str},
    )
    if "tan_body_site" in species_df.columns:
        species_df["tan_body_site"] = species_df["tan_body_site"].fillna("")
    else:
        species_df["tan_body_site"] = ""
    for bcol in ["is_czid_pathogen", "tan_human_associated", "tan_blood_culture"]:
        if bcol in species_df.columns:
            species_df[bcol] = species_df[bcol].fillna(False).astype(bool)
        else:
            species_df[bcol] = False
    n_strata = load_xz_array(os.path.join(data_dir, f"{cohort}_strat_n_strata.npy.xz"))

    sym_to_idx: Dict[str, int] = {}
    ens_to_idx: Dict[str, int] = {}
    for idx, row in genes_df.iterrows():
        sym = str(row["SYMBOL"]).strip().upper()
        gid = str(row["gene_id"]).strip().upper()
        sym_to_idx[sym] = idx
        ens_to_idx[gid] = idx
        ens_to_idx[gid.split(".")[0]] = idx

    return {
        "cohort": cohort,
        "genes_df": genes_df,
        "species_df": species_df,
        "n_strata": n_strata,
        "sym_to_idx": sym_to_idx,
        "ens_to_idx": ens_to_idx,
        "arcsinh_scale": scale,
        "arcsinh_bins": bins,
        "lut": lut,
    }


def load_cohort_auroc_u8(data_dir: str, cohort: str, score_type: str) -> np.ndarray:
    """Load compact uint8 (n_species x n_genes) arcsinh-encoded matrix."""
    assert score_type in ("strat", "pan")
    return load_xz_array(os.path.join(data_dir, f"{cohort}_{score_type}_auroc.npy.xz"))


def parse_gene_list(raw_text: str, meta: dict) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Parse user-provided gene list (newline/comma/space/tab/semicolon separated).
    Matches HGNC SYMBOL (case-insensitive) or Ensembl ID (versioned or unversioned).
    Returns (unique_gene_indices, matched_symbols, unmatched_tokens).
    """
    tokens = [t.strip().strip("\"'") for t in re.split(r"[\s,;]+", raw_text.strip()) if t.strip()]
    seen_idx = set()
    matched_idx: List[int] = []
    matched_syms: List[str] = []
    unmatched: List[str] = []
    seen_unmatched = set()

    sym_to_idx = meta["sym_to_idx"]
    ens_to_idx = meta["ens_to_idx"]
    genes_df = meta["genes_df"]

    for tok in tokens:
        key = tok.upper()
        gi = sym_to_idx.get(key)
        if gi is None:
            gi = ens_to_idx.get(key)
        if gi is None:
            gi = ens_to_idx.get(key.split(".")[0])
        if gi is not None:
            if gi not in seen_idx:
                seen_idx.add(gi)
                matched_idx.append(gi)
                matched_syms.append(str(genes_df.at[gi, "SYMBOL"]))
        else:
            if tok not in seen_unmatched:
                seen_unmatched.add(tok)
                unmatched.append(tok)

    return np.array(matched_idx, dtype=np.int64), matched_syms, unmatched


def run_auroc_enrichment(
    auc_u8: np.ndarray,
    meta: dict,
    query_idx: np.ndarray,
    sp_mask: np.ndarray,
    gene_universe_mask: np.ndarray,
    score_type: str = "strat",
    min_gene_strata: int = 1,
) -> pd.DataFrame:
    """
    Gene-set enrichment via exact tie-adjusted Mann-Whitney AUROC across all
    eligible organisms, sorted by highest AUROC first.
    Uses O(N) uint8 bincount ranking (mathematically identical to average-tie
    rankdata on the strictly-monotonic per-organism gene ranking).
    """
    species_df = meta["species_df"]
    bins = int(meta["arcsinh_bins"])
    n_bins = bins + 1
    n_strata_mat = meta["n_strata"] if score_type == "strat" else None

    q_in_univ = query_idx[gene_universe_mask[query_idx]]
    if q_in_univ.size == 0:
        return pd.DataFrame()

    all_univ = bool(np.all(gene_universe_mask))
    univ_cols = None if all_univ else np.flatnonzero(gene_universe_mask)

    sp_indices = np.flatnonzero(sp_mask)
    rows = []

    for si in sp_indices:
        row_u8 = auc_u8[si, :] if all_univ else auc_u8[si, univ_cols]
        q_u8_raw = auc_u8[si, q_in_univ]

        if n_strata_mat is not None and min_gene_strata > 1:
            ns_row = n_strata_mat[si, :] if all_univ else n_strata_mat[si, univ_cols]
            valid = (row_u8 <= bins) & (ns_row >= min_gene_strata)
            q_valid = (q_u8_raw <= bins) & (n_strata_mat[si, q_in_univ] >= min_gene_strata)
        else:
            valid = row_u8 <= bins
            q_valid = q_u8_raw <= bins

        valid_u8 = row_u8[valid]
        n_tot = int(valid_u8.size)
        n_q = int(np.sum(q_valid))
        n_bg = n_tot - n_q
        if n_q < 1 or n_bg < 10:
            continue

        cnt = np.bincount(valid_u8, minlength=n_bins).astype(np.float64)
        cum_before = np.cumsum(cnt) - cnt
        bin_rank = cum_before + 0.5 * (cnt + 1.0)

        q_u8 = q_u8_raw[q_valid]
        q_cnt = np.bincount(q_u8, minlength=n_bins).astype(np.float64)
        r_sum = float(np.dot(q_cnt, bin_rank))
        gs_auc = (r_sum / n_q - (n_q + 1.0) / 2.0) / n_bg

        tied = cnt[cnt > 1.0]
        if tied.size > 0:
            tc = float(np.sum(tied * (tied * tied - 1.0)) / (float(n_tot) * float(n_tot - 1)))
        else:
            tc = 0.0
        var_u = ((n_tot + 1.0) - tc) / (12.0 * n_q * n_bg)
        z = (gs_auc - 0.5) / np.sqrt(var_u) if var_u > 0 else 0.0
        pval = float(2.0 * stats.norm.sf(abs(z)))

        sp_row = species_df.iloc[si]
        rows.append(
            {
                "species_idx": int(si),
                "species": str(sp_row["species"]),
                "geneset_auroc": float(gs_auc),
                "p_value": pval,
                "n_query_tested": n_q,
                "n_bg_genes": n_bg,
                "n_detected": int(sp_row["n_detected"]),
                "detection_rate": float(sp_row["detection_rate"]),
                "n_eligible_projects": int(sp_row["n_eligible_projects"]),
                "top_project": str(sp_row["top_project"]),
                "center_cramers_v": float(sp_row["center_cramers_v"]),
                "is_czid_pathogen": bool(sp_row["is_czid_pathogen"]),
                "tan_human_associated": bool(sp_row["tan_human_associated"]),
                "tan_blood_culture": bool(sp_row["tan_blood_culture"]),
                "tan_body_site": str(sp_row["tan_body_site"]),
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy())
    df = df.sort_values(["geneset_auroc", "p_value"], ascending=[False, True]).reset_index(drop=True)
    return df


def build_heatmap_df(
    auc_u8: np.ndarray,
    meta: dict,
    sp_indices: List[int],
    query_idx: np.ndarray,
    max_genes: int = 40,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build tidy (species, SYMBOL, gene_score) table for top enriched organisms x
    query genes, returning (df, ordered_gene_symbols) with genes ordered from
    highest to lowest mean score across the shown organisms.
    """
    species_df = meta["species_df"]
    genes_df = meta["genes_df"]
    lut = meta["lut"]
    q_use = query_idx[:max_genes]
    if len(sp_indices) == 0 or len(q_use) == 0:
        return pd.DataFrame(), []

    sub = lut[auc_u8[np.ix_(sp_indices, q_use)]]
    with np.errstate(all="ignore"):
        col_means = np.nanmean(sub, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, -1.0)
    g_order = np.argsort(-col_means, kind="mergesort")
    q_ordered = q_use[g_order]
    gene_order_syms = [str(genes_df.at[gi, "SYMBOL"]) for gi in q_ordered]

    rows = []
    for si in sp_indices:
        sp = str(species_df.at[si, "species"])
        for gi in q_ordered:
            val = float(lut[auc_u8[si, gi]])
            if np.isfinite(val):
                rows.append(
                    {
                        "species": sp,
                        "SYMBOL": str(genes_df.at[gi, "SYMBOL"]),
                        "gene_score": val,
                    }
                )
    return pd.DataFrame(rows), gene_order_syms
