"""
species_analysis.py

Pure-Python statistical engine for the Species Explorer mode of the TCGA
Microbiome Explorer webapp. Given a selected organism, computes on the fly:
  1. Pairwise microbial co-occurrence (Jaccard, PMI, hypergeometric OR/p/FDR)
     across Tumor WGS, Blood-normal WGS, Non-blood Tissue WGS, or All WGS.
  2. Donor-level cancer-type detection & Fisher exact enrichment across both
     Tumor WGS and Blood-normal WGS, plus paired Blood-vs-Tumor donor overlap.
  3. Tissue / sample-type detection breakdown (including paired Tumor vs
     Matched Solid Tissue Normal discordant McNemar test and Cancer x Sample
     Type matrix).
  4. Full-transcriptome host gene DE (stage-1 AUROC) + exact vectorized
     cross-species specificity percentiles across all ~21k named genes.
"""

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from analysis import benjamini_hochberg, load_xz_array

TCGA_PROJECT_NAMES: Dict[str, str] = {
    "BLCA": "Bladder Urothelial Carcinoma",
    "BRCA": "Breast invasive carcinoma",
    "CESC": "Cervical squamous cell carcinoma and endocervical adenocarcinoma",
    "COAD": "Colon adenocarcinoma",
    "DLBC": "Lymphoid Neoplasm Diffuse Large B-cell Lymphoma",
    "ESCA": "Esophageal carcinoma",
    "GBM": "Glioblastoma multiforme",
    "HNSC": "Head and Neck squamous cell carcinoma",
    "KICH": "Kidney Chromophobe",
    "KIRC": "Kidney renal clear cell carcinoma",
    "KIRP": "Kidney renal papillary cell carcinoma",
    "LAML": "Acute Myeloid Leukemia",
    "LGG": "Brain Lower Grade Glioma",
    "LIHC": "Liver hepatocellular carcinoma",
    "LUAD": "Lung adenocarcinoma",
    "LUSC": "Lung squamous cell carcinoma",
    "OV": "Ovarian serous cystadenocarcinoma",
    "PRAD": "Prostate adenocarcinoma",
    "READ": "Rectum adenocarcinoma",
    "SARC": "Sarcoma",
    "SKCM": "Skin Cutaneous Melanoma",
    "STAD": "Stomach adenocarcinoma",
    "THCA": "Thyroid carcinoma",
    "UCEC": "Uterine Corpus Endometrial Carcinoma",
    "UVM": "Uveal Melanoma",
}

SAMPLE_TYPE_LABELS: Dict[str, str] = {
    "primary_tumor": "Primary Tumor",
    "blood_derived_normal": "Blood Derived Normal",
    "solid_tissue_normal": "Solid Tissue Normal",
    "metastatic": "Metastatic",
    "primary_blood_derived_cancer_-_peripheral_blood": "Peripheral Blood Cancer (LAML)",
    "recurrent_tumor": "Recurrent Tumor",
}


def _build_compartment_donor_index(samples_df: pd.DataFrame, mask: np.ndarray) -> dict:
    """Precompute fast sample -> donor aggregation structures for a WGS compartment."""
    sub_idx = np.flatnonzero(mask)
    sub = samples_df.iloc[sub_idx]
    donor_proj = (
        sub[["donor_id", "project_id_short"]]
        .drop_duplicates(subset=["donor_id"], keep="first")
        .reset_index(drop=True)
    )
    donor_to_code = {d: i for i, d in enumerate(donor_proj["donor_id"])}
    codes = np.array([donor_to_code[d] for d in sub["donor_id"]], dtype=np.int32)
    return {
        "sample_idx": sub_idx,
        "donor_codes": codes,
        "donor_ids": donor_proj["donor_id"].to_numpy(),
        "projects": donor_proj["project_id_short"].to_numpy(),
        "donor_to_code": donor_to_code,
        "n_donors": len(donor_proj),
    }


def load_wgs_explorer_data(data_dir: str) -> dict:
    """Load packed WGS detection matrix (5,734 x 2,899) and sample/species metadata."""
    samples_df = pd.read_csv(
        os.path.join(data_dir, "wgs_samples.csv.gz"),
        dtype={"center": str},
    )
    species_df = pd.read_csv(
        os.path.join(data_dir, "wgs_species.csv.gz"),
        dtype={"tan_body_site": str},
    )
    if "tan_body_site" in species_df.columns:
        species_df["tan_body_site"] = species_df["tan_body_site"].fillna("").astype(str)
    else:
        species_df["tan_body_site"] = ""
    for bcol in ["is_czid_pathogen", "tan_human_associated", "tan_blood_culture", "in_tumor_matched", "in_blood_donor", "tm_flag_center_confounded", "bd_flag_center_confounded"]:
        if bcol in species_df.columns:
            species_df[bcol] = species_df[bcol].fillna(False).astype(bool)

    packed = load_xz_array(os.path.join(data_dir, "wgs_detect_bits.npy.xz"))
    n_sp = len(species_df)
    bin_mat = np.unpackbits(packed, axis=1)[:, :n_sp].astype(np.uint8)

    is_tumor = samples_df["is_tumor"].to_numpy(dtype=bool)
    is_blood = samples_df["is_blood_normal"].to_numpy(dtype=bool)
    is_solid = samples_df["is_solid_normal"].to_numpy(dtype=bool)

    tumor_comp = _build_compartment_donor_index(samples_df, is_tumor)
    blood_comp = _build_compartment_donor_index(samples_df, is_blood)
    solid_comp = _build_compartment_donor_index(samples_df, is_solid)

    # Paired blood-normal & tumor donors
    bt_shared = sorted(set(blood_comp["donor_to_code"]).intersection(tumor_comp["donor_to_code"]))
    bt_blood_idx = np.array([blood_comp["donor_to_code"][d] for d in bt_shared], dtype=np.int32)
    bt_tumor_idx = np.array([tumor_comp["donor_to_code"][d] for d in bt_shared], dtype=np.int32)
    bt_projects = np.array([tumor_comp["projects"][i] for i in bt_tumor_idx])

    # Paired tumor & solid-tissue-normal donors
    tn_shared = sorted(set(solid_comp["donor_to_code"]).intersection(tumor_comp["donor_to_code"]))
    tn_solid_idx = np.array([solid_comp["donor_to_code"][d] for d in tn_shared], dtype=np.int32)
    tn_tumor_idx = np.array([tumor_comp["donor_to_code"][d] for d in tn_shared], dtype=np.int32)
    tn_projects = np.array([tumor_comp["projects"][i] for i in tn_tumor_idx])

    # Per-sample-type donor indices
    st_comps = {}
    for st_name in samples_df["sample_type"].unique():
        st_comps[st_name] = _build_compartment_donor_index(
            samples_df, (samples_df["sample_type"] == st_name).to_numpy(dtype=bool)
        )

    sp_to_idx = {s: i for i, s in enumerate(species_df["species"])}

    return {
        "samples_df": samples_df,
        "species_df": species_df,
        "sp_to_idx": sp_to_idx,
        "bin_mat": bin_mat,
        "is_tumor": is_tumor,
        "is_blood": is_blood,
        "is_solid": is_solid,
        "tumor_comp": tumor_comp,
        "blood_comp": blood_comp,
        "solid_comp": solid_comp,
        "bt_blood_idx": bt_blood_idx,
        "bt_tumor_idx": bt_tumor_idx,
        "bt_projects": bt_projects,
        "tn_solid_idx": tn_solid_idx,
        "tn_tumor_idx": tn_tumor_idx,
        "tn_projects": tn_projects,
        "st_comps": st_comps,
    }


def _collapse_to_donors(col: np.ndarray, comp: dict) -> np.ndarray:
    out = np.zeros(comp["n_donors"], dtype=np.uint8)
    np.maximum.at(out, comp["donor_codes"], col[comp["sample_idx"]])
    return out


def compute_species_cooccurrence(
    wgs: dict,
    sp_idx: int,
    scope: str = "tumor",
    czid_only: bool = False,
    exclude_center: bool = False,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Compute exact pairwise microbial co-occurrence against all other species in
    the chosen WGS scope:
      - 'tumor'     : tumor WGS aliquots (is_tumor)
      - 'blood'     : blood-normal WGS aliquots (is_blood_normal)
      - 'non_blood' : all tissue WGS aliquots (tumor + solid normal)
      - 'all'       : all 5,734 TCGA WGS aliquots
    Returns (cooc_df, n_scope_samples, n_target_detected).
    """
    bin_mat = wgs["bin_mat"]
    sp_df = wgs["species_df"]

    if scope == "tumor":
        row_mask = wgs["is_tumor"]
    elif scope == "blood":
        row_mask = wgs["is_blood"]
    elif scope == "non_blood":
        row_mask = ~wgs["is_blood"]
    else:
        row_mask = np.ones(bin_mat.shape[0], dtype=bool)

    sub = bin_mat[row_mask, :]
    n_samples = int(sub.shape[0])
    y = sub[:, sp_idx].astype(np.int32)
    n_target = int(y.sum())
    if n_target == 0 or n_samples == 0:
        return pd.DataFrame(), n_samples, n_target

    # Vectorized co-occurrence counts and marginals
    cooccur = y @ sub.astype(np.int32)  # (n_sp,)
    present_other = sub.sum(axis=0, dtype=np.int32)

    keep = (np.arange(len(sp_df)) != sp_idx) & (cooccur > 0)
    if czid_only:
        keep &= sp_df["is_czid_pathogen"].to_numpy(dtype=bool)
    if exclude_center:
        flag_col = "bd_flag_center_confounded" if scope == "blood" else "tm_flag_center_confounded"
        keep &= ~sp_df[flag_col].to_numpy(dtype=bool)

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return pd.DataFrame(), n_samples, n_target

    c = cooccur[idx].astype(np.float64)
    p_oth = present_other[idx].astype(np.float64)
    p_tgt = float(n_target)
    union = p_tgt + p_oth - c
    jaccard = c / union
    pmi = np.log2((c / n_samples) / ((p_tgt / n_samples) * (p_oth / n_samples)))
    pct_of_target = 100.0 * c / p_tgt
    pct_of_other = 100.0 * c / p_oth

    # Exact one-sided hypergeometric enrichment p-value & 2x2 odds ratio
    pvals = stats.hypergeom.sf(cooccur[idx] - 1, n_samples, present_other[idx], n_target)
    fdr = benjamini_hochberg(pvals)

    a = c
    b = p_tgt - c
    c2 = p_oth - c
    d = float(n_samples) - union
    has_zero = (b <= 0) | (c2 <= 0) | (d <= 0)
    odds_ratio = np.where(
        has_zero,
        ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c2 + 0.5)),
        (a * d) / np.where(has_zero, 1.0, b * c2),
    )

    cv_col = "bd_center_cramers_v" if scope == "blood" else "tm_center_cramers_v"
    df = pd.DataFrame(
        {
            "species": sp_df["species"].to_numpy()[idx],
            "cooccur": cooccur[idx].astype(np.int64),
            "pct_of_target": np.round(pct_of_target, 1),
            "pct_of_other": np.round(pct_of_other, 1),
            "jaccard": jaccard,
            "pmi": pmi,
            "odds_ratio": odds_ratio,
            "p_value": pvals,
            "fdr": fdr,
            "present_other": present_other[idx].astype(np.int64),
            "union": union.astype(np.int64),
            "center_cramers_v": sp_df[cv_col].to_numpy()[idx],
            "is_czid_pathogen": sp_df["is_czid_pathogen"].to_numpy(dtype=bool)[idx],
            "tan_human_associated": sp_df["tan_human_associated"].to_numpy(dtype=bool)[idx],
            "tan_body_site": sp_df["tan_body_site"].to_numpy()[idx],
        }
    )
    df = df.sort_values(["jaccard", "cooccur"], ascending=[False, False]).reset_index(drop=True)
    return df, n_samples, n_target


def _cancer_enrichment_for_comp(donor_det: np.ndarray, donor_projects: np.ndarray) -> pd.DataFrame:
    """Donor-level per-cancer prevalence and one-sided Fisher exact enrichment."""
    tot_pos = int(donor_det.sum())
    tot_n = int(donor_det.size)
    tot_neg = tot_n - tot_pos
    rows = []
    for proj in sorted(pd.unique(donor_projects)):
        m = donor_projects == proj
        n_in = int(m.sum())
        pos_in = int(donor_det[m].sum())
        neg_in = n_in - pos_in
        pos_out = tot_pos - pos_in
        neg_out = tot_neg - neg_in
        pct = (100.0 * pos_in / n_in) if n_in > 0 else 0.0
        if tot_pos > 0 and tot_neg > 0 and n_in > 0 and (pos_out + neg_out) > 0:
            or_val, p_val = stats.fisher_exact([[pos_in, pos_out], [neg_in, neg_out]], alternative="greater")
        else:
            or_val, p_val = np.nan, 1.0
        rows.append(
            {
                "project_id_short": proj,
                "pos": pos_in,
                "n": n_in,
                "pct": round(pct, 2),
                "odds_ratio": float(or_val) if np.isfinite(or_val) else np.inf if or_val > 0 else np.nan,
                "p_value": float(p_val),
            }
        )
    df = pd.DataFrame(rows)
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy())
    return df


def compute_species_cancer_and_tissue(wgs: dict, sp_idx: int) -> dict:
    """
    Compute donor-level cancer detection & enrichment (Tumor WGS, Blood-normal
    WGS, Solid Tissue Normal WGS), paired Blood-vs-Tumor and Tumor-vs-Normal
    donor overlap, and tissue/sample-type breakdown.
    """
    col = wgs["bin_mat"][:, sp_idx]
    samples_df = wgs["samples_df"]

    tumor_det = _collapse_to_donors(col, wgs["tumor_comp"])
    blood_det = _collapse_to_donors(col, wgs["blood_comp"])
    solid_det = _collapse_to_donors(col, wgs["solid_comp"])

    t_enr = _cancer_enrichment_for_comp(tumor_det, wgs["tumor_comp"]["projects"]).rename(
        columns={
            "pos": "tumor_pos",
            "n": "tumor_n",
            "pct": "tumor_pct",
            "odds_ratio": "tumor_or",
            "p_value": "tumor_p",
            "fdr": "tumor_fdr",
        }
    )
    b_enr = _cancer_enrichment_for_comp(blood_det, wgs["blood_comp"]["projects"]).rename(
        columns={
            "pos": "blood_pos",
            "n": "blood_n",
            "pct": "blood_pct",
            "odds_ratio": "blood_or",
            "p_value": "blood_p",
            "fdr": "blood_fdr",
        }
    )
    s_enr = _cancer_enrichment_for_comp(solid_det, wgs["solid_comp"]["projects"])[
        ["project_id_short", "pos", "n", "pct"]
    ].rename(columns={"pos": "normal_pos", "n": "normal_n", "pct": "normal_pct"})

    # Paired blood-normal vs tumor donor overlap
    bt_b = blood_det[wgs["bt_blood_idx"]].astype(bool)
    bt_t = tumor_det[wgs["bt_tumor_idx"]].astype(bool)
    bt_proj = wgs["bt_projects"]
    bt_both = int(np.sum(bt_b & bt_t))
    bt_bonly = int(np.sum(bt_b & ~bt_t))
    bt_tonly = int(np.sum(~bt_b & bt_t))
    bt_neither = int(np.sum(~bt_b & ~bt_t))
    bt_n = len(bt_b)
    if (bt_both + bt_bonly) > 0 and (bt_both + bt_tonly) > 0:
        bt_or, bt_p = stats.fisher_exact([[bt_both, bt_bonly], [bt_tonly, bt_neither]], alternative="two-sided")
    else:
        bt_or, bt_p = np.nan, 1.0
    paired_bt_summary = {
        "n_paired": bt_n,
        "both_pos": bt_both,
        "blood_only": bt_bonly,
        "tumor_only": bt_tonly,
        "neither": bt_neither,
        "pct_both": 100.0 * bt_both / bt_n if bt_n else 0.0,
        "pct_blood": 100.0 * (bt_both + bt_bonly) / bt_n if bt_n else 0.0,
        "pct_tumor": 100.0 * (bt_both + bt_tonly) / bt_n if bt_n else 0.0,
        "odds_ratio": float(bt_or),
        "p_value": float(bt_p),
    }

    bt_rows = []
    for proj in sorted(pd.unique(bt_proj)):
        m = bt_proj == proj
        b_m = bt_b[m]
        t_m = bt_t[m]
        n_p = int(m.sum())
        bp = int(np.sum(b_m & t_m))
        bt_rows.append(
            {
                "project_id_short": proj,
                "paired_n": n_p,
                "both_pos": bp,
                "blood_only": int(np.sum(b_m & ~t_m)),
                "tumor_only": int(np.sum(~b_m & t_m)),
                "neither": int(np.sum(~b_m & ~t_m)),
                "both_pct": round(100.0 * bp / n_p, 2) if n_p else 0.0,
            }
        )
    bt_df = pd.DataFrame(bt_rows)

    cancer_df = (
        t_enr.merge(b_enr, on="project_id_short", how="outer")
        .merge(s_enr, on="project_id_short", how="left")
        .merge(bt_df, on="project_id_short", how="left")
    )
    cancer_df["cancer_type"] = cancer_df["project_id_short"].map(TCGA_PROJECT_NAMES).fillna("")
    for c_int in ["tumor_pos", "tumor_n", "blood_pos", "blood_n", "normal_pos", "normal_n", "paired_n", "both_pos", "blood_only", "tumor_only", "neither"]:
        if c_int in cancer_df.columns:
            cancer_df[c_int] = cancer_df[c_int].fillna(0).astype(int)
    cancer_df = cancer_df.sort_values(["tumor_pct", "blood_pct"], ascending=[False, False]).reset_index(drop=True)

    # Paired Tumor vs Matched Solid Tissue Normal
    tn_s = solid_det[wgs["tn_solid_idx"]].astype(bool)
    tn_t = tumor_det[wgs["tn_tumor_idx"]].astype(bool)
    tn_both = int(np.sum(tn_t & tn_s))
    tn_tonly = int(np.sum(tn_t & ~tn_s))
    tn_nonly = int(np.sum(~tn_t & tn_s))
    tn_neither = int(np.sum(~tn_t & ~tn_s))
    tn_n = len(tn_t)
    n_disc = tn_tonly + tn_nonly
    if n_disc > 0:
        mcnemar_p = float(stats.binomtest(tn_tonly, n_disc, 0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0
    paired_tn_summary = {
        "n_paired": tn_n,
        "both_pos": tn_both,
        "tumor_only": tn_tonly,
        "normal_only": tn_nonly,
        "neither": tn_neither,
        "pct_tumor": 100.0 * (tn_both + tn_tonly) / tn_n if tn_n else 0.0,
        "pct_normal": 100.0 * (tn_both + tn_nonly) / tn_n if tn_n else 0.0,
        "mcnemar_p": mcnemar_p,
    }

    # Tissue / Sample-type summary (all 5,734 WGS aliquots + donor-level)
    st_rows = []
    for st_raw, comp in wgs["st_comps"].items():
        s_idx = comp["sample_idx"]
        n_s = int(s_idx.size)
        det_s = int(col[s_idx].sum())
        d_det = _collapse_to_donors(col, comp)
        n_d = int(d_det.size)
        det_d = int(d_det.sum())
        st_rows.append(
            {
                "sample_type_raw": st_raw,
                "sample_type": SAMPLE_TYPE_LABELS.get(st_raw, st_raw),
                "n_samples": n_s,
                "sample_detections": det_s,
                "sample_pct": round(100.0 * det_s / n_s, 2) if n_s else 0.0,
                "n_donors": n_d,
                "donor_detections": det_d,
                "donor_pct": round(100.0 * det_d / n_d, 2) if n_d else 0.0,
            }
        )
    sample_type_df = pd.DataFrame(st_rows).sort_values("donor_pct", ascending=False).reset_index(drop=True)

    # Full Cancer x Sample Type breakdown (like red_complex_TCGA.csv)
    tmp = samples_df[["project_id_short", "sample_type"]].copy()
    tmp["detected"] = col.astype(np.int32)
    cxs = (
        tmp.groupby(["project_id_short", "sample_type"], as_index=False)
        .agg(n_samples=("detected", "count"), detections=("detected", "sum"))
    )
    cxs["pct_detected"] = (100.0 * cxs["detections"] / cxs["n_samples"]).round(2)
    cxs["cancer_type"] = cxs["project_id_short"].map(TCGA_PROJECT_NAMES).fillna("")
    cxs["sample_type_label"] = cxs["sample_type"].map(SAMPLE_TYPE_LABELS).fillna(cxs["sample_type"])
    cxs = cxs.sort_values(["pct_detected", "detections"], ascending=[False, False]).reset_index(drop=True)

    return {
        "cancer_df": cancer_df,
        "paired_bt_summary": paired_bt_summary,
        "paired_tn_summary": paired_tn_summary,
        "sample_type_df": sample_type_df,
        "cancer_x_sampletype_df": cxs,
        "tumor_donors_pos": int(tumor_det.sum()),
        "tumor_donors_total": int(tumor_det.size),
        "blood_donors_pos": int(blood_det.sum()),
        "blood_donors_total": int(blood_det.size),
        "solid_donors_pos": int(solid_det.sum()),
        "solid_donors_total": int(solid_det.size),
    }


def compute_species_gene_profile(
    auc_u8: np.ndarray,
    meta: dict,
    sp_idx: int,
    ref_species_mask: np.ndarray,
    score_type: str = "strat",
    min_gene_strata: int = 1,
    chunk_size: int = 4096,
) -> pd.DataFrame:
    """
    For one selected organism, compute ALL valid named host genes with:
      - Stage-1 DE effect (gene_auroc: >0.5 upregulated, <0.5 downregulated)
      - Exact vectorized cross-species specificity percentiles (0..100%) across
        all reference organisms (up, down, two-sided abs, and directional).
    Processes in gene column chunks to keep peak RAM < 10 MB.
    """
    genes_df = meta["genes_df"]
    lut = meta["lut"]
    bins = int(meta["arcsinh_bins"])
    half_bin = bins // 2
    n_strata_mat = meta["n_strata"] if score_type == "strat" else None

    row_u8 = auc_u8[sp_idx, :]
    valid_gene = row_u8 <= bins
    if n_strata_mat is not None and min_gene_strata > 1:
        valid_gene &= n_strata_mat[sp_idx, :] >= min_gene_strata

    g_indices = np.flatnonzero(valid_gene)
    if g_indices.size == 0:
        return pd.DataFrame()

    # Always include sp_idx in the reference comparison pool so percentiles are bounded in [0, 100]
    eval_mask = np.asarray(ref_species_mask, dtype=bool).copy()
    eval_mask[sp_idx] = True
    ref_rows = np.flatnonzero(eval_mask)

    n_g = g_indices.size
    spec_up = np.full(n_g, np.nan, dtype=np.float32)
    spec_dn = np.full(n_g, np.nan, dtype=np.float32)
    spec_ab = np.full(n_g, np.nan, dtype=np.float32)
    n_ref_valid = np.zeros(n_g, dtype=np.int32)

    for start in range(0, n_g, chunk_size):
        end = min(start + chunk_size, n_g)
        cols = g_indices[start:end]
        sub_m = auc_u8[np.ix_(ref_rows, cols)]  # (R, C) uint8
        v = row_u8[cols]  # (C,) uint8

        ok_m = sub_m <= bins
        nv = ok_m.sum(axis=0).astype(np.int32)
        n_ref_valid[start:end] = nv

        denom = np.where(nv > 1, (nv - 1).astype(np.float64), np.nan)
        n_less = (ok_m & (sub_m < v[None, :])).sum(axis=0, dtype=np.float64)
        n_eq = (ok_m & (sub_m == v[None, :])).sum(axis=0, dtype=np.float64)
        n_greater = nv.astype(np.float64) - n_less - n_eq

        r_up = n_less + 0.5 * (n_eq + 1.0)
        r_dn = n_greater + 0.5 * (n_eq + 1.0)
        spec_up[start:end] = (100.0 * (r_up - 1.0) / denom).astype(np.float32)
        spec_dn[start:end] = (100.0 * (r_dn - 1.0) / denom).astype(np.float32)

        # Two-sided |AUROC - 0.5| specificity (symmetric around half_bin)
        m_abs = np.abs(sub_m.astype(np.int16) - half_bin)
        v_abs = np.abs(v.astype(np.int16) - half_bin)
        n_less_ab = (ok_m & (m_abs < v_abs[None, :])).sum(axis=0, dtype=np.float64)
        n_eq_ab = (ok_m & (m_abs == v_abs[None, :])).sum(axis=0, dtype=np.float64)
        r_ab = n_less_ab + 0.5 * (n_eq_ab + 1.0)
        spec_ab[start:end] = (100.0 * (r_ab - 1.0) / denom).astype(np.float32)

    gene_auroc = lut[row_u8[g_indices]].astype(np.float64)
    abs_dev = np.abs(gene_auroc - 0.5)
    spec_dir = np.where(gene_auroc >= 0.5, spec_up, spec_dn)

    df = pd.DataFrame(
        {
            "SYMBOL": genes_df["SYMBOL"].to_numpy()[g_indices],
            "gene_id": genes_df["gene_id"].to_numpy()[g_indices],
            "GENETYPE": genes_df["GENETYPE"].to_numpy()[g_indices],
            "gene_auroc": gene_auroc,
            "abs_auc_dev": abs_dev,
            "spec_pct_up": np.round(spec_up, 2),
            "spec_pct_down": np.round(spec_dn, 2),
            "spec_pct_abs": np.round(spec_ab, 2),
            "spec_pct_dir": np.round(spec_dir, 2),
            "n_projects": n_strata_mat[sp_idx, g_indices].astype(np.int32) if n_strata_mat is not None else np.nan,
            "n_ref_organisms": n_ref_valid,
        }
    )
    df = df.sort_values(["gene_auroc", "spec_pct_up"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "rank_up", np.arange(1, len(df) + 1, dtype=np.int32))
    return df
