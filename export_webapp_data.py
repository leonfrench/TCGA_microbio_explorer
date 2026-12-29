#!/usr/bin/env python3
"""
export_webapp_data.py

Converts the full refactored Colab outputs (`refactor/outputs/<cohort>/`) into
compact, GitHub-friendly files under `refactor/webapp/data/` (every file well
under GitHub's 50 MB warning and 100 MB hard limit).

Also annotates `{cohort}_species.csv.gz` with curated pathogen and human
microbiome markers from:
  - cz_ID_pathogen_list.txt (CZ ID known human pathogens)
  - blood_TCGA_CZID_and_Tan_stats.csv (Tan et al. human-associated & blood culture flags)
  - 41564_2023_1350_MOESM2_ESM (1).xlsx (Tan et al. 2023 Tables S2 & S7 body sites)
"""

import argparse
import io
import json
import lzma
import os
import time
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

ARCSINH_SCALE = 0.08
ARCSINH_BINS = 120  # even so bin 60 maps to exact AUROC = 0.5
ARCSINH_MAX = float(np.arcsinh(0.5 / ARCSINH_SCALE))  # arcsinh(6.25) ~= 2.5320


def encode_auroc_arcsinh_u8(auc: np.ndarray) -> np.ndarray:
    """Encode AUROC in [0, 1] -> uint8 in [0, ARCSINH_BINS] (255 = NaN) via arcsinh."""
    out = np.full(auc.shape, 255, dtype=np.uint8)
    ok = np.isfinite(auc)
    y = np.arcsinh((np.clip(auc[ok], 0.0, 1.0) - 0.5) / ARCSINH_SCALE)
    norm = (y + ARCSINH_MAX) / (2.0 * ARCSINH_MAX)  # [0, 1]
    out[ok] = np.rint(np.clip(norm, 0.0, 1.0) * float(ARCSINH_BINS)).astype(np.uint8)
    return out


def decode_auroc_arcsinh_u8(u8: np.ndarray) -> np.ndarray:
    """Invert arcsinh uint8 encoding back to float32 AUROC in [0, 1]."""
    out = np.full(u8.shape, np.nan, dtype=np.float32)
    ok = u8 != 255
    norm = u8[ok].astype(np.float32) / float(ARCSINH_BINS)
    y = norm * (2.0 * ARCSINH_MAX) - ARCSINH_MAX
    out[ok] = np.clip(0.5 + ARCSINH_SCALE * np.sinh(y), 0.0, 1.0)
    return out


def save_xz_array(path: str, arr: np.ndarray):
    """Save a NumPy array inside a compact LZMA-compressed .npy.xz file."""
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    with lzma.open(path, "wb", preset=6) as fh:
        fh.write(buf.getvalue())


def _read_xlsx_sheet_stdlib(path: str, sheet_num: int) -> pd.DataFrame:
    """Read an xlsx worksheet using only Python stdlib (no openpyxl required)."""
    with zipfile.ZipFile(path) as zf:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        shared = ["".join(si.itertext()) for si in ss_root.findall("m:si", ns)]
        sh = ET.fromstring(zf.read(f"xl/worksheets/sheet{sheet_num}.xml"))
        rows = []
        for r in sh.findall(".//m:row", ns):
            row_map = {}
            for c in r.findall("m:c", ns):
                col = "".join(ch for ch in c.attrib.get("r", "") if ch.isalpha())
                v = c.find("m:v", ns)
                if v is not None:
                    row_map[col] = shared[int(v.text)] if c.attrib.get("t") == "s" else v.text
            rows.append(row_map)
    cols = rows[0]
    return pd.DataFrame([{cols[k]: v for k, v in r.items() if k in cols} for r in rows[1:]])


def load_reference_markers(project_root: str) -> dict:
    """Load species-level markers from CZ ID, blood_TCGA_CZID_and_Tan_stats, and Tan et al. xlsx."""
    cz_path = os.path.join(project_root, "cz_ID_pathogen_list.txt")
    bt_path = os.path.join(project_root, "blood_TCGA_CZID_and_Tan_stats.csv")
    tan_xlsx = os.path.join(project_root, "41564_2023_1350_MOESM2_ESM (1).xlsx")

    cz_set = set()
    if os.path.exists(cz_path):
        with open(cz_path, "r") as fh:
            cz_set = {ln.strip().lower() for ln in fh if ln.strip()} - {"species"}

    tan_human = set()
    tan_blood_cult = set()
    if os.path.exists(bt_path):
        bt = pd.read_csv(bt_path)
        bt["sp_low"] = bt["species"].astype(str).str.strip().str.lower()
        tan_human = set(bt.loc[bt["Tan_et_al_Human_associated"] == True, "sp_low"])
        tan_blood_cult = set(bt.loc[bt["Tan_et_al_blood_culture_detection"] == True, "sp_low"])

    body_sites_map = {}
    if os.path.exists(tan_xlsx):
        s2 = _read_xlsx_sheet_stdlib(tan_xlsx, 2)
        s7 = _read_xlsx_sheet_stdlib(tan_xlsx, 7)
        for df_s, col_site in [(s2, "Assigned body site"), (s7, "Body Site")]:
            for _, r in df_s.dropna(subset=["Species", col_site]).iterrows():
                sp_k = str(r["Species"]).strip().lower()
                site = str(r[col_site]).strip()
                if site:
                    body_sites_map.setdefault(sp_k, set()).add(site)

    body_sites_str = {k: ", ".join(sorted(v)) for k, v in body_sites_map.items()}
    return {
        "cz_set": cz_set,
        "tan_human": tan_human,
        "tan_blood_cult": tan_blood_cult,
        "body_sites": body_sites_str,
    }


def annotate_species_df(sp_df: pd.DataFrame, markers: dict) -> pd.DataFrame:
    out = sp_df.copy()
    sp_low = out["species"].astype(str).str.strip().str.lower()
    out["is_czid_pathogen"] = sp_low.isin(markers["cz_set"])
    out["tan_human_associated"] = sp_low.isin(markers["tan_human"])
    out["tan_blood_culture"] = sp_low.isin(markers["tan_blood_cult"])
    out["tan_body_site"] = sp_low.map(markers["body_sites"]).fillna("")
    return out


def export_cohort(cohort: str, outputs_root: str, webapp_data_dir: str, markers: dict, species_only: bool = False):
    t0 = time.time()
    src_dir = os.path.join(outputs_root, cohort)
    os.makedirs(webapp_data_dir, exist_ok=True)

    species_df = pd.read_csv(os.path.join(src_dir, "species_qc.csv"), dtype={"top_center": str})
    sp_cols = [
        "species", "n_samples", "n_detected", "detection_rate",
        "n_projects_detected", "top_project", "top_project_share", "project_cramers_v",
        "top_center", "top_center_share", "center_cramers_v", "flag_center_confounded",
        "n_eligible_projects", "n_eligible_proj_center_strata",
    ]
    sp_out = species_df[sp_cols].copy()
    for c in ["detection_rate", "top_project_share", "project_cramers_v", "top_center_share", "center_cramers_v"]:
        sp_out[c] = sp_out[c].round(4)
    sp_out = annotate_species_df(sp_out, markers)
    sp_path = os.path.join(webapp_data_dir, f"{cohort}_species.csv.gz")
    sp_out.to_csv(sp_path, index=False, compression="gzip")

    if species_only:
        print(
            f"[{cohort}] updated {os.path.basename(sp_path)} ({os.path.getsize(sp_path)/1e3:.1f} KB) | "
            f"CZ_ID={int(sp_out['is_czid_pathogen'].sum())}, "
            f"TanHuman={int(sp_out['tan_human_associated'].sum())}, "
            f"TanBloodCult={int(sp_out['tan_blood_culture'].sum())}, "
            f"TanBodySite={int((sp_out['tan_body_site'] != '').sum())}"
        )
        return

    genes_df = pd.read_csv(os.path.join(src_dir, "genes_used.csv"))
    npz = np.load(os.path.join(src_dir, "auroc_and_specificity_matrices.npz"), allow_pickle=False)

    # Deduplicate to 1 representative Ensembl gene per unique non-NA SYMBOL
    genes_df["_orig_idx"] = np.arange(len(genes_df))
    named = (
        genes_df[genes_df["SYMBOL"].notna() & (genes_df["SYMBOL"].astype(str).str.strip() != "")]
        .sort_values(["n_tpm_ge1", "median_log2_tpm"], ascending=[False, False])
        .drop_duplicates(subset=["SYMBOL"], keep="first")
        .sort_values("_orig_idx")
        .reset_index(drop=True)
    )
    keep_g = named["_orig_idx"].to_numpy(dtype=np.int64)
    named_out = named[["gene_id", "SYMBOL", "GENETYPE", "n_tpm_ge1", "frac_tpm_ge1"]].copy()
    named_out["frac_tpm_ge1"] = named_out["frac_tpm_ge1"].round(4)
    named_out.to_csv(os.path.join(webapp_data_dir, f"{cohort}_genes.csv.gz"), index=False, compression="gzip")

    def dec_u16(arr):
        sub = arr[:, keep_g]
        out = sub.astype(np.float32) / 10000.0
        out[sub == 65535] = np.nan
        return out

    pan_auc = dec_u16(npz["pan_auroc_u16"])
    strat_auc = dec_u16(npz["strat_proj_auroc_u16"])
    strat_n = npz["strat_proj_n_strata"][:, keep_g].astype(np.uint8)
    npz.close()

    pan_u8 = encode_auroc_arcsinh_u8(pan_auc)
    strat_u8 = encode_auroc_arcsinh_u8(strat_auc)

    pan_path = os.path.join(webapp_data_dir, f"{cohort}_pan_auroc.npy.xz")
    strat_path = os.path.join(webapp_data_dir, f"{cohort}_strat_auroc.npy.xz")
    nstrata_path = os.path.join(webapp_data_dir, f"{cohort}_strat_n_strata.npy.xz")

    save_xz_array(pan_path, pan_u8)
    save_xz_array(strat_path, strat_u8)
    save_xz_array(nstrata_path, strat_n)

    dec_pan = decode_auroc_arcsinh_u8(pan_u8)
    dec_st = decode_auroc_arcsinh_u8(strat_u8)
    mae_pan = float(np.nanmean(np.abs(dec_pan - pan_auc)))
    mae_st = float(np.nanmean(np.abs(dec_st - strat_auc)))
    max_st = float(np.nanmax(np.abs(dec_st - strat_auc)))

    print(f"[{cohort}] {pan_auc.shape[0]} species x {pan_auc.shape[1]} unique named genes ({time.time() - t0:.1f}s)")
    print(f"  Quantization MAE: pan={mae_pan:.5f}, strat={mae_st:.5f} (max={max_st:.5f})")
    for p in [
        os.path.join(webapp_data_dir, f"{cohort}_genes.csv.gz"),
        sp_path,
        nstrata_path,
        pan_path,
        strat_path,
    ]:
        print(f"  {os.path.getsize(p)/1e6:6.2f} MB  {os.path.basename(p)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/Users/leon/projects/TCGA")
    parser.add_argument("--outputs-root", default="/Users/leon/projects/TCGA/refactor/outputs")
    parser.add_argument("--webapp-data-dir", default="/Users/leon/projects/TCGA/refactor/webapp/data")
    parser.add_argument("--species-only", action="store_true", help="Only regenerate annotated species metadata CSVs.")
    args = parser.parse_args()

    os.makedirs(args.webapp_data_dir, exist_ok=True)
    if not args.species_only:
        with open(os.path.join(args.webapp_data_dir, "encoding_config.json"), "w") as fh:
            json.dump(
                {
                    "encoding": "arcsinh_u8",
                    "arcsinh_scale": ARCSINH_SCALE,
                    "arcsinh_bins": ARCSINH_BINS,
                    "nan_code": 255,
                },
                fh,
                indent=2,
            )

    markers = load_reference_markers(args.project_root)
    for cohort in ["tumor_matched", "blood_donor"]:
        export_cohort(cohort, args.outputs_root, args.webapp_data_dir, markers, species_only=args.species_only)


if __name__ == "__main__":
    main()
