#!/usr/bin/env python3
"""
export_species_explorer_data.py

Streams TableS4_Kraken-TCGA-WGS-5734-Samples-11388-Species.Microbial2023_noEuk.CountsPerM.xlsx
directly from zip XML (pure Python stdlib, <50 MB RAM, ~15s) to export compact,
GitHub-friendly WGS detection files (~1 MB total) for the Species Explorer mode:

  - refactor/webapp/data/wgs_samples.csv.gz      (5,734 WGS samples metadata)
  - refactor/webapp/data/wgs_species.csv.gz      (2,899 union webapp species + markers + median CPMs)
  - refactor/webapp/data/wgs_detect_bits.npy.xz  (5,734 x 2,899 binary detection matrix, bit-packed)
"""

import argparse
import io
import lzma
import os
import re
import time
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from export_webapp_data import annotate_species_df, load_reference_markers

HOPKINS_RE = re.compile(rb'<c r="A\d+"[^>]*><is><t>([^<]+)</t></is></c>')
NONZERO_RE = re.compile(rb'<c r="([A-Z]+)\d+"[^>]*><v>(?!0</v>)([^<]+)</v>')


def save_xz_array(path: str, arr: np.ndarray):
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    with lzma.open(path, "wb", preset=6) as fh:
        fh.write(buf.getvalue())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="/Users/leon/projects/TCGA")
    parser.add_argument("--webapp-data-dir", default="/Users/leon/projects/TCGA/refactor/webapp/data")
    args = parser.parse_args()

    t0 = time.time()
    meta_path = os.path.join(args.project_root, "refactor", "inputs", "metadata_clean.csv")
    xlsx_path = os.path.join(
        args.project_root,
        "TableS4_Kraken-TCGA-WGS-5734-Samples-11388-Species.Microbial2023_noEuk.CountsPerM.xlsx",
    )

    tm_sp = pd.read_csv(os.path.join(args.webapp_data_dir, "tumor_matched_species.csv.gz"), dtype={"top_center": str})
    bd_sp = pd.read_csv(os.path.join(args.webapp_data_dir, "blood_donor_species.csv.gz"), dtype={"top_center": str})

    union_species = sorted(set(tm_sp["species"]).union(set(bd_sp["species"])))
    sp_to_idx = {s: i for i, s in enumerate(union_species)}
    n_sp = len(union_species)

    meta_df = pd.read_csv(meta_path, dtype={"center": str})
    meta_by_h = meta_df.set_index("HopkinsID")

    print(f"Target union species: {n_sp} | Metadata WGS samples: {len(meta_df)}")

    # Stream xl/worksheets/sheet1.xml row by row
    col_to_spidx = {}
    hopkins_ids = []
    bin_rows = []

    # Per-species non-zero CPM lists by sample class (for median non-zero CPM)
    tumor_cpms = [[] for _ in range(n_sp)]
    blood_cpms = [[] for _ in range(n_sp)]
    solid_cpms = [[] for _ in range(n_sp)]

    is_tumor_map = meta_by_h["is_tumor"].to_dict()
    is_blood_map = meta_by_h["is_blood_normal"].to_dict()
    is_solid_map = meta_by_h["is_solid_normal"].to_dict()

    with zipfile.ZipFile(xlsx_path) as zf:
        with zf.open("xl/worksheets/sheet1.xml") as fh:
            buf = b""
            header_done = False
            row_count = 0

            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf += chunk

                while True:
                    start = buf.find(b"<row ")
                    if start == -1:
                        buf = buf[-64:]
                        break
                    end = buf.find(b"</row>", start)
                    if end == -1:
                        buf = buf[start:]
                        break

                    row_bytes = buf[start : end + 6]
                    buf = buf[end + 6 :]

                    if not header_done:
                        root = ET.fromstring(row_bytes)
                        for c in root:
                            ref = c.attrib.get("r", "")
                            col = "".join(ch for ch in ref if ch.isalpha())
                            txt = "".join(c.itertext())
                            if txt in sp_to_idx:
                                col_to_spidx[col.encode("ascii")] = sp_to_idx[txt]
                        header_done = True
                        print(f"Parsed header: matched {len(col_to_spidx)} / {n_sp} species columns ({time.time()-t0:.1f}s)")
                        assert len(col_to_spidx) == n_sp, f"Missing species in TableS4: {n_sp - len(col_to_spidx)}"
                        continue

                    hm = HOPKINS_RE.search(row_bytes)
                    if hm is None:
                        continue
                    hid = hm.group(1).decode("utf-8")
                    if hid not in is_tumor_map:
                        continue

                    row_bits = np.zeros(n_sp, dtype=np.uint8)
                    is_t = bool(is_tumor_map[hid])
                    is_b = bool(is_blood_map[hid])
                    is_s = bool(is_solid_map[hid])

                    for m in NONZERO_RE.finditer(row_bytes):
                        col_b = m.group(1)
                        si = col_to_spidx.get(col_b)
                        if si is None:
                            continue
                        val = float(m.group(2))
                        if val > 0.0:
                            row_bits[si] = 1
                            if is_t:
                                tumor_cpms[si].append(val)
                            elif is_b:
                                blood_cpms[si].append(val)
                            elif is_s:
                                solid_cpms[si].append(val)

                    hopkins_ids.append(hid)
                    bin_rows.append(row_bits)
                    row_count += 1
                    if row_count % 1500 == 0:
                        print(f"  processed {row_count} samples ({time.time()-t0:.1f}s)...")

    bin_mat = np.vstack(bin_rows)  # (N_samples, n_sp) uint8 {0,1}
    print(f"Done streaming {bin_mat.shape[0]} samples x {bin_mat.shape[1]} species in {time.time()-t0:.1f}s")

    # Save aligned wgs_samples.csv.gz
    sample_cols = [
        "HopkinsID", "donor_id", "project_id_short", "sample_type", "center",
        "is_tumor", "is_blood_normal", "is_solid_normal",
    ]
    samples_out = meta_by_h.loc[hopkins_ids].reset_index()[sample_cols].copy()
    samples_path = os.path.join(args.webapp_data_dir, "wgs_samples.csv.gz")
    samples_out.to_csv(samples_path, index=False, compression="gzip")

    # Pack binary detection matrix along species axis (axis=1)
    packed = np.packbits(bin_mat, axis=1)
    bits_path = os.path.join(args.webapp_data_dir, "wgs_detect_bits.npy.xz")
    save_xz_array(bits_path, packed)

    # Build aligned wgs_species.csv.gz
    tm_map = {s: i for i, s in enumerate(tm_sp["species"])}
    bd_map = {s: i for i, s in enumerate(bd_sp["species"])}
    tm_cv = dict(zip(tm_sp["species"], tm_sp["center_cramers_v"]))
    tm_fc = dict(zip(tm_sp["species"], tm_sp["flag_center_confounded"]))
    bd_cv = dict(zip(bd_sp["species"], bd_sp["center_cramers_v"]))
    bd_fc = dict(zip(bd_sp["species"], bd_sp["flag_center_confounded"]))

    is_t_vec = samples_out["is_tumor"].to_numpy(dtype=bool)
    is_b_vec = samples_out["is_blood_normal"].to_numpy(dtype=bool)
    is_s_vec = samples_out["is_solid_normal"].to_numpy(dtype=bool)

    sp_rows = []
    for i, sp in enumerate(union_species):
        col = bin_mat[:, i]
        sp_rows.append(
            {
                "species": sp,
                "in_tumor_matched": sp in tm_map,
                "tm_idx": tm_map.get(sp, -1),
                "in_blood_donor": sp in bd_map,
                "bd_idx": bd_map.get(sp, -1),
                "n_wgs_detected": int(col.sum()),
                "n_tumor_detected": int(col[is_t_vec].sum()),
                "n_blood_detected": int(col[is_b_vec].sum()),
                "n_solid_normal_detected": int(col[is_s_vec].sum()),
                "median_cpm_tumor": round(float(np.median(tumor_cpms[i])), 4) if tumor_cpms[i] else np.nan,
                "median_cpm_blood": round(float(np.median(blood_cpms[i])), 4) if blood_cpms[i] else np.nan,
                "median_cpm_solid_normal": round(float(np.median(solid_cpms[i])), 4) if solid_cpms[i] else np.nan,
                "tm_center_cramers_v": round(float(tm_cv[sp]), 4) if sp in tm_cv else np.nan,
                "tm_flag_center_confounded": bool(tm_fc[sp]) if sp in tm_fc else False,
                "bd_center_cramers_v": round(float(bd_cv[sp]), 4) if sp in bd_cv else np.nan,
                "bd_flag_center_confounded": bool(bd_fc[sp]) if sp in bd_fc else False,
            }
        )

    wgs_sp_df = pd.DataFrame(sp_rows)
    markers = load_reference_markers(args.project_root)
    wgs_sp_df = annotate_species_df(wgs_sp_df, markers)
    wgs_sp_path = os.path.join(args.webapp_data_dir, "wgs_species.csv.gz")
    wgs_sp_df.to_csv(wgs_sp_path, index=False, compression="gzip")

    # Sanity check against Porphyromonas gingivalis
    pg_i = sp_to_idx["Porphyromonas gingivalis"]
    print(
        f"\nPg sanity check: total={bin_mat[:, pg_i].sum()}, "
        f"tumor={bin_mat[is_t_vec, pg_i].sum()}, "
        f"blood_normal={bin_mat[is_b_vec, pg_i].sum()}, "
        f"solid_normal={bin_mat[is_s_vec, pg_i].sum()}"
    )
    for p in [samples_path, wgs_sp_path, bits_path]:
        print(f"  {os.path.getsize(p)/1e6:6.3f} MB  {os.path.basename(p)}")


if __name__ == "__main__":
    main()
