"""
TCGA Microbiome Explorer (Streamlit Webapp)

Two interactive modes built on refactored TCGA WGS Kraken x RSEM data:
  1) Gene list -> Organisms: rank TCGA organisms by Mann-Whitney gene-set
     AUROC enrichment for a user gene list (with optional custom background,
     CZ_ID pathogen filter, reference-list AUROCs, and Top-20 heatmap).
  2) Species -> Profile: inspect any of 2,899 TCGA organisms for co-occurring
     microbes, donor-level cancer detection & enrichment (tumor & blood-normal),
     tissue / sample-type detection, and full-transcriptome host gene DE +
     cross-species specificity with full ranked CSV download.
"""

import os
import sys
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from scipy import stats

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from analysis import (
    DEFAULT_PG_GENES,
    build_heatmap_df,
    load_cohort_auroc_u8,
    load_cohort_metadata,
    parse_gene_list,
    run_auroc_enrichment,
)
from species_analysis import (
    TCGA_PROJECT_NAMES,
    compute_species_cancer_and_tissue,
    compute_species_cooccurrence,
    compute_species_gene_profile,
    load_wgs_explorer_data,
)

DATA_DIR = os.path.join(APP_DIR, "data")

COHORT_LABELS = {
    "tumor_matched": "Tumor WGS → Tumor RNA (2,157 donors, 974 organisms)",
    "blood_donor": "Blood-normal WGS → Tumor RNA (1,724 donors, 2,806 organisms)",
}

SCORE_LABELS = {
    "strat": "Within-project stratified (cancer-type controlled)",
    "pan": "Pan-cancer (unstratified)",
}

st.set_page_config(
    page_title="TCGA Microbiome Explorer",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stElementContainer"]:has(style) {
        display: none;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
        height: 2.5rem !important;
    }
    .block-container, [data-testid="stMainBlockContainer"] {
        padding-top: 2.5rem !important;
        padding-bottom: 1.5rem !important;
    }
    [data-testid="stSidebarHeader"] {
        height: 2rem !important;
        min-height: 2rem !important;
        padding: 0.25rem 0.75rem 0rem 0.75rem !important;
        margin-bottom: 0rem !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding-top: 0.25rem !important;
    }
    section[data-testid="stSidebar"] hr {
        margin-top: 0.4rem !important;
        margin-bottom: 0.4rem !important;
    }
    h1 {
        padding-top: 0rem !important;
        margin-top: 0rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading cohort metadata...")
def cached_meta(cohort: str, species_mtime: float) -> dict:
    _ = species_mtime
    meta = load_cohort_metadata(DATA_DIR, cohort)
    sp = meta["species_df"]
    if "tan_body_site" in sp.columns:
        sp["tan_body_site"] = sp["tan_body_site"].fillna("").astype(str)
    else:
        sp["tan_body_site"] = ""
    for bcol in ["is_czid_pathogen", "tan_human_associated", "tan_blood_culture"]:
        if bcol in sp.columns:
            sp[bcol] = sp[bcol].fillna(False).astype(bool)
        else:
            sp[bcol] = False
    return meta


@st.cache_resource(show_spinner="Loading organism gene rankings...")
def cached_auroc_u8(cohort: str, score_type: str) -> np.ndarray:
    return load_cohort_auroc_u8(DATA_DIR, cohort, score_type)


@st.cache_resource(show_spinner="Loading TCGA WGS detection matrix...")
def cached_wgs_data(wgs_mtime: float) -> dict:
    _ = wgs_mtime
    return load_wgs_explorer_data(DATA_DIR)


def format_pval(val: float) -> str:
    """Show p-values >= 1e-4 as normal decimals (e.g. 0.0502, 0.000502) and smaller in scientific notation."""
    if pd.isna(val):
        return ""
    if val == 0.0:
        return "<1e-300"
    return f"{val:.3g}"


def format_or(val: float) -> str:
    if pd.isna(val):
        return ""
    if np.isinf(val):
        return "Inf"
    if val >= 100:
        return f"{val:.0f}"
    return f"{val:.2f}"


def compute_marker_auroc(scores: np.ndarray, mask: np.ndarray):
    """Mann-Whitney AUROC and two-sided p-value testing if masked organisms rank higher."""
    mask = np.asarray(mask, dtype=bool)
    n1 = int(mask.sum())
    n0 = int((~mask).sum())
    if n1 < 1 or n0 < 1:
        return np.nan, np.nan, n1
    ranks = stats.rankdata(scores, method="average")
    auc = float((ranks[mask].sum() / n1 - (n1 + 1.0) / 2.0) / n0)
    res = stats.mannwhitneyu(scores[mask], scores[~mask], alternative="two-sided")
    return auc, float(res.pvalue), n1


# ======================================================================
# Mode 1: Gene list -> Organisms
# ======================================================================

def render_gene_list_mode():
    st.title("TCGA Microbiome Explorer")
    st.caption(
        "Rank TCGA organisms by Mann-Whitney gene-set AUROC against each "
        "organism's up-to-down host gene ranking (TCGA WGS Kraken x RSEM)."
    )

    with st.sidebar:
        raw_genes = st.text_area(
            "Gene list (HGNC symbols or Ensembl IDs)",
            value=DEFAULT_PG_GENES,
            height=140,
            help="Comma, space, tab, or newline separated.",
        )

        raw_bg = st.text_area(
            "Background genes (default: all)",
            value="",
            height=90,
            placeholder="Optional: paste background HGNC symbols or Ensembl IDs (leave blank for all)",
            help="Comma, space, tab, or newline separated. Leave blank to use all named expressed genes.",
        )

        cohort = st.radio(
            "Cohort",
            options=["tumor_matched", "blood_donor"],
            key="gl_cohort",
            format_func=lambda k: COHORT_LABELS[k],
            help=(
                "Tumor-matched pairs tumor WGS with tumor RNA (1 sample/donor, "
                "excluding solid tissue normal; 21,551 named genes). "
                "Blood-normal donor uses strictly blood_derived_normal WGS paired "
                "with each donor's tumor RNA (20,854 named genes)."
            ),
        )

        score_type = st.radio(
            "Gene ranking basis",
            options=["strat", "pan"],
            key="gl_score",
            format_func=lambda k: SCORE_LABELS[k],
            help=(
                "Within-project stratified ranking uses Van Elteren inverse-variance "
                "weighting across TCGA projects to remove cancer-type confounding."
            ),
        )

        czid_only = st.checkbox(
            "CZ_ID known human pathogens only",
            value=False,
            key="gl_czid",
            help="Restrict tested organisms to species in the CZ ID known human pathogen list.",
        )

        tan_human_only = st.checkbox(
            "Tan healthy-blood human-associated only",
            value=False,
            key="gl_tan_human",
            help="Restrict tested organisms to the 117 decontaminated healthy-blood species annotated as human-associated in Tan et al. (Nat. Microbiol. 2023, Table S2).",
        )

        species_mtime = os.path.getmtime(os.path.join(DATA_DIR, f"{cohort}_species.csv.gz"))
        meta = cached_meta(cohort, species_mtime)
        species_df = meta["species_df"]
        genes_df = meta["genes_df"]

        with st.expander("Organism QC filters", expanded=False):
            exclude_center = st.checkbox(
                "Exclude center-confounded organisms",
                value=True,
                key="gl_excl_center",
                help=(
                    "Excludes organisms strongly tied to a single TCGA sequencing center "
                    "(center Cramér's V >= 0.35 or >=90% from a minor center)."
                ),
            )

            max_proj = int(species_df["n_eligible_projects"].max())
            default_min_proj = 2 if score_type == "strat" else 0
            min_projects = st.slider(
                "Minimum eligible TCGA projects (k)",
                min_value=0,
                max_value=min(10, max_proj),
                value=min(default_min_proj, max_proj),
                key="gl_min_proj",
                help="Require organism to meet within-project sample count thresholds in at least k cancers.",
            )

            min_det_pct = st.slider(
                "Minimum detection rate (%)",
                min_value=1.0 if cohort == "blood_donor" else 3.0,
                max_value=50.0,
                value=1.0 if cohort == "blood_donor" else 3.0,
                step=0.5,
                key="gl_min_det",
            )

            min_gene_strata = 1
            if score_type == "strat":
                min_gene_strata = st.slider(
                    "Min projects per gene (stratified)",
                    min_value=1,
                    max_value=5,
                    value=1,
                    key="gl_min_strata",
                    help="Restrict each organism's ranking to genes expressed in >= N eligible projects.",
                )

    sp_mask = (species_df["detection_rate"].to_numpy() >= (min_det_pct / 100.0)) & (
        species_df["n_eligible_projects"].to_numpy() >= min_projects
    )
    if exclude_center:
        sp_mask &= ~species_df["flag_center_confounded"].to_numpy(dtype=bool)
    if czid_only:
        sp_mask &= species_df["is_czid_pathogen"].to_numpy(dtype=bool)
    if tan_human_only:
        sp_mask &= species_df["tan_human_associated"].to_numpy(dtype=bool)

    custom_bg_active = bool(raw_bg.strip())
    bg_unmatched = []
    if custom_bg_active:
        bg_idx, _, bg_unmatched = parse_gene_list(raw_bg, meta)
        gene_univ_mask = np.zeros(len(genes_df), dtype=bool)
        gene_univ_mask[bg_idx] = True
    else:
        gene_univ_mask = np.ones(len(genes_df), dtype=bool)

    query_idx, _, unmatched = parse_gene_list(raw_genes, meta)
    query_in_univ = query_idx[gene_univ_mask[query_idx]]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matched query genes", f"{len(query_in_univ):,}")
    m2.metric("Unmatched query genes", f"{len(unmatched):,}")
    m3.metric("Background genes", f"{int(gene_univ_mask.sum()):,}")
    m4.metric("Tested organisms", f"{int(sp_mask.sum()):,} / {len(species_df):,}")

    n_excluded_by_bg = len(query_idx) - len(query_in_univ)
    if n_excluded_by_bg > 0:
        st.caption(
            f"{n_excluded_by_bg} matched query gene(s) were excluded because they are not in the custom background list."
        )

    if unmatched:
        with st.expander(f"Unmatched query genes ({len(unmatched)})"):
            st.write(", ".join(unmatched))

    if custom_bg_active and bg_unmatched:
        with st.expander(f"Unmatched background genes ({len(bg_unmatched)})"):
            st.write(", ".join(bg_unmatched))

    if custom_bg_active and int(gene_univ_mask.sum()) < 11:
        st.warning("Custom background must match at least 11 genes in the cohort.")
        return

    if len(query_in_univ) == 0:
        st.info("Enter at least one valid gene symbol or Ensembl ID in the left pane to run enrichment.")
        return

    if int(sp_mask.sum()) == 0:
        st.warning("No organisms pass the current QC filters. Relax the project or detection rate filter.")
        return

    auc_u8 = cached_auroc_u8(cohort, score_type)

    with st.spinner("Computing gene-set AUROC enrichment across organisms..."):
        auroc_df = run_auroc_enrichment(
            auc_u8=auc_u8,
            meta=meta,
            query_idx=query_idx,
            sp_mask=sp_mask,
            gene_universe_mask=gene_univ_mask,
            score_type=score_type,
            min_gene_strata=min_gene_strata,
        )

    if auroc_df.empty:
        st.warning("No organisms had enough valid query and background genes (>= 1 query, >= 10 background) to compute AUROC.")
        return

    all_sp_idx = auroc_df["species_idx"].to_numpy()
    for col in ["is_czid_pathogen", "tan_human_associated", "tan_blood_culture", "tan_body_site"]:
        if col not in auroc_df.columns:
            auroc_df[col] = species_df.iloc[all_sp_idx][col].to_numpy()

    org_scores = auroc_df["geneset_auroc"].to_numpy(dtype=np.float64)
    n_org = len(auroc_df)
    if n_org >= 2:
        r_auc = stats.rankdata(org_scores, method="average")
        auroc_df["auroc_rank_pct"] = np.round(100.0 * (r_auc - 1.0) / (n_org - 1.0), 2)
    else:
        auroc_df["auroc_rank_pct"] = 100.0
    marker_specs = [
        ("CZ_ID known human pathogens", auroc_df["is_czid_pathogen"].to_numpy(dtype=bool)),
        ("Tan healthy-blood human-associated (Table S2)", auroc_df["tan_human_associated"].to_numpy(dtype=bool)),
        ("Tan blood-culture confirmed (Table S2)", auroc_df["tan_blood_culture"].to_numpy(dtype=bool)),
        ("Tan / Disbiome human body-site microbes (Tables S2 & S7)", (auroc_df["tan_body_site"].fillna("").astype(str) != "").to_numpy()),
    ]
    marker_parts = []
    for label, mask in marker_specs:
        m_auc, m_p, m_n = compute_marker_auroc(org_scores, mask)
        if np.isfinite(m_auc):
            marker_parts.append(f"{label} AUROC = {m_auc:.3f} (p = {format_pval(m_p)}, n = {m_n})")
    if marker_parts:
        items_html = "".join(f"<li style='margin:0.1rem 0;'>{part}</li>" for part in marker_parts)
        st.markdown(
            f"<div style='margin-bottom:0.5rem;'>Species enrichment from reference studies:"
            f"<ul style='margin:0.15rem 0 0 1.25rem;padding:0;'>{items_html}</ul></div>",
            unsafe_allow_html=True,
        )

    sp_search = st.text_input("Filter organism name (substring)", value="", key="gl_sp_search")
    view_df = auroc_df
    if sp_search.strip():
        view_df = auroc_df[auroc_df["species"].str.contains(sp_search.strip(), case=False, na=False)]

    if view_df.empty:
        st.info("No organisms match that name filter.")
        return

    view_df = view_df.copy()
    view_df["pct_detected"] = (view_df["detection_rate"] * 100.0).round(2)
    view_df["top_project_name"] = view_df["top_project"].map(TCGA_PROJECT_NAMES).fillna("")

    disp_cols = [
        "species",
        "pct_detected",
        "geneset_auroc",
        "p_value",
        "fdr",
        "auroc_rank_pct",
        "n_detected",
        "n_eligible_projects",
        "top_project",
        "center_cramers_v",
        "top_project_name",
        "is_czid_pathogen",
        "tan_human_associated",
        "tan_blood_culture",
        "tan_body_site",
        "n_bg_genes",
    ]

    present_projects = sorted(
        p for p in view_df["top_project"].dropna().astype(str).unique() if p in TCGA_PROJECT_NAMES
    )
    project_help = "\n".join(f"- {p}: {TCGA_PROJECT_NAMES[p]}" for p in present_projects) or None

    styled_df = view_df[disp_cols].style.format(
        {
            "p_value": format_pval,
            "fdr": format_pval,
        }
    )

    st.dataframe(
        styled_df,
        width="stretch",
        hide_index=True,
        height=460,
        column_config={
            "species": st.column_config.TextColumn("Organism"),
            "pct_detected": st.column_config.NumberColumn("% Detected", format="%.1f%%"),
            "geneset_auroc": st.column_config.NumberColumn("AUROC", format="%.4f"),
            "p_value": st.column_config.NumberColumn("p"),
            "fdr": st.column_config.NumberColumn("p_FDR"),
            "auroc_rank_pct": st.column_config.NumberColumn(
                "Rank%",
                format="%.1f%%",
                help="AUROC percentile among all tested organisms (100% = highest AUROC).",
            ),
            "n_bg_genes": st.column_config.NumberColumn("BG Genes", format="%d"),
            "n_detected": st.column_config.NumberColumn("Detections", format="%d"),
            "n_eligible_projects": st.column_config.NumberColumn("Projects", format="%d"),
            "top_project": st.column_config.TextColumn("Top Project", help=project_help),
            "center_cramers_v": st.column_config.NumberColumn("Center V", format="%.3f"),
            "top_project_name": st.column_config.TextColumn("Top Project Name"),
            "is_czid_pathogen": st.column_config.CheckboxColumn(
                "CZ_ID Pathogen",
                help="Present in CZ ID known human pathogen list (cz_ID_pathogen_list.txt).",
            ),
            "tan_human_associated": st.column_config.CheckboxColumn(
                "Tan Human",
                help="Among the 117 decontaminated healthy-blood species (n = 8,892) in Tan et al. (Nat. Microbiol. 2023, Table S2) annotated as human-associated.",
            ),
            "tan_blood_culture": st.column_config.CheckboxColumn(
                "Tan Blood Culture",
                help="Among the 117 healthy-blood species in Tan et al. (Nat. Microbiol. 2023, Table S2) previously confirmed in clinical human blood cultures.",
            ),
            "tan_body_site": st.column_config.TextColumn(
                "Body Site (Tan/Disbiome)",
                help="Originating human body site(s) mapped from the Disbiome database in Tan et al. (Nat. Microbiol. 2023, Tables S2 & S7) to trace microbial DNA back to human commensal niches.",
            ),
        },
    )

    csv_df = view_df[disp_cols].rename(
        columns={
            "pct_detected": "pct_detected",
            "geneset_auroc": "AUROC",
            "p_value": "p",
            "fdr": "p_FDR",
            "auroc_rank_pct": "Rank%",
        }
    )
    st.download_button(
        "Download AUROC enrichment CSV",
        data=csv_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{cohort}_{score_type}_auroc_enrichment.csv",
        mime="text/csv",
    )

    st.subheader("Top 20 Enriched Organisms x Query Genes")
    top_sp_ids = view_df["species_idx"].head(20).tolist()
    sp_order = view_df["species"].head(20).tolist()
    hmap_df, gene_order = build_heatmap_df(auc_u8, meta, top_sp_ids, query_in_univ, max_genes=40)
    if not hmap_df.empty:
        sp_to_proj = {
            row["species"]: (
                f"{row['top_project']} — {TCGA_PROJECT_NAMES[row['top_project']]}"
                if row["top_project"] in TCGA_PROJECT_NAMES
                else str(row["top_project"])
            )
            for _, row in view_df.head(20).iterrows()
        }
        hmap_df["top_project_full"] = hmap_df["species"].map(sp_to_proj)
        hmap = (
            alt.Chart(hmap_df)
            .mark_rect()
            .encode(
                x=alt.X(
                    "SYMBOL:N",
                    sort=gene_order,
                    title="Query Gene",
                    axis=alt.Axis(labelOverlap=False, labelAngle=-45),
                ),
                y=alt.Y(
                    "species:N",
                    sort=sp_order,
                    title="Organism",
                    axis=alt.Axis(labelOverlap=False, labelLimit=300),
                ),
                color=alt.Color(
                    "gene_score:Q",
                    title="Gene AUROC",
                    scale=alt.Scale(
                        scheme="redblue",
                        reverse=True,
                        domain=[0.25, 0.75],
                        domainMid=0.5,
                        clamp=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip("species:N", title="Organism"),
                    alt.Tooltip("top_project_full:N", title="Top Project"),
                    alt.Tooltip("SYMBOL:N", title="Gene"),
                    alt.Tooltip("gene_score:Q", title="Gene AUROC", format=".3f"),
                ],
            )
            .properties(height=max(300, 26 * len(sp_order)))
        )
        st.altair_chart(hmap, width="stretch")
        if len(query_in_univ) > 40:
            st.caption("Showing the first 40 matched query genes (red = upregulated, blue = downregulated, 0.5 = neutral).")
        else:
            st.caption("Red = upregulated in organism-positive samples (>0.5), blue = downregulated (<0.5), white = neutral (0.5).")


# ======================================================================
# Mode 2: Species -> Profile
# ======================================================================

def render_species_mode():
    wgs_mtime = os.path.getmtime(os.path.join(DATA_DIR, "wgs_species.csv.gz"))
    wgs = cached_wgs_data(wgs_mtime)
    wgs_sp_df = wgs["species_df"]

    with st.sidebar:
        czid_list_only = st.checkbox(
            "Filter species dropdown to CZ_ID pathogens",
            value=False,
            key="sp_czid_dropdown",
        )
        tan_human_list_only = st.checkbox(
            "Filter species dropdown to Tan healthy-blood human-associated",
            value=False,
            key="sp_tan_human_dropdown",
        )
        sp_drop_mask = np.ones(len(wgs_sp_df), dtype=bool)
        if czid_list_only:
            sp_drop_mask &= wgs_sp_df["is_czid_pathogen"].to_numpy(dtype=bool)
        if tan_human_list_only:
            sp_drop_mask &= wgs_sp_df["tan_human_associated"].to_numpy(dtype=bool)
        sp_options = wgs_sp_df.loc[sp_drop_mask, "species"].tolist()

        default_idx = sp_options.index("Porphyromonas gingivalis") if "Porphyromonas gingivalis" in sp_options else 0
        selected_species = st.selectbox(
            "Select species (type to search)",
            options=sp_options,
            index=default_idx,
            key="sp_selected",
        )

        cohort = st.radio(
            "Host gene DE cohort",
            options=["tumor_matched", "blood_donor"],
            key="sp_cohort",
            format_func=lambda k: COHORT_LABELS[k],
        )

        score_type = st.radio(
            "Host gene DE ranking basis",
            options=["strat", "pan"],
            key="sp_score",
            format_func=lambda k: SCORE_LABELS[k],
        )

        with st.expander("QC filters", expanded=False):
            exclude_center = st.checkbox(
                "Exclude center-confounded organisms (co-occurrence & specificity pool)",
                value=True,
                key="sp_excl_center",
            )
            min_gene_strata = 1
            if score_type == "strat":
                min_gene_strata = st.slider(
                    "Min projects per gene (stratified DE)",
                    min_value=1,
                    max_value=5,
                    value=1,
                    key="sp_min_strata",
                    help="Restrict host genes to those expressed in >= N eligible TCGA projects for this species.",
                )

    sp_idx = wgs["sp_to_idx"][selected_species]
    sp_info = wgs_sp_df.iloc[sp_idx]
    slug = selected_species.replace(" ", "_").replace("/", "_")

    st.title(selected_species)

    # Compact annotation strip
    badges = [
        f"CZ_ID Pathogen: {'Yes' if sp_info['is_czid_pathogen'] else 'No'}",
        f"Tan Human: {'Yes' if sp_info['tan_human_associated'] else 'No'}",
        f"Tan Blood Culture: {'Yes' if sp_info['tan_blood_culture'] else 'No'}",
    ]
    if sp_info["tan_body_site"]:
        badges.append(f"Body Site (Tan/Disbiome): {sp_info['tan_body_site']}")
    if pd.notna(sp_info["tm_center_cramers_v"]):
        tm_flag = " (center-flagged)" if sp_info["tm_flag_center_confounded"] else ""
        badges.append(f"Tumor Center V: {sp_info['tm_center_cramers_v']:.3f}{tm_flag}")
    if pd.notna(sp_info["bd_center_cramers_v"]):
        bd_flag = " (center-flagged)" if sp_info["bd_flag_center_confounded"] else ""
        badges.append(f"Blood Center V: {sp_info['bd_center_cramers_v']:.3f}{bd_flag}")
    st.caption("  |  ".join(badges))

    # Compute donor-level cancer & tissue stats (0.03s)
    ct = compute_species_cancer_and_tissue(wgs, sp_idx)
    pbt = ct["paired_bt_summary"]

    m1, m2, m3, m4 = st.columns(4)
    t_pct = 100.0 * ct["tumor_donors_pos"] / ct["tumor_donors_total"]
    b_pct = 100.0 * ct["blood_donors_pos"] / ct["blood_donors_total"]
    s_pct = 100.0 * ct["solid_donors_pos"] / ct["solid_donors_total"]
    m1.metric("Tumor donors", f"{ct['tumor_donors_pos']:,} / {ct['tumor_donors_total']:,} ({t_pct:.1f}%)")
    m2.metric("Blood-normal donors", f"{ct['blood_donors_pos']:,} / {ct['blood_donors_total']:,} ({b_pct:.1f}%)")
    m3.metric("Solid normal donors", f"{ct['solid_donors_pos']:,} / {ct['solid_donors_total']:,} ({s_pct:.1f}%)")
    m4.metric(
        "Paired blood & tumor",
        f"{pbt['both_pos']:,} / {pbt['n_paired']:,}",
        help=f"Fisher OR = {format_or(pbt['odds_ratio'])}, p = {format_pval(pbt['p_value'])}",
    )

    tab_cooc, tab_cancer, tab_tissue, tab_genes = st.tabs(
        [
            "Co-occurring Organisms",
            "Cancer Detection (Tumor & Blood)",
            "Tissue / Sample-Type Detection",
            "Top Host Genes (DE & Specificity)",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Co-occurring Organisms
    # ------------------------------------------------------------------
    with tab_cooc:
        scope = st.radio(
            "WGS compartment",
            options=["tumor", "blood", "non_blood", "all"],
            format_func=lambda s: {
                "tumor": "Tumor WGS",
                "blood": "Blood-normal WGS",
                "non_blood": "All Tissue (Non-blood)",
                "all": "All WGS (5,734)",
            }[s],
            horizontal=True,
            key="cooc_scope",
        )

        cooc_df, n_scope, n_tgt = compute_species_cooccurrence(
            wgs=wgs,
            sp_idx=sp_idx,
            scope=scope,
            czid_only=False,
            exclude_center=exclude_center,
        )
        st.caption(
            f"{selected_species} detected in {n_tgt:,} / {n_scope:,} WGS samples in this compartment ({100.0 * n_tgt / max(1, n_scope):.1f}%)."
        )

        if cooc_df.empty:
            st.info("No co-occurring organisms detected in this WGS compartment under the current filters.")
        else:
            cooc_search = st.text_input("Filter partner organism (substring)", value="", key="cooc_search")
            view_cooc = cooc_df
            if cooc_search.strip():
                view_cooc = cooc_df[cooc_df["species"].str.contains(cooc_search.strip(), case=False, na=False)]

            cooc_cols = [
                "species",
                "cooccur",
                "pct_of_target",
                "pct_of_other",
                "jaccard",
                "pmi",
                "odds_ratio",
                "p_value",
                "fdr",
                "present_other",
                "center_cramers_v",
                "is_czid_pathogen",
                "tan_human_associated",
                "tan_body_site",
            ]
            styled_cooc = view_cooc[cooc_cols].style.format(
                {
                    "odds_ratio": format_or,
                    "p_value": format_pval,
                    "fdr": format_pval,
                }
            )
            st.dataframe(
                styled_cooc,
                width="stretch",
                hide_index=True,
                height=460,
                column_config={
                    "species": st.column_config.TextColumn("Co-occurring Organism"),
                    "cooccur": st.column_config.NumberColumn("Co-occur", format="%d"),
                    "pct_of_target": st.column_config.NumberColumn("% of Target", format="%.1f%%"),
                    "pct_of_other": st.column_config.NumberColumn("% of Partner", format="%.1f%%"),
                    "jaccard": st.column_config.NumberColumn("Jaccard", format="%.4f"),
                    "pmi": st.column_config.NumberColumn("PMI", format="%.2f"),
                    "odds_ratio": st.column_config.NumberColumn("OR"),
                    "p_value": st.column_config.NumberColumn("p"),
                    "fdr": st.column_config.NumberColumn("p_FDR"),
                    "present_other": st.column_config.NumberColumn("Partner N", format="%d"),
                    "center_cramers_v": st.column_config.NumberColumn("Center V", format="%.3f"),
                    "is_czid_pathogen": st.column_config.CheckboxColumn("CZ_ID Pathogen"),
                    "tan_human_associated": st.column_config.CheckboxColumn("Tan Human"),
                    "tan_body_site": st.column_config.TextColumn(
                        "Body Site (Tan/Disbiome)",
                        help="Originating human body site(s) mapped from the Disbiome database in Tan et al. (Nat. Microbiol. 2023, Tables S2 & S7).",
                    ),
                },
            )
            st.download_button(
                f"Download full co-occurrence table ({len(view_cooc):,} species) CSV",
                data=view_cooc[cooc_cols].rename(columns={"p_value": "p", "fdr": "p_FDR"}).to_csv(index=False).encode("utf-8"),
                file_name=f"{slug}_cooccurrence_{scope}.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 2: Cancer Detection (Tumor & Blood) + Paired Overlap
    # ------------------------------------------------------------------
    with tab_cancer:
        st.write(
            f"Paired blood-vs-tumor donor concordance ({pbt['n_paired']:,} donors with both blood-normal and tumor WGS): "
            f"{pbt['both_pos']:,} both positive ({pbt['pct_both']:.2f}%), "
            f"{pbt['blood_only']:,} blood-only, {pbt['tumor_only']:,} tumor-only, {pbt['neither']:,} neither "
            f"(two-sided Fisher OR = {format_or(pbt['odds_ratio'])}, p = {format_pval(pbt['p_value'])})."
        )

        cancer_df = ct["cancer_df"].copy()

        # Grouped bar chart: Tumor WGS % vs Blood-normal WGS % for cancers with any detection
        nonzero_c = cancer_df[(cancer_df["tumor_pos"] > 0) | (cancer_df["blood_pos"] > 0)]
        if not nonzero_c.empty:
            proj_order = nonzero_c["project_id_short"].tolist()
            bar_long = pd.concat(
                [
                    nonzero_c[["project_id_short", "cancer_type", "tumor_pct", "tumor_pos", "tumor_n", "tumor_fdr"]].rename(
                        columns={"tumor_pct": "pct", "tumor_pos": "pos", "tumor_n": "n", "tumor_fdr": "fdr"}
                    ).assign(Compartment="Tumor WGS"),
                    nonzero_c[["project_id_short", "cancer_type", "blood_pct", "blood_pos", "blood_n", "blood_fdr"]].rename(
                        columns={"blood_pct": "pct", "blood_pos": "pos", "blood_n": "n", "blood_fdr": "fdr"}
                    ).assign(Compartment="Blood-normal WGS"),
                ],
                ignore_index=True,
            )
            bar_long["fdr_str"] = bar_long["fdr"].map(format_pval)
            bar_chart = (
                alt.Chart(bar_long)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "project_id_short:N",
                        sort=proj_order,
                        title="TCGA Project",
                        axis=alt.Axis(labelOverlap=False, labelAngle=-45),
                    ),
                    xOffset="Compartment:N",
                    y=alt.Y("pct:Q", title="% Donors Detected"),
                    color=alt.Color(
                        "Compartment:N",
                        scale=alt.Scale(domain=["Tumor WGS", "Blood-normal WGS"], range=["#d95f02", "#3182bd"]),
                    ),
                    tooltip=[
                        alt.Tooltip("project_id_short:N", title="Project"),
                        alt.Tooltip("cancer_type:N", title="Cancer"),
                        "Compartment:N",
                        alt.Tooltip("pos:Q", title="Detected Donors"),
                        alt.Tooltip("n:Q", title="Total Donors"),
                        alt.Tooltip("pct:Q", title="% Detected", format=".2f"),
                        alt.Tooltip("fdr_str:N", title="Enrichment p_FDR"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(bar_chart, width="stretch")

        cancer_view = cancer_df

        cancer_cols = [
            "project_id_short",
            "cancer_type",
            "tumor_pos",
            "tumor_n",
            "tumor_pct",
            "tumor_or",
            "tumor_fdr",
            "blood_pos",
            "blood_n",
            "blood_pct",
            "blood_or",
            "blood_fdr",
            "both_pos",
            "blood_only",
            "tumor_only",
            "paired_n",
        ]
        styled_cancer = cancer_view[cancer_cols].style.format(
            {
                "tumor_or": format_or,
                "tumor_fdr": format_pval,
                "blood_or": format_or,
                "blood_fdr": format_pval,
            }
        )
        st.dataframe(
            styled_cancer,
            width="stretch",
            hide_index=True,
            height=460,
            column_config={
                "project_id_short": st.column_config.TextColumn("Project"),
                "cancer_type": st.column_config.TextColumn("Cancer Type"),
                "tumor_pos": st.column_config.NumberColumn("Tumor +", format="%d"),
                "tumor_n": st.column_config.NumberColumn("Tumor N", format="%d"),
                "tumor_pct": st.column_config.NumberColumn("Tumor %", format="%.1f%%"),
                "tumor_or": st.column_config.NumberColumn("Tumor OR"),
                "tumor_fdr": st.column_config.NumberColumn("Tumor p_FDR"),
                "blood_pos": st.column_config.NumberColumn("Blood +", format="%d"),
                "blood_n": st.column_config.NumberColumn("Blood N", format="%d"),
                "blood_pct": st.column_config.NumberColumn("Blood %", format="%.1f%%"),
                "blood_or": st.column_config.NumberColumn("Blood OR"),
                "blood_fdr": st.column_config.NumberColumn("Blood p_FDR"),
                "both_pos": st.column_config.NumberColumn("Both +", format="%d"),
                "blood_only": st.column_config.NumberColumn("Blood Only", format="%d"),
                "tumor_only": st.column_config.NumberColumn("Tumor Only", format="%d"),
                "paired_n": st.column_config.NumberColumn("Paired N", format="%d"),
            },
        )
        st.download_button(
            "Download cancer detection & enrichment CSV",
            data=cancer_view[cancer_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{slug}_cancer_detection.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Tab 3: Tissue / Sample-Type Detection
    # ------------------------------------------------------------------
    with tab_tissue:
        ptn = ct["paired_tn_summary"]
        st.write(
            f"Paired tumor vs matched solid-tissue-normal comparison ({ptn['n_paired']:,} donors with both): "
            f"detected in {ptn['pct_tumor']:.1f}% of tumors vs {ptn['pct_normal']:.1f}% of matched normal tissues "
            f"({ptn['both_pos']:,} both, {ptn['tumor_only']:,} tumor-only, {ptn['normal_only']:,} normal-only; "
            f"exact McNemar p = {format_pval(ptn['mcnemar_p'])})."
        )

        cpm_parts = []
        if pd.notna(sp_info["median_cpm_tumor"]):
            cpm_parts.append(f"Tumor WGS: {sp_info['median_cpm_tumor']:.3g} CPM")
        if pd.notna(sp_info["median_cpm_blood"]):
            cpm_parts.append(f"Blood-normal WGS: {sp_info['median_cpm_blood']:.3g} CPM")
        if pd.notna(sp_info["median_cpm_solid_normal"]):
            cpm_parts.append(f"Solid normal WGS: {sp_info['median_cpm_solid_normal']:.3g} CPM")
        if cpm_parts:
            st.caption("Median non-zero Kraken abundance — " + "  |  ".join(cpm_parts))

        st.subheader("Detection by WGS Sample Type")
        st_df = ct["sample_type_df"]
        st_cols = ["sample_type", "n_samples", "sample_detections", "sample_pct", "n_donors", "donor_detections", "donor_pct"]
        st.dataframe(
            st_df[st_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "sample_type": st.column_config.TextColumn("Sample Type"),
                "n_samples": st.column_config.NumberColumn("Samples", format="%d"),
                "sample_detections": st.column_config.NumberColumn("Detected Samples", format="%d"),
                "sample_pct": st.column_config.NumberColumn("% Samples", format="%.2f%%"),
                "n_donors": st.column_config.NumberColumn("Donors", format="%d"),
                "donor_detections": st.column_config.NumberColumn("Detected Donors", format="%d"),
                "donor_pct": st.column_config.NumberColumn("% Donors", format="%.2f%%"),
            },
        )

        st.subheader("Detection by Cancer x Sample Type")
        only_pos_cxs = st.checkbox("Only show groups with >= 1 detection", value=True, key="cxs_nonzero")
        cxs = ct["cancer_x_sampletype_df"]
        if only_pos_cxs:
            cxs = cxs[cxs["detections"] > 0]

        cxs_cols = ["project_id_short", "cancer_type", "sample_type_label", "detections", "n_samples", "pct_detected"]
        st.dataframe(
            cxs[cxs_cols],
            width="stretch",
            hide_index=True,
            height=380,
            column_config={
                "project_id_short": st.column_config.TextColumn("Project"),
                "cancer_type": st.column_config.TextColumn("Cancer Type"),
                "sample_type_label": st.column_config.TextColumn("Sample Type"),
                "detections": st.column_config.NumberColumn("Detections", format="%d"),
                "n_samples": st.column_config.NumberColumn("Samples", format="%d"),
                "pct_detected": st.column_config.NumberColumn("% Detected", format="%.2f%%"),
            },
        )
        st.download_button(
            "Download Cancer x Sample Type breakdown CSV",
            data=ct["cancer_x_sampletype_df"][cxs_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{slug}_tissue_sampletype_detection.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Tab 4: Top Host Genes (DE & Cross-Species Specificity + Ranked Download)
    # ------------------------------------------------------------------
    with tab_genes:
        cohort_sp_idx = int(sp_info["tm_idx"]) if cohort == "tumor_matched" else int(sp_info["bd_idx"])
        if cohort_sp_idx < 0:
            other_label = "Blood-normal WGS → Tumor RNA" if cohort == "tumor_matched" else "Tumor WGS → Tumor RNA"
            st.info(
                f"{selected_species} did not meet the detection-rate threshold in the {COHORT_LABELS[cohort]} cohort. "
                f"Switch 'Host gene DE cohort' in the left sidebar to '{other_label}' to view its host gene DE profile."
            )
            return

        species_mtime = os.path.getmtime(os.path.join(DATA_DIR, f"{cohort}_species.csv.gz"))
        meta = cached_meta(cohort, species_mtime)
        auc_u8 = cached_auroc_u8(cohort, score_type)
        sp_meta_df = meta["species_df"]

        if exclude_center:
            ref_mask = ~sp_meta_df["flag_center_confounded"].to_numpy(dtype=bool)
        else:
            ref_mask = np.ones(len(sp_meta_df), dtype=bool)
        if score_type == "strat":
            ref_mask &= sp_meta_df["n_eligible_projects"].to_numpy() >= 1

        with st.spinner("Computing DE AUROC and cross-species specificity across all named genes..."):
            gdf = compute_species_gene_profile(
                auc_u8=auc_u8,
                meta=meta,
                sp_idx=cohort_sp_idx,
                ref_species_mask=ref_mask,
                score_type=score_type,
                min_gene_strata=min_gene_strata,
            )

        if gdf.empty:
            st.warning(
                f"No genes passed the current stratified project filter for {selected_species} in this cohort. "
                "Try lowering 'Min projects per gene' or switching to Pan-cancer ranking."
            )
            return

        gcol1, gcol2, gcol3 = st.columns([2.2, 1.3, 1.0])
        gene_sort = gcol1.selectbox(
            "Rank / view genes by",
            options=["up_de", "down_de", "up_spec", "down_spec", "abs_spec"],
            format_func=lambda k: {
                "up_de": "Top Upregulated (highest Gene AUROC)",
                "down_de": "Top Downregulated (lowest Gene AUROC)",
                "up_spec": "Most Specific Upregulated (Spec % Up, high DE)",
                "down_spec": "Most Specific Downregulated (Spec % Down, low DE)",
                "abs_spec": "Most Specific Either Direction (Spec % Abs)",
            }[k],
            key="sp_gene_sort",
        )
        gene_search = gcol2.text_input("Search gene symbol", value="", key="sp_gene_search")
        pc_only = gcol3.checkbox("Protein-coding only", value=False, key="sp_gene_pc")

        min_dev = 0.0
        if gene_sort in ("up_spec", "down_spec", "abs_spec"):
            min_dev = st.slider(
                "Minimum DE effect |Gene AUROC - 0.5| for specificity ranking",
                min_value=0.0,
                max_value=0.25,
                value=0.08,
                step=0.01,
                key="sp_min_dev",
                help="Focuses specificity sorting on meaningfully differentially expressed genes (e.g. 0.08 keeps AUROC >= 0.58 or <= 0.42).",
            )

        ranked_full = gdf.copy()
        if pc_only:
            ranked_full = ranked_full[ranked_full["GENETYPE"] == "protein-coding"]

        # Apply sorting for display & download
        if gene_sort == "up_de":
            ranked_view = ranked_full.sort_values(["gene_auroc", "spec_pct_up"], ascending=[False, False])
        elif gene_sort == "down_de":
            ranked_view = ranked_full.sort_values(["gene_auroc", "spec_pct_down"], ascending=[True, False])
        elif gene_sort == "up_spec":
            ranked_view = ranked_full[ranked_full["gene_auroc"] >= (0.5 + min_dev)].sort_values(
                ["spec_pct_up", "gene_auroc"], ascending=[False, False]
            )
        elif gene_sort == "down_spec":
            ranked_view = ranked_full[ranked_full["gene_auroc"] <= (0.5 - min_dev)].sort_values(
                ["spec_pct_down", "gene_auroc"], ascending=[False, True]
            )
        else:
            ranked_view = ranked_full[ranked_full["abs_auc_dev"] >= min_dev].sort_values(
                ["spec_pct_abs", "abs_auc_dev"], ascending=[False, False]
            )

        if gene_search.strip():
            ranked_view = ranked_view[ranked_view["SYMBOL"].str.contains(gene_search.strip(), case=False, na=False)]

        st.caption(
            f"Showing top {min(250, len(ranked_view)):,} of {len(ranked_view):,} matching genes "
            f"(full ranked list: {len(ranked_full):,} genes; specificity computed against up to {int(gdf['n_ref_organisms'].max()):,} reference organisms)."
        )

        g_cols = ["rank_up", "SYMBOL", "GENETYPE", "gene_auroc", "spec_pct_up", "spec_pct_down", "spec_pct_abs"]
        if score_type == "strat":
            g_cols.append("n_projects")
        g_cols.append("n_ref_organisms")

        st.dataframe(
            ranked_view[g_cols].head(250),
            width="stretch",
            hide_index=True,
            height=460,
            column_config={
                "rank_up": st.column_config.NumberColumn("DE Rank", format="%d"),
                "SYMBOL": st.column_config.TextColumn("Gene"),
                "GENETYPE": st.column_config.TextColumn("Gene Type"),
                "gene_auroc": st.column_config.NumberColumn("Gene AUROC", format="%.4f"),
                "spec_pct_up": st.column_config.NumberColumn("Spec % (Up)", format="%.1f%%"),
                "spec_pct_down": st.column_config.NumberColumn("Spec % (Down)", format="%.1f%%"),
                "spec_pct_abs": st.column_config.NumberColumn("Spec % (Abs)", format="%.1f%%"),
                "n_projects": st.column_config.NumberColumn("Projects", format="%d"),
                "n_ref_organisms": st.column_config.NumberColumn("Ref Orgs", format="%d"),
            },
        )

        dl1, dl2 = st.columns(2)
        dl_cols = ["rank_up", "SYMBOL", "gene_id", "GENETYPE", "gene_auroc", "spec_pct_up", "spec_pct_down", "spec_pct_abs"]
        if score_type == "strat":
            dl_cols.append("n_projects")
        dl_cols.append("n_ref_organisms")

        dl1.download_button(
            f"Download full DE-ranked gene list ({len(ranked_full):,} genes) CSV",
            data=ranked_full[dl_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{slug}_{cohort}_{score_type}_all_genes_ranked.csv",
            mime="text/csv",
        )
        if len(ranked_view) != len(ranked_full):
            dl2.download_button(
                f"Download current filtered/sorted view ({len(ranked_view):,} genes) CSV",
                data=ranked_view[dl_cols].to_csv(index=False).encode("utf-8"),
                file_name=f"{slug}_{cohort}_{score_type}_{gene_sort}.csv",
                mime="text/csv",
            )


def render_sidebar_citations():
    with st.sidebar:
        st.divider()
        st.markdown(
            """
            <div style="font-size:0.92rem;line-height:1.45;color:inherit;">
              <strong>Data sources &amp; citations:</strong>
              <ul style="margin:0.2rem 0 0 1.15rem;padding:0;">
                <li style="margin:0.15rem 0;">TCGA WGS microbial counts:
                  <a href="https://doi.org/10.1126/scitranslmed.ads6335" target="_blank">Ge et al., Sci. Transl. Med. 2025</a>
                </li>
                <li style="margin:0.15rem 0;">TCGA RNA-seq (Toil / Xena):
                  <a href="https://doi.org/10.1038/nbt.3772" target="_blank">Vivian et al., Nat. Biotechnol. 2017</a>;
                  <a href="https://doi.org/10.1038/s41587-020-0546-8" target="_blank">Goldman et al., Nat. Biotechnol. 2020</a>;
                  <a href="https://www.cancer.gov/tcga" target="_blank">TCGA Research Network</a>
                </li>
                <li style="margin:0.15rem 0;">Blood &amp; Disbiome body-site reference:
                  <a href="https://doi.org/10.1038/s41564-023-01350-w" target="_blank">Tan et al., Nat. Microbiol. 2023</a>
                </li>
                <li style="margin:0.15rem 0;">Known human pathogens:
                  <a href="https://czid.org/pathogen_list" target="_blank">CZ ID Pathogen List</a>
                  (<a href="https://doi.org/10.1093/gigascience/giaa111" target="_blank">Kalantar et al., GigaScience 2020</a>)
                </li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    with st.sidebar:
        mode = st.radio(
            "Input mode",
            options=["gene_list", "species"],
            format_func=lambda m: "Gene list → Organisms" if m == "gene_list" else "Species → Profile",
            horizontal=True,
            key="app_mode",
        )
        st.divider()

    if mode == "gene_list":
        render_gene_list_mode()
    else:
        render_species_mode()

    render_sidebar_citations()


if __name__ == "__main__":
    main()
