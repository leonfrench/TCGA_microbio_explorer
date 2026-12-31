# TCGA Microbiome Explorer

Streamlit web application for exploring refactored TCGA WGS Kraken x RSEM microbial-host associations in two directions:

## Mode 1: Gene list -> Organisms

- Paste any human gene list (HGNC symbols or Ensembl IDs; defaults to a 16-gene Porphyromonas gingivalis tumor signature) at the top of the left sidebar, followed directly by an optional background genes text box (defaults to all named expressed genes).
- Separate radio buttons for cohort (`Tumor WGS -> Tumor RNA` vs `Blood-normal WGS -> Tumor RNA`) and gene ranking basis (within-project stratified vs pan-cancer), checkboxes to restrict tested organisms to CZ ID known human pathogens and/or Tan healthy-blood human-associated species (Table S2), and collapsed organism QC filters.
- Ranks tested organisms highest AUROC first (`% Detected`, `AUROC`, `p`, `p_FDR`, `Rank%`, detections, projects, top project code & full name, Center V, CZ ID / Tan et al. 2023 & Disbiome body-site marker columns, and background genes), summarizes species enrichment across the reference studies, exports CSV, and displays a Top 20 Enriched Organisms x Query Genes heatmap.

## Mode 2: Species -> Profile

- Pick any of 2,899 TCGA organisms (type-to-search dropdown, optional CZ ID pathogen filter; defaults to Porphyromonas gingivalis).
- **Co-occurring Organisms**: Exact pairwise Jaccard, PMI, odds ratio, hypergeometric p / BH FDR, and overlap percentages across Tumor WGS, Blood-normal WGS, All Tissue (Non-blood) WGS, or all 5,734 TCGA WGS samples, with CZ ID / Tan et al. annotations and CSV export.
- **Cancer Detection (Tumor & Blood)**: Donor-level prevalence and one-sided Fisher exact enrichment across all TCGA cancer types in both Tumor WGS (2,468 donors) and Blood-normal WGS (1,989 donors, strictly `blood_derived_normal`), grouped Tumor vs Blood bar chart, and paired blood-vs-tumor donor concordance across 1,975 paired donors.
- **Tissue / Sample-Type Detection**: Detection across all 6 TCGA WGS sample types (Primary Tumor, Solid Tissue Normal, Metastatic, Blood Derived Normal, Peripheral Blood Cancer / LAML, Recurrent Tumor), paired tumor vs matched solid-tissue-normal exact McNemar test, median non-zero CPM, and full Cancer x Sample Type breakdown CSV.
- **Top Host Genes (DE & Specificity)**: Full-transcriptome (~18k–21.5k named genes) host DE (stage-1 Gene AUROC) paired with exact on-the-fly cross-species specificity percentiles (`Spec % Up`, `Spec % Down`, `Spec % Abs`), sortable by DE or specificity with a minimum DE threshold, gene search, protein-coding filter, and full ranked CSV download.

## GitHub-Friendly Data Footprint

All data files live under `data/` and every file is below GitHub's 50 MB warning limit (no Git LFS required; total 118.1 MB):

| File | Size | Contents |
|---|---:|---|
| `encoding_config.json` | <0.01 MB | Arcsinh quantization parameters (`scale=0.08`, `bins=120`, `nan=255`) |
| `wgs_samples.csv.gz` | 0.05 MB | 5,734 TCGA WGS sample metadata records (donor, project, sample type, center) |
| `wgs_species.csv.gz` | 0.07 MB | 2,899 union species with CZ ID / Tan et al. markers and median non-zero CPMs |
| `wgs_detect_bits.npy.xz` | 0.42 MB | Bit-packed 5,734 x 2,899 binary WGS detection matrix |
| `tumor_matched_genes.csv.gz` | 0.29 MB | 21,551 unique named expressed genes |
| `tumor_matched_species.csv.gz` | 0.03 MB | 974 tumor-matched organisms with QC & pathogen/body-site markers |
| `tumor_matched_strat_n_strata.npy.xz` | 0.58 MB | Per-(species, gene) count of contributing TCGA projects |
| `tumor_matched_strat_auroc.npy.xz` | 14.36 MB | Within-project stratified AUROC matrix (974 x 21,551, arcsinh uint8) |
| `tumor_matched_pan_auroc.npy.xz` | 15.61 MB | Pan-cancer AUROC matrix (974 x 21,551, arcsinh uint8) |
| `blood_donor_genes.csv.gz` | 0.28 MB | 20,854 unique named expressed genes |
| `blood_donor_species.csv.gz` | 0.08 MB | 2,806 blood-derived-normal organisms with QC & markers |
| `blood_donor_strat_n_strata.npy.xz` | 1.22 MB | Per-(species, gene) count of contributing TCGA projects |
| `blood_donor_strat_auroc.npy.xz` | 40.77 MB | Within-project stratified AUROC matrix (2,806 x 20,854, arcsinh uint8) |
| `blood_donor_pan_auroc.npy.xz` | 44.32 MB | Pan-cancer AUROC matrix (2,806 x 20,854, arcsinh uint8) |

## Running Locally

```bash
cd refactor/webapp
pip install -r requirements.txt
streamlit run app.py
```

Or using the existing local `HBA_enrichment_app` conda environment:

```bash
/Users/leon/miniforge3/envs/HBA_enrichment_app/bin/streamlit run /Users/leon/projects/TCGA/refactor/webapp/app.py
```

## Deploying to GitHub & Streamlit Community Cloud

1. Push `refactor/webapp/` (including `data/`) to a GitHub repository. All files are under 50 MB so a standard `git push` works without Git LFS.
2. On [Streamlit Community Cloud](https://share.streamlit.io/), point a new app to that repository with main file path `app.py` (or `refactor/webapp/app.py` if pushing the full `refactor/` directory).

## Data Sources & Citations

- **TCGA WGS microbial counts & sample metadata**: Ge Y, Lu J, Puiu D, Revsine M, Salzberg SL. Comprehensive analysis of microbial content in whole-genome sequencing samples from The Cancer Genome Atlas project. *Science Translational Medicine*. 2025;17(814):eads6335. https://doi.org/10.1126/scitranslmed.ads6335
- **TCGA RNA-seq gene expression (UCSC Xena Toil recompute)**:
  - Vivian J, Rao AA, Nothaft FA, et al. Toil enables reproducible, open source, big biomedical data analyses. *Nature Biotechnology*. 2017;35(4):314–316. https://doi.org/10.1038/nbt.3772
  - Goldman MJ, Craft B, Hastie M, et al. Visualizing and interpreting cancer genomics data via the Xena platform. *Nature Biotechnology*. 2020;38(6):675–678. https://doi.org/10.1038/s41587-020-0546-8
  - The results shown here are in whole or part based upon data generated by the TCGA Research Network: https://www.cancer.gov/tcga.
- **Human blood & Disbiome body-site reference**: Tan CCS, Ko KKK, Chen H, et al. No evidence for a common blood microbiome based on a population study of 9,770 healthy humans. *Nature Microbiology*. 2023;8:973–985. https://doi.org/10.1038/s41564-023-01350-w (Supplementary Table 2: 117 decontaminated species detected in healthy human blood across 8,892 individuals with human-association and clinical blood-culture flags; Supplementary Table 7: originating human body-site mappings compiled from the Disbiome database across gut, oral, skin, genitourinary, respiratory, blood, eye, and breast niches).
- **Known human pathogen list**: Chan Zuckerberg ID (CZ ID) Pathogen List (https://czid.org/pathogen_list); Kalantar KL, Carvalho T, de Bourcy CFA, et al. IDseq—An open source cloud-based pipeline and analysis service for metagenomic pathogen detection and monitoring. *GigaScience*. 2020;9(10):giaa111. https://doi.org/10.1093/gigascience/giaa111

## Acknowledgments

Computational workflows, statistical verification scripts, the interactive Streamlit web application, and documentation were developed with significant assistance from Google Antigravity, with cloud execution of the upstream all-species x all-gene AUROC and specificity screens on Google Colab.
