import gzip
import os
import urllib.request
import numpy as np
import pandas as pd

HOST = "ftp.ncbi.nlm.nih.gov"
SERIES_PATH = "/geo/series/GSE99nnn/GSE99039/matrix/GSE99039_series_matrix.txt.gz"
ANNOT_PATH = "/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"


def download_if_missing(url_path, dest_path):
    if not os.path.exists(dest_path) or os.path.getsize(dest_path) < 10000:
        full_url = "https://" + HOST + url_path
        print(f"Downloading {os.path.basename(dest_path)}...")
        req = urllib.request.Request(full_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out:
            out.write(resp.read())


def load_gse99039(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    matrix_path = os.path.join(data_dir, "GSE99039_series_matrix.txt.gz")
    annot_path = os.path.join(data_dir, "GPL570.annot.gz")

    download_if_missing(SERIES_PATH, matrix_path)
    download_if_missing(ANNOT_PATH, annot_path)

    # 1. Parse sample metadata headers from Series Matrix
    sample_ids, titles, char_lines = [], [], []
    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lines.append([x.strip('"') for x in line.strip().split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break

    meta_rows = [{"sample_id": sid, "title": t} for sid, t in zip(sample_ids, titles)]
    for row_vals in char_lines:
        for i, val in enumerate(row_vals):
            if ":" in val:
                k, v = val.split(":", 1)
                meta_rows[i][k.strip().lower().replace(" ", "_")] = v.strip()

    pheno_df = pd.DataFrame(meta_rows).set_index("sample_id")
    pheno_df["batch_prefix"] = pheno_df["title"].str.split("_").str[0]

    # 2. Read expression table directly (skipping metadata header lines)
    print("Loading expression matrix...")
    expr_raw = pd.read_csv(
        matrix_path, sep="\t", comment="!", index_col=0, low_memory=False
    )
    expr_raw.index = expr_raw.index.astype(str).str.strip('"')
    expr_raw.columns = [c.strip('"') for c in expr_raw.columns]

    # 3. Parse GPL570 probe-to-gene symbol mapping (only 2 columns to save RAM)
    print("Mapping probes to Gene Symbols...")
    skip_rows = 0
    with gzip.open(annot_path, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if line.startswith("!platform_table_begin"):
                skip_rows = idx + 1
                break

    gpl_header = pd.read_csv(annot_path, sep="\t", skiprows=skip_rows, nrows=1).columns
    gene_col = [c for c in gpl_header if c.lower() == "gene symbol"][0]

    gpl = pd.read_csv(
        annot_path,
        sep="\t",
        skiprows=skip_rows,
        usecols=["ID", gene_col],
        dtype=str,
        low_memory=False,
    ).dropna()

    gpl = gpl[~gpl["ID"].str.startswith("!")]
    gpl["gene_symbol"] = gpl[gene_col].str.split(" /// ").str[0].str.strip()
    gpl = gpl[gpl["gene_symbol"] != ""]
    probe_map = gpl.set_index("ID")["gene_symbol"]

    # 4. Collapse probes to genes via median and transpose to (samples x genes)
    expr_genes = (
        expr_raw.join(probe_map, how="inner")
        .groupby("gene_symbol")
        .median()
        .T
        .astype(np.float32)
    )

    if expr_genes.max().max() > 50:
        expr_genes = np.log2(expr_genes + 1)

    return expr_genes, pheno_df


if __name__ == "__main__":
    X, meta = load_gse99039()
    print(f"\nSuccess! Expression matrix shape: {X.shape[0]} samples x {X.shape[1]} genes")
    print("Metadata columns:", meta.columns.tolist())
    for col in meta.columns:
        if col != "title":
            print(f"\n--- {col} ---")
            print(meta[col].value_counts().head(10))
