import pandas as pd
import numpy as np
import os
import gzip

def read_tsv_gz(file_path, col_name):
    """
    Read a .tsv.gz file and return a DataFrame with a single named column.
    """
    with gzip.open(file_path, "rt") as f:
        return pd.read_csv(f, sep="\t", header=None, names=[col_name])

def read_gene_names(file_path):
    """
    Read gene names (second column) from a .tsv.gz file with 3 columns.
    """
    with gzip.open(file_path, "rt") as f:
        df = pd.read_csv(f, sep="\t", header=None)
        return df[0].tolist()  # column 1 = gene names


def stream_mtx_to_parquet_chunked(mtx_file, features_file, barcodes_file, output_prefix, chunk_size=1_000_000):
    """
    Stream a large .mtx file line by line and save non-zero entries as compressed Parquet chunks.
    This avoids loading the full matrix in memory.
    """

    # Load gene and barcode identifiers
    print(" Reading gene and barcode names...")
    gene_ids = read_gene_names(features_file)
    barcode_ids = read_tsv_gz(barcodes_file, "barcode")["barcode"].tolist()


    print(" Streaming .mtx file...")
    with open(mtx_file, "r") as f:
        # Skip Matrix Market header
        while True:
            line = f.readline()
            if not line.startswith("%"):
                break

        # Get matrix size info from the first non-comment line
        nrows, ncols, nnz = map(int, line.strip().split())
        print(f" Matrix dimensions: {nrows} rows, {ncols} cols, {nnz} non-zero entries")

        # Initialize chunk containers
        chunk_rows, chunk_cols, chunk_data = [], [], []
        chunk_id = 0

        # Process each entry
        for i, line in enumerate(f, 1):
            row_idx, col_idx, value = line.strip().split()
            chunk_rows.append(gene_ids[int(row_idx) - 1])
            chunk_cols.append(barcode_ids[int(col_idx) - 1])
            chunk_data.append(float(value))

            # Write chunk to file when reaching chunk size or last entry
            if i % chunk_size == 0 or i == nnz:
                df = pd.DataFrame({
                    "gene_id": chunk_rows,
                    "barcode": chunk_cols,
                    "expression": np.array(chunk_data, dtype=np.float32)
                })

                os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
                chunk_file = f"{output_prefix}_chunk_{chunk_id:04d}.parquet"
                df.to_parquet(chunk_file, compression="snappy", index=False)

                print(f" Saved chunk {chunk_id} with {len(df)} rows")

                # Reset for next chunk
                chunk_id += 1
                chunk_rows, chunk_cols, chunk_data = [], [], []

    print(" Finished converting to Parquet.")
