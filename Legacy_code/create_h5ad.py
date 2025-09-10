# loading the files
import dask.dataframe as dd
import pandas as pd

# Load df_filtered (Dask DataFrame)
df_filtered = dd.read_parquet("../data/df_PD_LBD_control_filtered.parquet")

# Load obs (Pandas DataFrame)
obs = pd.read_pickle("../PD_LBD_control_obs.pkl")
import os
import pandas as pd
import numpy as np
import dask
from tqdm import tqdm
from scipy import sparse
import anndata as ad
import tempfile
import shutil
import gc
import psutil

def create_h5ad_memory_safe(df_filtered, obs, output_file, max_memory_gb=32):
    """
    Memory-safe H5AD creation with incremental merging and memory monitoring.

    Parameters:
    -----------
    df_filtered : dask.DataFrame
        Long-format expression data with columns: barcode, gene_id, expression
    obs : pd.DataFrame
        Observation metadata with a 'barcode' column
    output_file : str
        Path to save the resulting .h5ad file
    max_memory_gb : float
        Maximum memory usage in GB before triggering garbage collection
    """
    print("Starting memory-safe streamed h5ad creation...")

    def check_memory():
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 ** 3)

    def force_cleanup():
        gc.collect()

    # Step 1: Extract unique genes and barcodes from filtered data
    print("Extracting unique gene and barcode identifiers from filtered data...")
    unique_genes = df_filtered["gene_id"].unique().compute().tolist()
    unique_barcodes = df_filtered["barcode"].unique().compute().tolist()
    gene_to_idx = {g: i for i, g in enumerate(unique_genes)}
    barcode_to_idx = {b: i for i, b in enumerate(unique_barcodes)}

    print(f"Extracted {len(unique_genes)} genes and {len(unique_barcodes)} barcodes.")

    # Step 2: Save sparse matrix chunks per partition
    temp_dir = tempfile.mkdtemp()
    temp_files = []

    print(f"Processing {df_filtered.npartitions} Dask partitions...")
    for i in tqdm(range(df_filtered.npartitions), desc="Processing partitions"):
        try:
            chunk = df_filtered.get_partition(i).compute()
            if len(chunk) > 0:
                chunk = chunk[
                    chunk["barcode"].isin(barcode_to_idx) &
                    chunk["gene_id"].isin(gene_to_idx)
                ]

                if len(chunk) > 0:
                    row_idx = chunk["barcode"].map(barcode_to_idx).values
                    col_idx = chunk["gene_id"].map(gene_to_idx).values
                    values = chunk["expression"].values

                    sparse_chunk = sparse.coo_matrix(
                        (values, (row_idx, col_idx)),
                        shape=(len(barcode_to_idx), len(gene_to_idx))
                    ).tocsr()

                    chunk_file = os.path.join(temp_dir, f"chunk_{i}.npz")
                    sparse.save_npz(chunk_file, sparse_chunk)
                    temp_files.append(chunk_file)

            del chunk
            if check_memory() > max_memory_gb:
                force_cleanup()
                print(f"Memory cleanup triggered after partition {i}")
        except Exception as e:
            print(f"Error processing partition {i}: {e}")
            continue

    print(f"Generated {len(temp_files)} sparse chunk files.")

    # Step 3: Merge sparse matrix chunks incrementally (memory-safe alternative)
    print("Merging sparse chunks incrementally (disk-safe)...")

    if not temp_files:
        raise ValueError("No valid chunks were created.")

    n_barcodes = len(barcode_to_idx)
    n_genes = len(gene_to_idx)
    final_matrix = sparse.csr_matrix((n_barcodes, n_genes), dtype=np.float32)

    for i, f in enumerate(tqdm(temp_files, desc="Merging chunks")):
        try:
            chunk_matrix = sparse.load_npz(f).tocsr()
            final_matrix = final_matrix + chunk_matrix
            del chunk_matrix
        except Exception as e:
            print(f"Warning: Could not load chunk {f}: {e}")
            continue

        if check_memory() > max_memory_gb:
            force_cleanup()
            print(f"Memory cleanup triggered during merging at chunk {i}")

    print("Matrix merging complete.")

    # Step 4: Build AnnData object
    print("Creating AnnData object...")
    obs_df = obs.set_index("barcode").reindex(unique_barcodes).fillna("Unknown").astype(str)
    var_df = pd.DataFrame(index=unique_genes)

    adata = ad.AnnData(X=final_matrix, obs=obs_df, var=var_df)

    del final_matrix, obs_df, var_df
    force_cleanup()

    print(f"Saving to: {output_file}")
    adata.write_h5ad(output_file)

    # Step 5: Cleanup
    print("Cleaning up temporary files...")
    shutil.rmtree(temp_dir)
    force_cleanup()

    print("Done! H5AD file created successfully.")
    print(f"Final matrix shape: {adata.shape}")
    print(f"Non-zero elements: {adata.X.nnz}")

    return adata
# run function
adata = create_h5ad_memory_safe(
    df_filtered=df_filtered,
    obs=obs,
    output_file="../data/PD_LBD_control_nuclei_labeled_for_scvi.h5ad"
)