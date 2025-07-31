import scanpy as sc
from scipy import sparse
import pandas as pd
import anndata as ad

class Clustering:
    def __init__(self, adata_path, latent_key="X_scVI"):
        """
        Initialize Clustering with an AnnData object using memory-efficient backed mode.
        Parameters:
        - adata_path: str, path to .h5ad file
        - latent_key: str, key in obsm to use as latent space (e.g. 'X_scVI', 'X_scANVI')
        """
        self.adata_path = adata_path
        self.latent_key = latent_key
        self.adata_latent = None
        
    def _load_latent_data(self):
        """Load only latent representation and obs data into memory."""
        # Open in backed mode (X stays on disk)
        adata_backed = sc.read_h5ad(self.adata_path, backed="r")
        print("Loaded (backed):", adata_backed)
        
        # Pull latent + obs into RAM and build a tiny AnnData
        latent = adata_backed.obsm[self.latent_key].copy()
        obs_df = adata_backed.obs.copy()
        adata_backed.file.close()  # Release file handle
        
        # Create small AnnData object with only latent data
        self.adata_latent = ad.AnnData(X=latent, obs=obs_df)
        print("In-memory object:", self.adata_latent)
        
    def compute_neighbors(self):
        """Compute neighbors graph on latent space."""
        if self.adata_latent is None:
            self._load_latent_data()
        sc.pp.neighbors(self.adata_latent, use_rep="X")
        
    def compute_umap(self):
        """Compute UMAP embedding."""
        if self.adata_latent is None:
            self._load_latent_data()
        sc.tl.umap(self.adata_latent)
        
    def run_leiden(self, resolution=0.1):
        """Run Leiden clustering, compute neighbors and UMAP."""
        if self.adata_latent is None:
            self._load_latent_data()
            
        # Compute neighbors and UMAP on latent space
        sc.pp.neighbors(self.adata_latent, use_rep="X")
        sc.tl.umap(self.adata_latent)
        sc.tl.leiden(self.adata_latent, resolution=resolution)
        
        return self.adata_latent
        
    def run_louvain(self, resolution=0.5):
        """Run Louvain clustering, compute neighbors and UMAP."""
        if self.adata_latent is None:
            self._load_latent_data()
            
        # Compute neighbors and UMAP on latent space
        sc.pp.neighbors(self.adata_latent, use_rep="X")
        sc.tl.umap(self.adata_latent)
        sc.tl.louvain(self.adata_latent, resolution=resolution)
        
        return self.adata_latent
        
    def plot_umap(self, color_keys=["leiden"], wspace=0.4):
        """Plot UMAP colored by given obs keys."""
        if self.adata_latent is None:
            print("No clustering data available. Run clustering first.")
            return
            
        valid_keys = [key for key in color_keys if key in self.adata_latent.obs.columns]
        invalid_keys = [key for key in color_keys if key not in self.adata_latent.obs.columns]
        
        if invalid_keys:
            print(f"Warning: {invalid_keys} not found in adata.obs. Skipping.")
            
        if valid_keys:
            sc.pl.umap(self.adata_latent, color=valid_keys, wspace=wspace)
            
    def save(self, out_path):
        """Save AnnData with clustering + UMAP results."""
        if self.adata_latent is None:
            print("No clustering data available. Run clustering first.")
            return
        self.adata_latent.write_h5ad(out_path)
        
    def save_to_original(self, compression="gzip"):
        """
        Save clustering and UMAP results back to the original file.
        WARNING: This loads the full original file into memory.
        """
        if self.adata_latent is None:
            print("No clustering data available. Run clustering first.")
            return
            
        print("Loading full original file into memory...")
        big = sc.read_h5ad(self.adata_path)
        
        # Copy clustering results
        for col in self.adata_latent.obs.columns:
            if col not in big.obs.columns or col in ["leiden", "louvain"]:
                big.obs[col] = self.adata_latent.obs[col].values
                
        # Copy UMAP if available
        if "X_umap" in self.adata_latent.obsm:
            big.obsm["X_umap"] = self.adata_latent.obsm["X_umap"]
            
        big.write_h5ad(self.adata_path, compression=compression)
        print(f"Results saved back to {self.adata_path}")

# Example usage:
# clustering = Clustering("../Data/our_output_data/control_nuclei_scvi_latent.h5ad")
# adata_leiden = clustering.run_leiden(resolution=1.0)
# clustering.plot_umap(color_keys=["leiden", "donor_id"])
# clustering.save("../Data/our_output_data/control_nuclei_scvi_leiden.h5ad")