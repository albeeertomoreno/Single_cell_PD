import scvi
import scanpy as sc
import optuna
from sklearn.metrics import silhouette_score

class Integration:
    def __init__(self, adata_path, batch_key="donor_id", 
                 filter_column=None, allowed_values=None,
                 exclude_unknown=False, label_key="Cell_Type"):
        self.adata = sc.read_h5ad(adata_path)
        self.adata.obs_names_make_unique()
        self.adata.var_names_make_unique()
        self.batch_key = batch_key
        self.label_key = label_key

        if filter_column and allowed_values:
            initial_n = self.adata.n_obs
            self.adata = self.adata[self.adata.obs[filter_column].isin(allowed_values)].copy()
            print(f"Filtered {filter_column} to {allowed_values}. Remaining: {self.adata.n_obs}/{initial_n} cells")

        if exclude_unknown:
            before = self.adata.n_obs
            self.adata = self.adata[self.adata.obs[label_key] != "Unknown"].copy()
            print(f"Removed 'Unknown' in {label_key}: {before - self.adata.n_obs} cells removed")

    def objective(self, trial):
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        n_latent = trial.suggest_categorical("n_latent", [20, 35, 50])
        n_layers = trial.suggest_int("n_layers", 1, 3)
        n_hidden = trial.suggest_categorical("n_hidden", [32,64,128,256])

        scvi.model.SCVI.setup_anndata(self.adata, batch_key=self.batch_key)
        model = scvi.model.SCVI(
            self.adata,
            n_latent=n_latent,
            n_layers=n_layers,
            n_hidden=n_hidden,
            gene_likelihood="nb"
        )

        model.train(
            max_epochs=300,
            early_stopping=True,
            early_stopping_patience=20,
            check_val_every_n_epoch=5,
            plan_kwargs={"lr": lr}
        )

        latent = model.get_latent_representation()
        score = silhouette_score(latent, self.adata.obs[self.label_key])
        print(f"Trial {trial.number} - Score: {score:.4f} | lr: {lr:.5f}, latent: {n_latent}, layers: {n_layers}, hidden: {n_hidden}")
        return score
        

    def select_highly_variable_genes(self, n_top_genes=2000):
        sc.pp.highly_variable_genes(self.adata, flavor="seurat_v3", n_top_genes=n_top_genes)
        self.adata = self.adata[:, self.adata.var.highly_variable].copy()
        print(f"Subset to {self.adata.shape[1]} highly variable genes.")


    def run_optuna(self, n_trials=30):
        study = optuna.create_study(direction="maximize")
        study.optimize(self.objective, n_trials=n_trials)
        self.best_params = study.best_params
        print("Best hyperparameters:", self.best_params)
        return self.best_params

    def run_scvi(self, use_best_params=True):
        scvi.model.SCVI.setup_anndata(self.adata, batch_key=self.batch_key)

        if use_best_params and hasattr(self, "best_params"):
            model = scvi.model.SCVI(
                self.adata,
                n_latent=self.best_params["n_latent"],
                n_layers=self.best_params["n_layers"],
                n_hidden=self.best_params["n_hidden"],
                gene_likelihood="nb"
            )
            plan_kwargs = {"lr": self.best_params["lr"]}
        else:
            model = scvi.model.SCVI(
                self.adata,
                n_latent=30,
                n_layers=2,
                n_hidden=128,
                gene_likelihood="nb"
            )
            plan_kwargs = {}

        model.train(
            max_epochs=600,
            early_stopping=True,
            early_stopping_patience=30,
            check_val_every_n_epoch=5,
            plan_kwargs=plan_kwargs
        )

        self.adata.obsm["X_scVI"] = model.get_latent_representation()
        return self.adata

    def run_scanvi(self, label_key="cell_type", unlabeled_category="Unknown"):
        """
        Run scANVI and store latent representation.

        Parameters:
        - label_key: str, key in adata.obs with cell labels
        - unlabeled_category: str, category for unlabeled cells
        """
        scvi.model.SCVI.setup_anndata(self.adata, batch_key=self.batch_key)
        scvi_model = scvi.model.SCVI(self.adata)
        scvi_model.train()

        scanvi_model = scvi.model.SCANVI.from_scvi_model(
            scvi_model, 
            unlabeled_category=unlabeled_category
        )
        scanvi_model.train()
        self.adata.obsm["X_scANVI"] = scanvi_model.get_latent_representation()
        return self.adata

    def save(self, out_path):
        """Save AnnData to disk."""
        self.adata.write_h5ad(out_path)
