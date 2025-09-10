#### Basic Single-nuclei RNA-seq workflow ####
library(Seurat)
library(BPCells)
library(SeuratDisk)
library(sceasy)
library(zellkonverter)
library(dplyr)
library(readxl)
library(Matrix)
library(ggplot2)
setwd("/home/sotoscortex/Desktop/Team_Project/Kamath_Data")

donors <- read_xlsx("/home/sotoscortex/Downloads/41593_2022_1061_MOESM3_ESM.xlsx")

neuro_metadata <- "/home/sotoscortex/Desktop/Team_Project/Kamath_Data/METADATA_PD.tsv"
external_metadata <- read.delim(neuro_metadata, sep = "\t", header = TRUE)
external_metadata <- external_metadata[-1, ]

#### Data formatting and preparation ####
neuro_data <- import_matrix_market_10x("./OriginalData/")
write_matrix_dir(mat = neuro_data, dir = "./test_bpcell/kamath_raw_counts")

bp_neuro <- open_matrix_dir(dir = "./test_bpcell/kamath_raw_counts/")

# Get the barcodes from your filtered BPCells matrix
cell_barcodes_from_matrix <- colnames(bp_neuro)
head(cell_barcodes_from_matrix)

# Check how many of the cells in our matrix have corresponding metadata entries.
matching_barcodes <- intersect(cell_barcodes_from_matrix, external_metadata$NAME)

cat("Number of cells in the matrix:", length(cell_barcodes_from_matrix), "\n")
cat("Number of cells in the metadata:", nrow(external_metadata), "\n")
cat("Number of matching barcodes:", length(matching_barcodes), "\n")

metad <- external_metadata[external_metadata$NAME %in% matching_barcodes, ]
rownames(metad) <- metad$NAME

init_object <- CreateSeuratObject(counts = bp_neuro, project = "kamath_metanal")

init_object[["percent.mt"]] <- PercentageFeatureSet(init_object, pattern = "^MT-")

# Incorporate the edited metadata to the Seurat object
neuro_complete <- AddMetaData(
  object = init_object,
  metadata = metad
)

# Now, apply the cell-level QC filters
seurat_filtered <- subset(neuro_complete, subset =
                            nFeature_RNA > 500 &
                            nFeature_RNA < 12000 &
                            percent.mt < 10
)

# Check the number of cells remaining
cat("Number of cells after filtering:", ncol(seurat_filtered), "\n")

# Plot the read counts
p0 <- plot_read_count_knee(reads_per_cell, cutoff = 1e3)

# Plot the number of features (genes) per donor
p1 <- VlnPlot(neuro_complete,
              features = "nFeature_RNA",
              group.by = "donor_id",
              pt.size = 0) + # Set to 0 to hide individual dots
  NoLegend() +
  labs(title = "Genes per Cell, by Donor",
       x = "Donor",
       y = "Number of Genes Detected")

p1 <- p1 + geom_boxplot(width = 0.2, fill = "white") +
  labs(title = "Number of Genes per Cell, by Donor",
       x = "Donor",
       y = "Number of Genes Detected") +
  NoLegend()

# Plot the number of UMIs per donor
p2 <- VlnPlot(seurat_filtered,
              features = "nCount_RNA",
              group.by = "donor_id",
              pt.size = 0) +
  NoLegend() +
  labs(title = "UMIs per Cell, by Donor",
       x = "Donor",
       y = "Number of UMIs")

p2 <- p2 + geom_boxplot(width = 0.2, fill = "white") + scale_y_log10() +
  labs(title = "Number of Genes per Cell, by Donor",
       x = "Donor",
       y = "Number of UMIs (Log10 Scale)") +
  NoLegend()

# Plot the mitochondrial genes percentage
p3 <- ggplot(neuro_complete@meta.data, aes(x = percent.mt)) +
  geom_histogram(binwidth = 0.5, fill = "gold", color = "black") +
  labs(title = "Histogram of Mitochondrial Gene Percentage",
       x = "Percentage",
       y = "Number of Cells") +
  theme_classic() +
  geom_vline(xintercept = 10, linetype = "dashed", color = "red") # THRESHOLD OF 10%

# Plot comparison of features and mitochondrial percentage
p4 <- FeatureScatter(neuro_complete, feature1 = "nCount_RNA", feature2 = "percent.mt", group.by = "donor_id")
p5 <- FeatureScatter(neuro_complete, feature1 = "nCount_RNA", feature2 = "nFeature_RNA", group.by = "donor_id")

# Calculate the number of cells each gene is detected in
n_cells_per_gene <- rowSums(neuro_complete[["RNA"]]$counts > 0)
gene_stats_df <- data.frame(
  gene = names(n_cells_per_gene),
  n_cells = n_cells_per_gene
)

# Filter for genes detected in less than 3 cells
genes_lt_10_cells <- subset(gene_stats_df, n_cells < 3)
list_of_genes <- genes_lt_10_cells$gene
cat("Found", length(list_of_genes), "genes that are detected in less than 3 cells.\n\n")
cat("Example of the first 20 genes in this list:\n")
print(head(list_of_genes, 20))

p6 <- ggplot(gene_stats_df, aes(x = n_cells + 1)) +
  geom_histogram(bins = 100, fill = "dodgerblue", color = "black") +
  scale_x_log10() +
  labs(
    title = "Distribution of Gene Detection Across Cells",
    x = "Number of Cells Gene is Detected In (Log Scale + 1)",
    y = "Number of Genes"
  ) +
  # This vertical line shows where the filter is applied
  geom_vline(xintercept = 3 + 1, color = "red", linetype = "dashed", size = 1) +
  theme_classic()




# Convert the Seurat object directly to an h5ad file
# The function automatically recognizes the input is a Seurat object.
sceasy::convertFormat(brain, from="seurat", to="anndata", outFile='kamath_ready.h5ad')

# 2. Create a new assay in the old format. We will NOT overwrite the original.
#    We are converting the Assay5 object to the older 'Assay' class.
seurat_filtered[["RNA_compat"]] <- as(seurat_filtered[["RNA"]], "Assay")

# 3. Temporarily set the default assay to our new, compatible one
DefaultAssay(so_v5) <- "RNA_compat"

# 2. Define the base name for your output files
output_filename_base <- "my_project_all_donors_processed"
h5seurat_path <- paste0(output_filename_base, ".h5seurat")
h5ad_path <- paste0(output_filename_base, ".h5ad")

# 3. Save the Seurat object to the intermediate .h5seurat format
cat("Step 1: Saving to .h5seurat format...\n")
SaveH5Seurat(seurat_filtered, filename = h5seurat_path, overwrite = TRUE)

# 4. Convert the .h5seurat file to the final .h5ad format for Scanpy
cat("Step 2: Converting to .h5ad format...\n")
Convert(h5seurat_path, dest = "h5ad", overwrite = TRUE)

# 5. (Optional but recommended) Clean up the intermediate .h5seurat file
cat("Step 3: Cleaning up intermediate file...\n")
file.remove(h5seurat_path)

cat("\nProcess complete.\n")
cat("Your entire dataset has been successfully saved to a single file:", h5ad_path, "\n")

brain <- NormalizeData(seurat_filtered, normalization.method = "LogNormalize")
brain <- FindVariableFeatures(brain)
brain <- ScaleData(brain)
brain <- RunPCA(brain)

brain <- FindNeighbors(brain, dims = 1:30, reduction = "pca")
brain <- FindClusters(brain, resolution = 2, cluster.name = "unintegrated_clusters")


brain <- RunUMAP(brain, dims = 1:30, reduction = "pca", reduction.name = "umap.unintegrated")
