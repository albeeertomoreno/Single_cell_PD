# Proposal for an Improved Bioinformatic Analysis based on data from "Single-cell genomic profiling of human dopamine neurons identifies a population that selectively degenerates in Parkinson’s disease"

## Key Components

- **Importing data and QC**
- **Selection of highly variable genes**
- **Integration with scvi**
- **Data clustering**
- **Cluster annotation**
- **Preparing data for ML**
- **ML for classification**

## Project structure

    .
    ├── Legacy_Code/            # Depreciated code and notebooks
    ├── Notebooks/              # Jupyter notebooks that contain data analysis
    ├── R/
    |   ├── Seurat.R            # Script for importing and checking data
    ├── src/
    |   ├── _init_.py 
    │   ├── clustering.py       # Code for data clustering
    │   ├── integration.py      # Code for data integration
    │   ├── ml_task.py          # Code for ml experiments
    ├── .gitignore
    ├── single_cell_PD.yml      # Micromamba environment dependences to ensure reproducibility
    ├── README.md
    └── setup.py                # Package setup python script used for editable pip installation

## Installation

### 1. Prerequisites

**Micromamba:** Used for setting a reproducible python virtual environment

**Jupyter Lab or Jupyter Notebook:** Used to run all the notebooks containing the analyses  

**R:** Used to pre-process the data using Seurat_v5 and BPCells  

### 2. Clone the Repository

Clone the assignment repository to your local machine and cd into it.

git clone [[single_cell_PD](https://github.com/albeeertomoreno/Single_cell_PD.git)]

cd single_cell_PD

### 3. Setup the virtual conda/micromamba environment  

Create environment and activate the micromamba environment by:

micromamba env create -f single_cell_PD.yml

micromamba activate single_cell_PD  

python -m ipykernel install --user --name single_cell_PD --display-name "single cell PD"  

### 4. Install the project as editable package using pip configured by setup.py

pip install -e .

## Usage guidlines

1. Launch Jupyter Lab or Jupyter Notebook from the project's root directory while your micromamba environment is activated.

2. Navigate to the notebooks/ directory.

3. **Important:** Ensure that the notebooks you opened are using the correct single_cell_PD python kernel.

## System Specifications for Reproducibility

While the software environment is the most critical factor for reproducibility,
these hardware details are provided because the full analysis is memory intensive and requires a GPU.

### Hardware & OS Model

**RAM: 58.55 GiB**  

**GPU (Discrete): NVIDIA GeForce RTX 3050 Mobile**  

**CPU: AMD Ryzen 5 6600H (6 Cores, 12 Threads) @ up to 4.56 GHz**  

**Kernel: Linux 6.12.46-1-lts**  
