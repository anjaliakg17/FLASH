# FLASH: A Gradient-Free Method for Scalable and Robust Graph Condensation

---

## Repository Structure

```
.
├── Flash
├── requirements.txt
├── plots        
├── baselines/            # Baseline implementations (including MRGC)
└── README.md
```

---

## Installation

We recommend creating a fresh Python environment.

```bash
conda create -n flash python=3.10.11
conda activate flash

pip install -r requirements.txt
```

---

## Datasets

Download the required datasets and place them in the `dataset/` directory.

For experiments on perturbed graphs, we use the **MRGC** preprocessing pipeline and its predefined train/validation/test splits.

### Generating Perturbed Datasets

1. Use the MRGC pipeline provided in the `baselines/` directory.
2. Generate the perturbed datasets using the predefined splits.
3. Copy the generated dataset files into the `dataset/` directory.
4. Run FLASH on the generated datasets.

---

## Running FLASH

### Cora

```bash
python main.py \
    --target_size_frac 0.03 \
    --dataset cora \
    --nepochs 100 \
    --L 35 \
    --k 12
```

### CiteSeer

```bash
python main.py \
    --target_size_frac 0.03 \
    --dataset citeseer \
    --nepochs 100 \
    --L 35 \
    --k 12
```

---

## Important Arguments

| Argument | Description |
|----------|-------------|
| `--dataset` | Dataset name (e.g., `cora`, `citeseer`, `pubmed`) |
| `--target_size_frac` | Target condensation ratio |
| `--nepochs` | Number of training epochs |
| `--L` | Computation-tree depth |
| `--k` | Number of LSH hash functions |

---

