# DSAI 490 – Assignment 1
## Representation Learning with Autoencoders (AE & VAE)

**Author:** Fares Wael Atef | **ID:** 202201260  
**Course:** DSAI 490 – Spring 2026  
**Dataset:** Medical MNIST (6 anatomical classes, 64×64 grayscale)

---

## Project Structure

```
assignment_1_GENZ/
├── data/
│   ├── raw/           ← Place Medical_MNIST.zip here (not tracked)
│   └── processed/     ← Extracted images at runtime (not tracked)
├── models/            ← Saved checkpoints at runtime (not tracked)
├── notebooks/
│   └── DSAI_490_Assignment1_AE_VAE.ipynb
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── model.py
│   └── train.py
├── tests/
│   ├── test_data_processing.py
│   └── test_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/fares-wael-atef/assignment_GENZ_1.git
cd assignment_GENZ_1
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
Upload `Medical_MNIST.zip` to your Google Drive (as required by the assignment),
or place it locally at `data/raw/Medical_MNIST.zip`.

---

## Running the Notebook

Open the experiment notebook in Jupyter or Google Colab:

```bash
jupyter notebook notebooks/DSAI_490_Assignment1_AE_VAE.ipynb
```

The notebook covers:
1. Dataset loading with `tf.data`
2. AE training (per anatomical class)
3. VAE training (per anatomical class)
4. Reconstruction analysis (AE vs VAE)
5. Denoising (σ = 0.3)
6. Latent space visualisation (PCA + t-SNE)
7. VAE sample generation & interpolation
8. Quantitative comparison (MSE table)

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Key Results

| Region     | AE MSE | VAE MSE |
|------------|--------|---------|
| AbdomenCT  | 0.0011 | 0.0030  |
| BreastMRI  | 0.0023 | 0.0033  |
| CXR        | 0.0069 | 0.0086  |
| ChestCT    | 0.0020 | 0.0032  |
| Hand       | 0.0068 | 0.0083  |
| HeadCT     | 0.0074 | 0.0093  |

The AE achieves lower reconstruction MSE in all regions. The VAE's KL
regularisation trades reconstruction fidelity for a structured, continuous
latent space that enables smooth interpolation and unconditional sample
generation.

---

## Technical Report

See `DSAI490_Assignment1_Fares_Wael_Atef_202201260.pdf` for the full 2-page
technical report including architecture diagrams, training curves, and analysis.
