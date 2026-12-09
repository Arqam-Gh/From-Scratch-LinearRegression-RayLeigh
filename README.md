# From-Scratch Linear Regression and the Rayleigh Quotient

Linear regression, PCA, LDA and spectral partitioning built from scratch in NumPy. Each result is checked against scikit-learn.

![Predicted vs actual mpg on the test set](figures/part_A/predicted_vs_actual.png)

```bash
git clone https://github.com/Arqam-Gh/From-Scratch-LinearRegression-RayLeigh.git
cd From-Scratch-LinearRegression-RayLeigh
pip install -r requirements.txt
cd src && jupyter notebook Part_A.ipynb
```

Your browser opens Jupyter. Run all cells. You should see a table where every solver reaches the same test R² of 0.7923.

## What is this project?

This repository shows how regression and eigenvalue methods work under the hood. It is for students and self-learners who want to read the math as plain code. It replaces one-line library calls with code you can read, run and change.

It has two notebooks:

- **Part A** predicts car fuel economy (mpg) with linear regression.
- **Part B** uses the Rayleigh quotient to build PCA, LDA and a graph partition on the Wine dataset.

## Key features

- Solves regression four ways: normal equations, QR, gradient descent, and scikit-learn. All four agree.
- Writes its own QR factorization (modified Gram-Schmidt) and back substitution.
- Shows why scaling matters. Gradient descent diverges on raw features and converges on standardized ones.
- Finds eigenvectors with power iteration and Rayleigh quotient iteration.
- Builds PCA, Fisher LDA and a spectral graph cut from those tools.
- Saves every plot to `figures/`.

## Prerequisites

- Python 3.9 or newer. Check with `python --version`.
- pip. Check with `pip --version`.

## Installation

```bash
git clone https://github.com/Arqam-Gh/From-Scratch-LinearRegression-RayLeigh.git
cd From-Scratch-LinearRegression-RayLeigh
pip install -r requirements.txt
```

To check it worked, run `python -c "import numpy, pandas, sklearn; print('ok')"`. It prints `ok`.

## Usage

Open a notebook from inside the `src` folder. The notebooks read data with paths like `../data/auto-mpg.csv`, so they must start there.

```bash
cd src
jupyter notebook Part_A.ipynb   # regression on car data
jupyter notebook part_B.ipynb   # PCA, LDA and spectral partition on wine data
```

The Wine dataset ships with scikit-learn. The car data is in `data/auto-mpg.csv`. You need no internet access.

## Results

| Part A: test set | MSE | R² |
|---|---|---|
| Normal equations | 10.60 | 0.7923 |
| QR | 10.60 | 0.7923 |
| Gradient descent | 10.60 | 0.7923 |
| scikit-learn | 10.60 | 0.7923 |

| Part B | Result |
|---|---|
| Top 3 PCA variance | 36.2%, 19.2%, 11.1% |
| PCA and LDA vs scikit-learn | direction match, \|cos\| = 1.0 |
| Spectral partition (k = 10) | 96.9% accuracy, 4 of 130 wrong |

## Figures

### Part A: regression

| Correlation heatmap | Residuals vs predicted |
|---|---|
| ![Correlation heatmap of the car features](figures/part_A/correlation_heatmap.png) | ![Residuals vs predicted mpg](figures/part_A/residuals_vs_predicted.png) |

| Gradient descent, standardized features | Gradient descent, raw features |
|---|---|
| ![Loss curves on standardized data for four learning rates](figures/part_A/gd_loss_standardized.png) | ![Loss curve on raw data](figures/part_A/gd_loss_raw.png) |

Standardized features let gradient descent converge fast. A learning rate above the threshold of 0.44 makes it diverge. Raw features force a tiny learning rate and a slow, poor fit.

### Part B: Rayleigh quotient

| Rayleigh quotients of random vectors | Quadratic accuracy near an eigenvector |
|---|---|
| ![Histogram of 10,000 Rayleigh quotients](figures/part_B/rayleigh_quotient_histogram.png) | ![Error shrinks with slope 2 on a log-log plot](figures/part_B/quadratic_accuracy.png) |

| Power iteration vs Rayleigh quotient iteration | PCA projection |
|---|---|
| ![Convergence of power iteration and Rayleigh quotient iteration](figures/part_B/power_rqi_convergence.png) | ![Wine data on the first two principal components](figures/part_B/pca_projection.png) |

| PCA vs LDA | Spectral partition |
|---|---|
| ![PCA vs LDA on the wine data](figures/part_B/pca_vs_lda.png) | ![Spectral partition of wine classes 0 and 1](figures/part_B/spectral_partition.png) |

## Examples

- `src/Part_A.ipynb` runs the full regression pipeline and plots the loss for four learning rates.
- `src/part_B.ipynb` plots Rayleigh quotients, power vs Rayleigh quotient iteration, and the PCA, LDA and spectral cut.
- `report/report.pdf` holds the derivations behind each step.

## Configuration

All seeds are fixed to `42`, so runs repeat exactly.

| Setting | Default | What it changes |
|---|---|---|
| `random_state` | `42` | The train/test split |
| `np.random.seed` | `42` | Random vectors and starting points |
| `test_size` | `0.2` | Share of data held out for testing |
| `n_iters` | `200` | Gradient descent steps in the loss plots |
| `k` | `10` | Neighbours in the graph for spectral partitioning |

## Project layout

```
data/       auto-mpg.csv
src/        Part_A.ipynb, part_B.ipynb
figures/    plots saved by the notebooks
report/     report.pdf with the math
```

## Troubleshooting

- **`FileNotFoundError: ../data/auto-mpg.csv`**: start Jupyter from the `src` folder, not the repo root.
- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` again.
- **`jupyter: command not found`**: run `python -m notebook`, or install it with `pip install jupyter`.

## Contributing

Fork the repo, make your change, and open a pull request. Run both notebooks top to bottom first to check nothing broke.

## Roadmap

- Move the shared functions out of the notebooks into a `.py` module.
- Add ridge regression.
- Out of scope: neural networks and other model types.

## License

MIT. See [LICENSE](LICENSE).
