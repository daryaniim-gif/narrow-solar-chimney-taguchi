# Narrow Vertical Solar Chimney: Analytical Model and Taguchi Ranking

Open-source Python implementation, benchmark verification datasets, Taguchi L16 orthogonal array outputs, and 64-run full-factorial diagnostics accompanying the manuscript:

> Daryani, M., & Kotov, E. V. (2026). *Narrow vertical solar chimney for passive room ventilation: Taguchi ranking of absorber height, air gap, and solar radiation*. Construction of Unique Buildings and Structures, 123(3).

**Authors:**
* Mohammad Daryani ([ORCID: 0000-0003-4079-3810](https://orcid.org/0000-0003-4079-3810)) — Advanced Engineering School, Peter the Great St. Petersburg Polytechnic University
* Evgeny Vladimirovich Kotov — Advanced Engineering School, Peter the Great St. Petersburg Polytechnic University

## Overview

This repository provides a steady-state, one-dimensional coupled thermal-network solver for a narrow vertical solar chimney (gap-to-height ratio $d/L_w \le 0.2$) based on the analytical formulations of Ong and Chow (2003) and Mathur et al. (2006). Running the script reproduces all numerical tables and figures in the manuscript and supplies supplementary diagnostics:

1. **Benchmark Verification (27 Cases):** Reproduction of the 27 theoretical benchmark cases from Mathur et al. (2006, Table 1), comparison against the corresponding experimental ACH column, regime splitting ($d/L_s \le 0.2$ vs. $d/L_s > 0.2$), bias correlation analysis, and a laminar-only Nusselt diagnostic matching Mathur et al. (2006, Appendix A).
2. **Taguchi L16 Orthogonal Array and Variance Decomposition:** Evaluation of 16 combinations of absorber height ($L_w \in \{800, 1000, 1200, 1500\}\text{ mm}$), equal air gap and inlet height ($d = z \in \{50, 80, 100, 150\}\text{ mm}$), and solar radiation intensity ($I \in \{250, 400, 550, 700\}\text{ W/m}^2$), including signal-to-noise (S/N) response tables, main-effects variance decomposition, and Rayleigh number regime checks.
3. **High-Level Corner Evaluation:** Direct solver evaluation of the upper-corner configuration ($L_w = 1500\text{ mm}$, $d = z = 150\text{ mm}$, $I = 700\text{ W/m}^2$).
4. **Full-Factorial Verification ($4^3 = 64$ Runs) and Elasticity Fit:** Complete orthogonal three-way variance decomposition of main effects and two-way/three-way interactions, out-of-sample additive model accuracy across all 48 unseen combinations, and range-independent log-log power-law elasticity exponents.

## Fixed Model Parameters

| Parameter | Symbol | Value | Unit |
| :--- | :---: | :---: | :---: |
| Chimney width | $W$ | 1.0 | m |
| Reference room volume | $V_{\text{room}}$ | 27.0 | $\text{m}^3$ |
| Ambient and room inlet temperature (Taguchi/factorial) | $T_a = T_r$ | 293.0 | K |
| Ambient wind velocity | $V_{\text{wind}}$ | 0.1 | m/s |
| Glass transmissivity / absorptivity / emissivity | $\tau, \alpha_g, \varepsilon_g$ | 0.84 / 0.06 / 0.90 | - |
| Absorber absorptivity / emissivity | $\alpha_w, \varepsilon_w$ | 0.95 / 0.95 | - |
| Discharge coefficient | $C_d$ | 0.57 | - |
| Mean air temperature approximation factor | $\gamma$ | 0.74 | - |
| Rear insulation thickness / thermal conductivity | $\Delta w_{\text{ins}}, k_{\text{ins}}$ | 0.05 / 0.04 | m, W/(m·K) |
| Indoor convective heat transfer coefficient | $h_i$ | 2.8 | $\text{W/(m}^2\text{·K)}$ |
| Temperature convergence tolerance | $\text{tol}$ | $10^{-3}$ | K |

## Summary of Key Reproduced Outputs

* **Verification vs. Mathur et al. (2006) Theoretical Benchmark (27 cases):** MAPE = 6.13%, max relative deviation = 12.59%, MBE = +0.220 ACH, $r^2 = 0.9803$, $R^2_{1:1} = 0.8921$. Restricting the convective correlation to the laminar-only branch (Appendix A of Mathur et al., 2006) reduces MAPE to 3.85% (max 8.41%, MBE = +0.055 ACH, $R^2_{1:1} = 0.9627$).
* **Comparison vs. Mathur et al. (2006) Experimental Column (27 cases):** MAPE = 17.58% (compared with 16.13% for the original theoretical column of Mathur et al., 2006).
* **Taguchi L16 Variance Decomposition:** $d = z$ contributes 67.95%, $I$ contributes 16.88%, $L_w$ contributes 14.24%, and the unmodeled residual accounts for 0.93% ($R^2 = 99.07\%$, $R^2_{\text{adj}} = 97.67\%$, $R^2_{\text{pred}} = 93.36\%$).
* **High-Level Corner Point ($1500\text{ mm}, 150\text{ mm}, 700\text{ W/m}^2$):** $Q = 0.04700\text{ m}^3/\text{s}$, $u_{\text{out}} = 0.3133\text{ m/s}$, $\text{ACH} = 6.27\text{ h}^{-1}$ (for $27\text{ m}^3$).
* **Full-Factorial 64-Run Decomposition:** Main effects contribute 60.11% ($d = z$), 19.39% ($I$), and 17.57% ($L_w$); total two-way and three-way interactions sum to 2.93%. Range-independent log-log elasticity fit yields $Q \propto L_w^{0.653}\,d^{0.713}\,I^{0.426}$ ($R^2_{\log} = 0.99805$).

## Repository Contents

* `solar_chimney_analysis.py`: Standalone Python script reproducing all calculations, CSV outputs (`data/`), and archival figures (`figures/`).
* `solar_chimney_analysis.ipynb`: Interactive Jupyter / Google Colab notebook version split into documented sections.
* `data/validation_27_cases.csv`: Full 27-case benchmark verification and experimental comparison dataset.
* `data/taguchi_L16_results.csv`: 16-run Taguchi L16 inputs, airflow outputs, S/N ratios, temperatures, and Rayleigh numbers.
* `data/full_factorial_64_runs.csv`: Complete 64-run factorial dataset and L16 additive out-of-sample predictions.
* `figures/Fig2_Validation_Updated.png` and `figures/Fig3_Main_Effects_SN.png`: Archival 300 DPI figures.
* `requirements.txt`, `CITATION.cff`, `LICENSE`, `.gitignore`: Reproducibility, citation, and licensing metadata.

## Computational Environment and Usage

The archival datasets and figures were generated with Python 3.13.18, NumPy 2.4.6, Pandas 2.2.3, SciPy 1.16.3, and Matplotlib 3.10.0.

```bash
git clone https://github.com/daryaniim-gif/narrow-solar-chimney-taguchi.git
cd narrow-solar-chimney-taguchi
pip install -r requirements.txt
python solar_chimney_analysis.py
```

Running `solar_chimney_analysis.py` writes the three CSV datasets into `data/` and the two 300 DPI PNG figures into `figures/`.

## License

This software and accompanying datasets are distributed under the MIT License. See `LICENSE` for details.

## Citation

If this code or dataset is used in academic work, please cite this repository (and its Zenodo archival release) together with the associated journal article. Structured citation metadata is provided in `CITATION.cff`.
