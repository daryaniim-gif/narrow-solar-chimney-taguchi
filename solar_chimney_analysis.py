"""
================================================================================
Narrow Vertical Solar Chimney: Steady-State Analytical Model, Verification,
Taguchi L16 Analysis, and Full-Factorial Interaction Assessment
================================================================================
Reproduces:
  1. The 27 benchmark cases from Mathur et al. (2006) Table 1 (both theoretical
     and experimental ACH columns), including bias diagnostics and regime split.
  2. The 16 Taguchi L16 runs (Table 2), S/N response table (Table 3), and
     main-effects variance decomposition (Table 4).
  3. Exact evaluation of the high-level corner point (Lw=1.5 m, d=z=0.15 m,
     I=700 W/m^2).
  4. Complete 64-run full-factorial (4^3) variance decomposition, out-of-sample
     additive prediction check, Rayleigh number regime diagnostics, and
     range-independent log-log elasticity analysis.
  5. Publication-ready figures (figures/Fig2_Validation_Updated.png and
     figures/Fig3_Main_Effects_SN.png) and CSV datasets in data/.

Authors: Mohammad Daryani, Evgeny Vladimirovich Kotov
License: MIT
================================================================================
"""

# %% [1] Imports & Computational Environment Metadata
import os
import sys
import platform
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

DATA_DIR = "data"
FIG_DIR = "figures"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 85)
print("PART 0: COMPUTATIONAL ENVIRONMENT & FIXED MODEL PARAMETERS")
print("=" * 85)
print(f"Python     : {sys.version.split()[0]} ({platform.system()} {platform.release()})")
print(f"NumPy      : {np.__version__}")
print(f"Pandas     : {pd.__version__}")
print(f"SciPy      : {scipy.__version__}")
print(f"Matplotlib : {matplotlib.__version__}")

# %% [2] Physical Constants and Fixed Parameters (Exact Manuscript Solver Inputs)
g = 9.81                    # Gravitational acceleration [m/s^2]
sigma = 5.67e-8             # Stefan-Boltzmann constant [W/(m^2 K^4)]

# Optical & radiative properties (Mathur et al., 2006 Nomenclature)
tau = 0.84                  # Glass transmissivity [-]
alpha_g = 0.06              # Glass absorptivity [-]
eps_g = 0.90                # Glass emissivity [-]
alpha_w = 0.95              # Absorber wall absorptivity [-]
eps_w = 0.95                # Absorber wall emissivity [-]

# Geometric & flow parameters
width = 1.0                 # Chimney width W [m]
Cd = 0.57                   # Discharge coefficient [-] (Anderson, 1995)
gamma = 0.74                # Mean air temperature approximation coefficient [-] (Ong & Chow, 2003)
room_volume = 27.0          # Reference room volume for ACH [m^3]

# Back insulation & external wind heat transfer
delta_ins = 0.05            # Rear EPS insulation thickness [m]
k_ins = 0.04                # Thermal conductivity of rear EPS insulation [W/(m K)]
h_i = 2.8                   # Indoor convective heat transfer coefficient [W/(m^2 K)]
U_b = 1.0 / (1.0 / h_i + delta_ins / k_ins)  # Overall back-loss coefficient [W/(m^2 K)]

V_wind = 0.1                # Ambient wind velocity [m/s] (shielded condition <= 0.1 m/s)
h_wind = 5.7 + 3.8 * V_wind # External wind convection coefficient [W/(m^2 K)]

T_a_taguchi = 293.0         # Ambient temperature for Taguchi & factorial runs [K]
T_r_taguchi = 293.0         # Room inlet air temperature for Taguchi & factorial runs [K]
SOLVER_TOL = 1e-3           # Temperature convergence criterion [K]
SOLVER_MAX_ITER = 100       # Maximum iterations [-]

print(f"\nFixed inputs: W={width} m, V_room={room_volume} m^3, T_a=T_r={T_a_taguchi} K, "
      f"V_wind={V_wind} m/s (h_wind={h_wind:.2f} W/m^2K), U_b={U_b:.4f} W/m^2K, "
      f"Cd={Cd}, gamma={gamma}, tol={SOLVER_TOL} K")


# %% [3] Thermophysical Properties & Heat Transfer Correlations
def air_density(T):
    """Density of air [kg/m^3], T in K (Mathur et al., 2006 Appendix A)."""
    return 1.1614 - 0.00353 * (T - 300.0)


def air_viscosity(T):
    """Dynamic viscosity of air [Pa s], T in K (Mathur et al., 2006 Appendix A)."""
    return (1.846 + 0.00472 * (T - 300.0)) * 1e-5


def air_conductivity(T):
    """Thermal conductivity of air [W/(m K)], T in K (Mathur et al., 2006 Appendix A)."""
    return 0.0263 + 0.000074 * (T - 300.0)


def air_specific_heat(T):
    """Specific heat at constant pressure [J/(kg K)], T in K (Mathur et al., 2006 Appendix A)."""
    return (1.007 + 0.00004 * (T - 300.0)) * 1000.0


def air_beta(T):
    """Volumetric thermal expansion coefficient [1/K], T in K."""
    return 1.0 / T


def nusselt_and_rayleigh_vertical_plate(T_surf, T_air, L_char, laminar_only=False):
    """
    Natural convection Nusselt number (Churchill-Chu correlation for a vertical plate)
    and corresponding Rayleigh number evaluated at film temperature.
    If laminar_only=True, uses strictly the Ra < 1e9 branch as in Mathur et al. (2006) Appendix A.
    """
    T_film = (T_surf + T_air) / 2.0
    beta = air_beta(T_film)
    rho = air_density(T_film)
    mu = air_viscosity(T_film)
    k = air_conductivity(T_film)
    cp = air_specific_heat(T_film)

    nu = mu / rho
    alpha = k / (rho * cp)
    Pr = nu / alpha
    Gr = g * beta * abs(T_surf - T_air) * (L_char ** 3) / (nu ** 2)
    Ra = Gr * Pr

    if laminar_only or Ra < 1e9:
        Nu = 0.68 + (0.67 * (Ra ** 0.25)) / ((1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (4.0 / 9.0))
    else:
        Nu = (0.825 + (0.387 * (Ra ** (1.0 / 6.0))) / ((1.0 + (0.492 / Pr) ** (9.0 / 16.0)) ** (8.0 / 27.0))) ** 2
    return Nu, Ra


def h_convection(T_surf, T_air, L_char, laminar_only=False):
    """Convective heat transfer coefficient [W/(m^2 K)] and Rayleigh number."""
    Nu, Ra = nusselt_and_rayleigh_vertical_plate(T_surf, T_air, L_char, laminar_only=laminar_only)
    k = air_conductivity((T_surf + T_air) / 2.0)
    return Nu * k / L_char, Ra


def h_rad_wall_glass(T_w, T_g):
    """Radiative heat transfer coefficient between absorber wall and glass [W/(m^2 K)]."""
    num = sigma * (T_w ** 2 + T_g ** 2) * (T_w + T_g)
    den = 1.0 / eps_w + 1.0 / eps_g - 1.0
    return num / den


def h_rad_glass_sky(T_g, T_a):
    """Radiative heat transfer coefficient from glass to sky (Swinbank correlation) [W/(m^2 K)]."""
    T_sky = 0.0552 * (T_a ** 1.5)
    num = sigma * eps_g * (T_g + T_sky) * (T_g ** 2 + T_sky ** 2) * (T_g - T_sky)
    den = T_g - T_a
    if abs(den) < 1e-6:
        return 0.0
    return num / den


# %% [4] Core Steady-State Iterative Solver (Identical to Manuscript Solver)
def solve_solar_chimney(L_w, z, d, I_sol, T_a, T_r=None,
                        tol=SOLVER_TOL, max_iter=SOLVER_MAX_ITER,
                        W=width, laminar_only=False):
    """
    Solves coupled steady-state energy balances for glass (T_g), air stream (T_f),
    and absorber wall (T_w) via sequential linearization and matrix inversion.
    """
    if T_r is None:
        T_r = T_a

    A_w = W * L_w
    A_g = A_w
    A_i = W * z
    A_o = W * d
    Ar = A_o / A_i if A_i > 0 else 0.0
    L_s = L_w + z / 2.0

    S1 = alpha_g * I_sol
    S2 = tau * alpha_w * I_sol

    T_w = T_a + 20.0
    T_g = T_a + 10.0
    T_f = T_a + 5.0

    n_iter = 0
    for iteration in range(1, max_iter + 1):
        n_iter = iteration
        h_g, _ = h_convection(T_g, T_f, L_s, laminar_only=laminar_only)
        h_w, _ = h_convection(T_w, T_f, L_s, laminar_only=laminar_only)

        h_rwg = h_rad_wall_glass(T_w, T_g)
        h_rs = h_rad_glass_sky(T_g, T_a)
        U_t = h_wind + h_rs

        rho_f = air_density(T_f)
        delta_T = T_f - T_r
        if delta_T < 0.01:
            delta_T = 0.01
        m_dot = Cd * rho_f * A_o / np.sqrt(1.0 + Ar ** 2) * np.sqrt(2.0 * g * L_s * delta_T / T_r)

        cp_f = air_specific_heat(T_f)
        mcp_gamma = m_dot * cp_f / gamma

        a11 = h_g * A_g + h_rwg * A_w + U_t * A_g
        a12 = -h_g * A_g
        a13 = -h_rwg * A_w
        b1 = S1 * A_g + U_t * A_g * T_a

        a21 = h_g * A_g
        a22 = -(h_g * A_g + h_w * A_w + mcp_gamma)
        a23 = h_w * A_w
        b2 = -mcp_gamma * T_r

        a31 = -h_rwg * A_w
        a32 = -h_w * A_w
        a33 = h_w * A_w + h_rwg * A_w + U_b * A_w
        b3 = S2 * A_w + U_b * A_w * T_r

        A_mat = np.array([[a11, a12, a13],
                          [a21, a22, a23],
                          [a31, a32, a33]], dtype=float)
        b_vec = np.array([b1, b2, b3], dtype=float)

        try:
            T_g_new, T_f_new, T_w_new = np.linalg.solve(A_mat, b_vec)
        except np.linalg.LinAlgError:
            T_g_new, T_f_new, T_w_new = T_g, T_f, T_w

        err = max(abs(T_w_new - T_w), abs(T_g_new - T_g), abs(T_f_new - T_f))
        T_w, T_g, T_f = T_w_new, T_g_new, T_f_new
        if err < tol:
            break

    # Converged Rayleigh diagnostics (does not alter m_dot or T_f)
    _, Ra_g_final = h_convection(T_g, T_f, L_s, laminar_only=laminar_only)
    _, Ra_w_final = h_convection(T_w, T_f, L_s, laminar_only=laminar_only)

    rho_final = air_density(T_f)
    Q = m_dot / rho_final
    u_out = Q / A_o
    ACH = Q * 3600.0 / room_volume

    return {
        "Q": Q,
        "u_out": u_out,
        "ACH": ACH,
        "m_dot": m_dot,
        "T_w": T_w,
        "T_g": T_g,
        "T_f": T_f,
        "Ra_w": Ra_w_final,
        "Ra_g": Ra_g_final,
        "L_s": L_s,
        "n_iter": n_iter,
    }


# %% [5] PART 1: Benchmark Verification & Experimental Comparison (Mathur et al., 2006)
print("\n" + "=" * 85)
print("PART 1: BENCHMARK VERIFICATION (27 CASES, MATHUR ET AL., 2006 TABLE 1)")
print("=" * 85)

# (L_w [m], z [m], d [m], T_a_mid [K])
benchmark_cases = [
    (0.90, 0.10, 0.10, 299.0),
    (0.90, 0.10, 0.20, 298.0),
    (0.90, 0.10, 0.30, 295.0),
    (0.80, 0.20, 0.10, 298.5),
    (0.80, 0.20, 0.20, 303.0),
    (0.80, 0.20, 0.30, 301.0),
    (0.70, 0.30, 0.10, 301.0),
    (0.70, 0.30, 0.20, 297.0),
    (0.70, 0.30, 0.30, 298.5),
]
rad_levels = [300, 500, 700]

# Theoretical ACH column from Mathur et al. (2006) Table 1
MATHUR_THEO_ACH = {
    (0.90, 0.10, 0.10, 300): 2.497, (0.90, 0.10, 0.10, 500): 2.992, (0.90, 0.10, 0.10, 700): 3.125,
    (0.90, 0.10, 0.20, 300): 2.949, (0.90, 0.10, 0.20, 500): 3.392, (0.90, 0.10, 0.20, 700): 3.879,
    (0.90, 0.10, 0.30, 300): 2.704, (0.90, 0.10, 0.30, 500): 3.461, (0.90, 0.10, 0.30, 700): 3.671,
    (0.80, 0.20, 0.10, 300): 2.608, (0.80, 0.20, 0.10, 500): 3.067, (0.80, 0.20, 0.10, 700): 3.518,
    (0.80, 0.20, 0.20, 300): 3.633, (0.80, 0.20, 0.20, 500): 4.049, (0.80, 0.20, 0.20, 700): 4.688,
    (0.80, 0.20, 0.30, 300): 4.054, (0.80, 0.20, 0.30, 500): 4.895, (0.80, 0.20, 0.30, 700): 5.175,
    (0.70, 0.30, 0.10, 300): 2.406, (0.70, 0.30, 0.10, 500): 3.090, (0.70, 0.30, 0.10, 700): 3.524,
    (0.70, 0.30, 0.20, 300): 3.619, (0.70, 0.30, 0.20, 500): 4.205, (0.70, 0.30, 0.20, 700): 4.942,
    (0.70, 0.30, 0.30, 300): 4.173, (0.70, 0.30, 0.30, 500): 5.160, (0.70, 0.30, 0.30, 700): 5.810,
}

# Experimental ACH column from Mathur et al. (2006) Table 1
MATHUR_EXP_ACH = {
    (0.90, 0.10, 0.10, 300): 2.00,  (0.90, 0.10, 0.10, 500): 2.40, (0.90, 0.10, 0.10, 700): 2.662,
    (0.90, 0.10, 0.20, 300): 2.80,  (0.90, 0.10, 0.20, 500): 2.00, (0.90, 0.10, 0.20, 700): 3.73,
    (0.90, 0.10, 0.30, 300): 2.40,  (0.90, 0.10, 0.30, 500): 2.66, (0.90, 0.10, 0.30, 700): 2.93,
    (0.80, 0.20, 0.10, 300): 2.66,  (0.80, 0.20, 0.10, 500): 2.93, (0.80, 0.20, 0.10, 700): 4.00,
    (0.80, 0.20, 0.20, 300): 4.53,  (0.80, 0.20, 0.20, 500): 4.26, (0.80, 0.20, 0.20, 700): 3.73,
    (0.80, 0.20, 0.30, 300): 5.33,  (0.80, 0.20, 0.30, 500): 4.53, (0.80, 0.20, 0.30, 700): 5.33,
    (0.70, 0.30, 0.10, 300): 3.20,  (0.70, 0.30, 0.10, 500): 4.00, (0.70, 0.30, 0.10, 700): 4.40,
    (0.70, 0.30, 0.20, 300): 4.00,  (0.70, 0.30, 0.20, 500): 5.20, (0.70, 0.30, 0.20, 700): 5.20,
    (0.70, 0.30, 0.30, 300): 4.40,  (0.70, 0.30, 0.30, 500): 4.80, (0.70, 0.30, 0.30, 700): 5.60,
}

val_rows = []
for geom_idx, (L_w, z, d, T_a) in enumerate(benchmark_cases, start=1):
    for I_sol in rad_levels:
        res = solve_solar_chimney(L_w, z, d, I_sol, T_a, T_r=T_a, laminar_only=False)
        res_lam = solve_solar_chimney(L_w, z, d, I_sol, T_a, T_r=T_a, laminar_only=True)

        ach_ref = MATHUR_THEO_ACH[(L_w, z, d, I_sol)]
        ach_exp = MATHUR_EXP_ACH[(L_w, z, d, I_sol)]
        ach_calc = round(res["ACH"], 3)
        ach_lam = round(res_lam["ACH"], 3)

        bias_theo = ach_calc - ach_ref
        rel_err_theo = abs(bias_theo) / ach_ref * 100.0
        signed_rel_err_theo = bias_theo / ach_ref * 100.0
        rel_err_exp = abs(ach_calc - ach_exp) / ach_exp * 100.0
        L_s = res["L_s"]

        val_rows.append({
            "Geom_ID": geom_idx,
            "Lw_m": L_w,
            "z_m": z,
            "d_m": d,
            "Ls_m": L_s,
            "d_over_Lw": round(d / L_w, 4),
            "d_over_Ls": round(d / L_s, 4),
            "Narrow_d_Ls_le_0.2": (d / L_s) <= 0.2,
            "Ta_K": T_a,
            "I_Wm2": I_sol,
            "ACH_theo": ach_ref,
            "ACH_exp": ach_exp,
            "ACH_reproduced": ach_calc,
            "ACH_lam_only": ach_lam,
            "Bias_vs_Theo": round(bias_theo, 3),
            "Rel_Err_Theo_%": round(rel_err_theo, 2),
            "Signed_Rel_Err_Theo_%": round(signed_rel_err_theo, 2),
            "Rel_Err_Exp_%": round(rel_err_exp, 2),
            "Ra_w": res["Ra_w"],
        })

df_val = pd.DataFrame(val_rows)
df_val.to_csv(os.path.join(DATA_DIR, "validation_27_cases.csv"), index=False)


def compute_agreement_metrics(y_ref, y_pred, label=""):
    y_ref = np.asarray(y_ref, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_pred - y_ref
    abs_pct = np.abs(diff) / y_ref * 100.0
    mape = float(np.mean(abs_pct))
    max_ape = float(np.max(abs_pct))
    n_gt_10 = int(np.sum(abs_pct > 10.0))
    mbe = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    n_pos = int(np.sum(diff > 0))
    r_val = float(np.corrcoef(y_ref, y_pred)[0, 1])
    r2_corr = r_val ** 2
    r2_1to1 = float(1.0 - np.sum((y_ref - y_pred) ** 2) / np.sum((y_ref - np.mean(y_ref)) ** 2))

    print(f"\n--- {label} (n = {len(y_ref)}) ---")
    print(f"MAPE                        : {mape:.2f}%")
    print(f"Max Absolute % Error        : {max_ape:.2f}% (Cases > 10%: {n_gt_10}/{len(y_ref)})")
    print(f"Mean Bias Error (MBE)       : {mbe:+.3f} ACH (Positive bias: {n_pos}/{len(y_ref)})")
    print(f"RMSE                        : {rmse:.3f} ACH")
    print(f"Squared Correlation (r^2)   : {r2_corr:.4f}")
    print(f"Coeff. of Determination R^2 : {r2_1to1:.4f} (against y = x line)")
    return {"mape": mape, "max_ape": max_ape, "mbe": mbe, "r2_corr": r2_corr, "r2_1to1": r2_1to1}


m_all = compute_agreement_metrics(df_val["ACH_theo"], df_val["ACH_reproduced"],
                                  "All 27 Cases: Reproduced vs. Theoretical Benchmark")
df_narrow = df_val[df_val["Narrow_d_Ls_le_0.2"]]
df_wide = df_val[~df_val["Narrow_d_Ls_le_0.2"]]

compute_agreement_metrics(df_narrow["ACH_theo"], df_narrow["ACH_reproduced"],
                          "Narrow Subset (d/Ls <= 0.2): Reproduced vs. Theoretical")
compute_agreement_metrics(df_wide["ACH_theo"], df_wide["ACH_reproduced"],
                          "Wide Subset (d/Ls > 0.2): Reproduced vs. Theoretical")
compute_agreement_metrics(df_val["ACH_exp"], df_val["ACH_reproduced"],
                          "All 27 Cases: Reproduced vs. Experimental Column")
compute_agreement_metrics(df_val["ACH_exp"], df_val["ACH_theo"],
                          "All 27 Cases: Mathur Own Theoretical vs. Experimental Column")
compute_agreement_metrics(df_val["ACH_theo"], df_val["ACH_lam_only"],
                          "Diagnostic (Laminar-Only Nu as in Mathur App. A) vs. Theoretical")

w_theo = df_val.loc[df_val["Rel_Err_Theo_%"].idxmax()]
w_exp = df_val.loc[df_val["Rel_Err_Exp_%"].idxmax()]
print(f"\nMax deviation vs. Theoretical: Geom {int(w_theo['Geom_ID'])} "
      f"(Lw={w_theo['Lw_m']}, z={w_theo['z_m']}, d={w_theo['d_m']}, I={int(w_theo['I_Wm2'])}) -> "
      f"Theo={w_theo['ACH_theo']:.3f}, Calc={w_theo['ACH_reproduced']:.3f}, Err={w_theo['Rel_Err_Theo_%']:.2f}%")
print(f"Max deviation vs. Experimental: Geom {int(w_exp['Geom_ID'])} "
      f"(Lw={w_exp['Lw_m']}, z={w_exp['z_m']}, d={w_exp['d_m']}, I={int(w_exp['I_Wm2'])}) -> "
      f"Exp={w_exp['ACH_exp']:.3f}, Calc={w_exp['ACH_reproduced']:.3f}, Err={w_exp['Rel_Err_Exp_%']:.2f}%")

n_turb_val = int((df_val["Ra_w"] >= 1e9).sum())
print(f"Benchmark Ra_w range: {df_val['Ra_w'].min():.2e} to {df_val['Ra_w'].max():.2e} "
      f"({n_turb_val}/27 cases triggered turbulent Nu branch Ra >= 1e9)")

print("\nBias dependency check (Pearson r and p-value of Signed_Rel_Err_Theo_% & Bias_vs_Theo):")
for col in ["d_m", "Lw_m", "z_m", "d_over_Ls", "I_Wm2"]:
    r_c, p_c = stats.pearsonr(df_val[col], df_val["Signed_Rel_Err_Theo_%"])
    r_b, p_b = stats.pearsonr(df_val[col], df_val["Bias_vs_Theo"])
    print(f"  vs {col:<10}: Signed_Rel_Err r={r_c:+.3f} (p={p_c:.4f}) | Bias_ACH r={r_b:+.3f} (p={p_b:.4f})")

print("\nFull 27-case table saved to 'data/validation_27_cases.csv'.")


# %% [6] PART 2: Taguchi L16 Orthogonal Array, S/N Ratios, Rayleigh Check & ANOVA
print("\n" + "=" * 85)
print("PART 2: TAGUCHI L16 DESIGN, RAYLEIGH REGIME CHECK & ANOVA")
print("=" * 85)

L16_combinations = [
    (0.8, 0.05, 250), (0.8, 0.08, 400), (0.8, 0.10, 550), (0.8, 0.15, 700),
    (1.0, 0.05, 400), (1.0, 0.08, 250), (1.0, 0.10, 700), (1.0, 0.15, 550),
    (1.2, 0.05, 550), (1.2, 0.08, 700), (1.2, 0.10, 250), (1.2, 0.15, 400),
    (1.5, 0.05, 700), (1.5, 0.08, 550), (1.5, 0.10, 400), (1.5, 0.15, 250),
]

MANUSCRIPT_TABLE2_Q = [
    0.00861, 0.01618, 0.02152, 0.03144,
    0.01335, 0.01523, 0.02734, 0.03293,
    0.01703, 0.02622, 0.02001, 0.03233,
    0.02167, 0.02749, 0.02826, 0.03065,
]

l16_rows = []
for idx, (Lw, dz, I_sol) in enumerate(L16_combinations, start=1):
    res = solve_solar_chimney(Lw, dz, dz, I_sol, T_a=T_a_taguchi, T_r=T_r_taguchi)
    Q = res["Q"]
    sn = 20.0 * np.log10(Q)
    Ra_max = max(res["Ra_w"], res["Ra_g"])
    regime = "Turbulent (Ra>=1e9)" if Ra_max >= 1e9 else "Laminar (Ra<1e9)"

    l16_rows.append({
        "Run": idx,
        "Lw_mm": int(round(Lw * 1000)),
        "d_z_mm": int(round(dz * 1000)),
        "I_Wm2": I_sol,
        "d_over_Lw": round(dz / Lw, 4),
        "d_over_Ls": round(dz / res["L_s"], 4),
        "Q_m3s": Q,
        "Q_rounded": round(Q, 5),
        "u_out_ms": round(res["u_out"], 4),
        "ACH_1h": round(res["ACH"], 2),
        "SN_dB": round(sn, 2),
        "Tw_K": round(res["T_w"], 2),
        "Tg_K": round(res["T_g"], 2),
        "Tf_K": round(res["T_f"], 2),
        "Ra_w": res["Ra_w"],
        "Ra_g": res["Ra_g"],
        "Flow_Regime_Corr": regime,
    })

df_l16 = pd.DataFrame(l16_rows)
df_l16.to_csv(os.path.join(DATA_DIR, "taguchi_L16_results.csv"), index=False)

max_q_diff = np.max(np.abs(df_l16["Q_rounded"].values - np.array(MANUSCRIPT_TABLE2_Q)))
print(f"Table 2 reproduction check (max |Q_calc - Q_manuscript|): {max_q_diff:.6f} m^3/s -> "
      f"{'EXACT MATCH' if max_q_diff == 0 else 'CHECK!'}")
print(df_l16[["Run", "Lw_mm", "d_z_mm", "I_Wm2", "d_over_Lw", "Q_rounded", "ACH_1h", "SN_dB", "Ra_w", "Flow_Regime_Corr"]].to_string(index=False))

print("\n--- Response Table for S/N Ratios (Larger-is-better: 20*log10(Q)) ---")
sn_summary = {}
for col in ["Lw_mm", "d_z_mm", "I_Wm2"]:
    means = df_l16.groupby(col)["SN_dB"].mean()
    delta = float(means.max() - means.min())
    sn_summary[col] = (means.values, delta)

resp_df = pd.DataFrame({
    "Level": [1, 2, 3, 4],
    "Lw_SN": np.round(sn_summary["Lw_mm"][0], 2),
    "d_SN": np.round(sn_summary["d_z_mm"][0], 2),
    "I_SN": np.round(sn_summary["I_Wm2"][0], 2),
})
print(resp_df.to_string(index=False))
print(f"Delta -> Lw: {sn_summary['Lw_mm'][1]:.2f} | d: {sn_summary['d_z_mm'][1]:.2f} | I: {sn_summary['I_Wm2'][1]:.2f}")


def run_l16_anova(y_series, label=""):
    y = np.asarray(y_series, dtype=float)
    y_bar = float(np.mean(y))
    ss_tot = float(np.sum((y - y_bar) ** 2))

    ss_factors = {}
    for col in ["Lw_mm", "d_z_mm", "I_Wm2"]:
        lvl_means = pd.Series(y).groupby(df_l16[col].values).mean()
        ss_factors[col] = float(np.sum(4.0 * (lvl_means.values - y_bar) ** 2))

    ss_res = ss_tot - sum(ss_factors.values())
    df_fac, df_res, df_tot = 3, 6, 15
    ms_res = ss_res / df_res

    X_df = pd.get_dummies(df_l16[["Lw_mm", "d_z_mm", "I_Wm2"]].astype(str), drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(y)), X_df.values])
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    y_hat = H @ y
    resid = y - y_hat
    h_ii = np.diag(H)
    press = float(np.sum((resid / (1.0 - h_ii)) ** 2))

    r2 = (1.0 - ss_res / ss_tot) * 100.0
    r2_adj = (1.0 - (ss_res / df_res) / (ss_tot / df_tot)) * 100.0
    r2_pred = (1.0 - press / ss_tot) * 100.0

    print(f"\n--- L16 Main-Effects Variance Decomposition ({label}) ---")
    for col in ["Lw_mm", "d_z_mm", "I_Wm2"]:
        ss = ss_factors[col]
        ms = ss / df_fac
        f_stat = ms / ms_res
        contrib = ss / ss_tot * 100.0
        print(f"  {col:<8}: DF={df_fac}, SS={ss:.6f}, MS={ms:.6f}, Ratio(MS/MS_res)={f_stat:6.2f}, Contrib={contrib:5.2f}%")
    print(f"  Residual: DF={df_res}, SS={ss_res:.6f}, MS={ms_res:.6f}, Contrib={ss_res/ss_tot*100.0:5.2f}% (unmodeled interactions)")
    print(f"  Total   : DF={df_tot}, SS={ss_tot:.6f}")
    print(f"  S={np.sqrt(ms_res):.8f} | R-sq={r2:.2f}% | R-sq(adj)={r2_adj:.2f}% | R-sq(pred)={r2_pred:.2f}%")


run_l16_anova(df_l16["Q_rounded"], "Minitab Input: 5-decimal Q")
run_l16_anova(df_l16["Q_m3s"], "Full Floating-Point Q")


# %% [7] PART 3: High-Level Corner Evaluation
print("\n" + "=" * 85)
print("PART 3: HIGH-LEVEL CORNER RUN (Lw=1500 mm, d=z=150 mm, I=700 W/m^2)")
print("=" * 85)

corner_res = solve_solar_chimney(1.5, 0.15, 0.15, 700, T_a=T_a_taguchi, T_r=T_r_taguchi)

y_bar_l16 = float(df_l16["Q_m3s"].mean())
eff_Lw_1500 = float(df_l16[df_l16["Lw_mm"] == 1500]["Q_m3s"].mean()) - y_bar_l16
eff_d_150 = float(df_l16[df_l16["d_z_mm"] == 150]["Q_m3s"].mean()) - y_bar_l16
eff_I_700 = float(df_l16[df_l16["I_Wm2"] == 700]["Q_m3s"].mean()) - y_bar_l16
Q_pred_additive = y_bar_l16 + eff_Lw_1500 + eff_d_150 + eff_I_700

print(f"Exact Solver Q          : {corner_res['Q']:.5f} m^3/s")
print(f"Exact Solver u_out      : {corner_res['u_out']:.4f} m/s")
print(f"Exact Solver ACH (27m^3): {corner_res['ACH']:.2f} 1/h")
print(f"Exact Solver S/N        : {20*np.log10(corner_res['Q']):.2f} dB")
print(f"Temperatures            : Tw={corner_res['T_w']:.2f} K, Tg={corner_res['T_g']:.2f} K, Tf={corner_res['T_f']:.2f} K")
print(f"Rayleigh Numbers        : Ra_w={corner_res['Ra_w']:.3e}, Ra_g={corner_res['Ra_g']:.3e}")
print(f"L16 Additive Prediction : {Q_pred_additive:.5f} m^3/s (Error vs exact solver: {(Q_pred_additive - corner_res['Q'])/corner_res['Q']*100:+.2f}%)")


# %% [8] PART 4: Full Factorial (4^3 = 64 Runs) Interaction & Elasticity Analysis
print("\n" + "=" * 85)
print("PART 4: FULL FACTORIAL (64 RUNS) INTERACTION DECOMPOSITION & ELASTICITY")
print("=" * 85)

Lw_levels = [0.8, 1.0, 1.2, 1.5]
dz_levels = [0.05, 0.08, 0.10, 0.15]
I_levels = [250, 400, 550, 700]

eff_Lw_map = {int(k): float(v) - y_bar_l16 for k, v in df_l16.groupby("Lw_mm")["Q_m3s"].mean().items()}
eff_dz_map = {int(k): float(v) - y_bar_l16 for k, v in df_l16.groupby("d_z_mm")["Q_m3s"].mean().items()}
eff_I_map = {int(k): float(v) - y_bar_l16 for k, v in df_l16.groupby("I_Wm2")["Q_m3s"].mean().items()}
l16_set = set(L16_combinations)

ff_rows = []
Y_grid = np.zeros((4, 4, 4))

for i, Lw in enumerate(Lw_levels):
    for j, dz in enumerate(dz_levels):
        for k, I_sol in enumerate(I_levels):
            res = solve_solar_chimney(Lw, dz, dz, I_sol, T_a=T_a_taguchi, T_r=T_r_taguchi)
            Y_grid[i, j, k] = res["Q"]
            q_add = y_bar_l16 + eff_Lw_map[int(round(Lw * 1000))] + eff_dz_map[int(round(dz * 1000))] + eff_I_map[I_sol]
            ff_rows.append({
                "Lw_mm": int(round(Lw * 1000)),
                "d_z_mm": int(round(dz * 1000)),
                "I_Wm2": I_sol,
                "In_L16": (Lw, dz, I_sol) in l16_set,
                "Q_exact": res["Q"],
                "Q_L16_additive": q_add,
                "Abs_Err_m3s": abs(q_add - res["Q"]),
                "Rel_Err_%": abs(q_add - res["Q"]) / res["Q"] * 100.0,
                "ACH": res["ACH"],
                "Ra_w": res["Ra_w"],
            })

df_ff = pd.DataFrame(ff_rows)
df_ff.to_csv(os.path.join(DATA_DIR, "full_factorial_64_runs.csv"), index=False)

gm = Y_grid.mean()
mA = Y_grid.mean(axis=(1, 2), keepdims=True)
mB = Y_grid.mean(axis=(0, 2), keepdims=True)
mC = Y_grid.mean(axis=(0, 1), keepdims=True)
mAB = Y_grid.mean(axis=2, keepdims=True)
mAC = Y_grid.mean(axis=1, keepdims=True)
mBC = Y_grid.mean(axis=0, keepdims=True)

SS_tot_64 = float(np.sum((Y_grid - gm) ** 2))
SS_A = float(np.sum(np.broadcast_to(mA - gm, Y_grid.shape) ** 2))
SS_B = float(np.sum(np.broadcast_to(mB - gm, Y_grid.shape) ** 2))
SS_C = float(np.sum(np.broadcast_to(mC - gm, Y_grid.shape) ** 2))
SS_AB = float(np.sum(np.broadcast_to(mAB - mA - mB + gm, Y_grid.shape) ** 2))
SS_AC = float(np.sum(np.broadcast_to(mAC - mA - mC + gm, Y_grid.shape) ** 2))
SS_BC = float(np.sum(np.broadcast_to(mBC - mB - mC + gm, Y_grid.shape) ** 2))
SS_ABC = float(np.sum((Y_grid - mAB - mAC - mBC + mA + mB + mC - gm) ** 2))

print("--- Exact 64-Run Full-Factorial Variance Decomposition ---")
terms_64 = [
    ("Lw (Main)", 3, SS_A),
    ("d=z (Main)", 3, SS_B),
    ("I (Main)", 3, SS_C),
    ("Lw x d (2-way)", 9, SS_AB),
    ("Lw x I (2-way)", 9, SS_AC),
    ("d x I (2-way)", 9, SS_BC),
    ("Lw x d x I (3-way)", 27, SS_ABC),
]
for name, df_t, ss_t in terms_64:
    print(f"  {name:<20}: DF={df_t:2d}, SS={ss_t:.6f}, Contribution={ss_t/SS_tot_64*100:6.2f}%")
print(f"  {'Total':<20}: DF=63, SS={SS_tot_64:.6f}, Contribution=100.00%")
print(f"  Sum of all interactions (2-way + 3-way): {(SS_AB+SS_AC+SS_BC+SS_ABC)/SS_tot_64*100:.2f}%")

df_unseen = df_ff[~df_ff["In_L16"]]
print("\n--- L16 Additive Model Accuracy on 48 Unseen Full-Factorial Combinations ---")
print(f"  MAPE (48 unseen)      : {df_unseen['Rel_Err_%'].mean():.2f}%")
print(f"  Max Rel Error         : {df_unseen['Rel_Err_%'].max():.2f}%")
print(f"  RMSE (48 unseen)      : {np.sqrt(np.mean(df_unseen['Abs_Err_m3s']**2)):.5f} m^3/s")
print(f"  Turbulent runs (64)   : {int((df_ff['Ra_w'] >= 1e9).sum())}/64 have Ra_w >= 1e9 "
      f"(Ra_w range: {df_ff['Ra_w'].min():.2e} to {df_ff['Ra_w'].max():.2e})")

X_log = np.column_stack([
    np.ones(len(df_ff)),
    np.log(df_ff["Lw_mm"].values / 1000.0),
    np.log(df_ff["d_z_mm"].values / 1000.0),
    np.log(df_ff["I_Wm2"].values),
])
y_log = np.log(df_ff["Q_exact"].values)
beta_log, _, _, _ = np.linalg.lstsq(X_log, y_log, rcond=None)
y_log_pred = X_log @ beta_log
r2_power = 1.0 - np.sum((y_log - y_log_pred) ** 2) / np.sum((y_log - y_log.mean()) ** 2)

print("\n--- Range-Independent Log-Log Elasticity Fit across 64 Runs ---")
print(f"  Q ~ Lw^({beta_log[1]:.3f}) * d^({beta_log[2]:.3f}) * I^({beta_log[3]:.3f})  (Log-space R^2 = {r2_power:.5f})")
print(f"  Interpretation: A +1% increase in d increases Q by {beta_log[2]:.3f}%, "
      f"vs. {beta_log[1]:.3f}% for Lw and {beta_log[3]:.3f}% for I.")


# %% [9] PART 5: Publication-Quality Figures (Fig. 2 & Fig. 3)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# --- Figure 2: Updated Validation Parity + Bias Residual Plot ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

ax1.scatter(df_narrow["ACH_theo"], df_narrow["ACH_reproduced"],
            c="#1f77b4", marker="o", s=55, edgecolors="k", linewidth=0.5,
            label=r"Narrow subset ($d/L_s \leq 0.2$, $n=9$)")
ax1.scatter(df_wide["ACH_theo"], df_wide["ACH_reproduced"],
            c="#d62728", marker="s", s=55, edgecolors="k", linewidth=0.5,
            label=r"Wide subset ($d/L_s > 0.2$, $n=18$)")

lims = [2.0, 6.6]
ax1.plot(lims, lims, "k-", lw=1.2, label="1:1 Perfect agreement")
ax1.plot(lims, [1.10 * x for x in lims], "k--", lw=0.9, alpha=0.7, label=r"$\pm 10\%$ band")
ax1.plot(lims, [0.90 * x for x in lims], "k--", lw=0.9, alpha=0.7)

stats_text = (f"All 27 cases:\n"
              f"MAPE = {m_all['mape']:.2f}%\n"
              f"MBE = {m_all['mbe']:+.3f} ACH\n"
              f"$r^2$ = {m_all['r2_corr']:.3f}\n"
              f"$R^2_{{1:1}}$ = {m_all['r2_1to1']:.3f}")
ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, va="top",
         bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.9),
         fontsize=9)

ax1.set_xlim(lims)
ax1.set_ylim(lims)
ax1.set_xlabel("Benchmark theoretical ACH [1/h] (Mathur et al., 2006)")
ax1.set_ylabel("Reproduced ACH [1/h]")
ax1.set_title("(a) Parity plot against benchmark theoretical ACH")
ax1.legend(loc="lower right", fontsize=8.5)

ax2.scatter(df_narrow["d_over_Ls"], df_narrow["Signed_Rel_Err_Theo_%"],
            c="#1f77b4", marker="o", s=55, edgecolors="k", linewidth=0.5, label=r"$d/L_s \leq 0.2$")
ax2.scatter(df_wide["d_over_Ls"], df_wide["Signed_Rel_Err_Theo_%"],
            c="#d62728", marker="s", s=55, edgecolors="k", linewidth=0.5, label=r"$d/L_s > 0.2$")
ax2.axhline(0, color="k", lw=1.0)
ax2.axhline(10, color="k", lw=0.9, ls="--", alpha=0.7)
ax2.axhline(-10, color="k", lw=0.9, ls="--", alpha=0.7)
ax2.axvline(0.2, color="gray", lw=1.0, ls=":", label=r"Regime threshold $d/L_s = 0.2$")
ax2.set_xlabel(r"Gap-to-stack ratio, $d/L_s$ [-]")
ax2.set_ylabel("Signed relative deviation [%]")
ax2.set_title("(b) Relative deviation vs. aspect ratio")
ax2.legend(loc="lower right", fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "Fig2_Validation_Updated.png"), dpi=300)
plt.close()

# --- Figure 3: Main Effects Plot for S/N Ratios ---
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True, dpi=300)
grand_sn = df_l16["SN_dB"].mean()
panel_specs = [
    ("Lw_mm", r"Absorber height, $L_w$ [mm]"),
    ("d_z_mm", r"Air gap = inlet height, $d = z$ [mm]"),
    ("I_Wm2", r"Solar radiation, $I$ [W/m$^2$]"),
]
for ax, (col, xlabel) in zip(axes, panel_specs):
    grp = df_l16.groupby(col)["SN_dB"].mean()
    ax.plot(range(len(grp)), grp.values, "o-", color="#1f4e79", lw=1.8, markersize=6)
    ax.axhline(grand_sn, color="gray", ls="--", lw=1.0)
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels([str(x) for x in grp.index])
    ax.set_xlabel(xlabel)
axes[0].set_ylabel("Mean of S/N ratios [dB]")
fig.suptitle("Main Effects Plot for Signal-to-Noise Ratios (Larger-is-Better)", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "Fig3_Main_Effects_SN.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\nFigures saved: 'figures/Fig2_Validation_Updated.png', 'figures/Fig3_Main_Effects_SN.png'")
print("CSV files saved: 'data/validation_27_cases.csv', 'data/taguchi_L16_results.csv', 'data/full_factorial_64_runs.csv'")
