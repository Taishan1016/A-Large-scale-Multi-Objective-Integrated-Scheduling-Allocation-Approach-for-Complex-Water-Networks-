# === Imports ===
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymoo.indicators.hv import Hypervolume

def Res_analyze(res, year, guihuaqi, qianhou, leixing, f3_min, f4_min, f5_min, f3_max, f4_max, f5_max):
    plt.rcParams['font.family'] = 'SimSun'  # Global font setting
    plt.rcParams['axes.unicode_minus'] = False  # Ensure minus sign displays properly
    matplotlib.rcParams['mathtext.fontset'] = 'stix'  # Support for mathematical fonts

    X, F = res.X, res.F
    hist = res.history

    n_evals = []  # Function evaluations
    hist_F = []  # Objective values for each generation
    hist_cv = []  # Constraint violations for each generation
    hist_cv_avg = []  # Average constraint violations for each generation

    for algo in hist:
        n_evals.append(algo.evaluator.n_eval)  # Record the number of function evaluations in the current iteration
        opt = algo.opt  # Get the current optimal solution set (opt is the non-dominated solution)
        hist_cv.append(opt.get("CV").min())  # Record the minimum constraint violation for the optimal solution set
        hist_cv_avg.append(algo.pop.get("CV").mean())  # Record the average constraint violation for the optimal solution set
        feas = np.where(opt.get("feasible"))[0]  # Only select feasible solutions (solutions that satisfy the constraints)
        hist_F.append(opt.get("F")[feas])  # Record the values of feasible solutions in the objective space

    # approx_ideal = F.min(axis=0)
    # approx_nadir = F.max(axis=0)
    approx_ideal = np.array([f3_min, f4_min, f5_min])
    approx_nadir = np.array([f3_max, f4_max, f5_max])
    metric = Hypervolume(ref_point=np.array([1.0, 1.0, 1.0]),
                         norm_ref_point=False,
                         zero_to_one=True,
                         ideal=approx_ideal,
                         nadir=approx_nadir)

    hv = [metric.do(_F) for _F in hist_F]

    plt.figure(figsize=(7, 5))
    plt.plot(n_evals, hv, color='black', lw=0.7, label="hv")
    plt.scatter(n_evals, hv, facecolor="none", edgecolor='black', marker="p")
    plt.title("Convergence")
    plt.xlabel("Function Evaluations")
    plt.ylabel("Hypervolume")
    plt.savefig(f'HV{year}{guihuaqi}{qianhou}{leixing}.png', dpi=400)
    plt.close()

    # Create a 3D scatter plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    # Extract three objective values
    f1 = res.F[:, 0]
    f2 = res.F[:, 1]
    f3 = res.F[:, 2]
    # Plot the 3D Pareto front
    sc = ax.scatter(f1, f2, f3, c="r", edgecolor="k", s=40, alpha=0.8)
    # Set axis labels and title
    ax.set_xlabel("f1", fontsize=12)
    ax.set_ylabel("f2", fontsize=12)
    ax.set_zlabel("f3", fontsize=12)
    f3_range = f3.max() - f3.min()
    ax.set_zlim(f3.min() - 0.1 * f3_range, f3.max() + 0.1 * f3_range)
    ax.set_title("3D-pareto", fontsize=14)
    ax.view_init(elev=30, azim=45)  # Adjust the view angle (optional): elev = pitch angle, azim = azimuthal angle
    plt.tight_layout()
    plt.rcParams['font.family'] = 'SimHei'
    plt.savefig(f'3d_pareto{year}{guihuaqi}{qianhou}{leixing}.png', dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    # === Add TOPSIS to select the optimal solution and export to Excel ===
    # Normalize: three objectives f6, f7, f8 should all be minimized
    F_norm = (F.max(axis=0) - F) / (F.max(axis=0) - F.min(axis=0))
    # === No weighting, F_norm is used directly for ideal solution and distance calculations ===
    ideal_best = F_norm.max(axis=0)  # Ideal solution (normalized)
    ideal_worst = F_norm.min(axis=0)  # Worst solution
    # === Weighted Euclidean distance calculation ===
    w = np.array([1, 1, 1])  # Weight vector
    D_plus = np.sqrt(np.sum(w * (F_norm - ideal_best) ** 2, axis=1))
    D_minus = np.sqrt(np.sum(w * (F_norm - ideal_worst) ** 2, axis=1))
    # === TOPSIS score ===
    topsis_score = D_minus / (D_plus + D_minus)
    # === Optimal solution ===
    best_index = np.argmax(topsis_score)
    best_decision = X[best_index]
    best_F = F[best_index]
    print(best_decision)
    print(best_F)

    # === Export TOPSIS scores and ranks to Excel ===
    order = np.argsort(-topsis_score)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)

    pd.DataFrame({
        "index": np.arange(len(topsis_score)),
        "score": topsis_score,
        "rank": rank
    }).sort_values("rank").to_excel(f"ew_topsis_rank_{year}{guihuaqi}{qianhou}{leixing}.xlsx", index=False)

    res.F[:, 0] = res.F[:, 0] / 10000
    res.F[:, 1] = res.F[:, 1] / 100000
    res.F[:, 2] = -res.F[:, 2] / 10000
    F_df = pd.DataFrame(res.F, columns=["f3 (elastic water shortage)", "f4 (Gini coefficient)", "f5 (ecological security)"])
    F_df.to_excel(f"Pareto_F_{year}{guihuaqi}{qianhou}{leixing}.xlsx", index=False)
    hv_df = pd.DataFrame({
        "Function Evaluations": n_evals,
        "Hypervolume": hv})
    hv_df.to_excel(f"hv_history_{year}{guihuaqi}{qianhou}{leixing}.xlsx", index=False)

    res.F[:, 0] = res.F[:, 0] * 10000
    res.F[:, 1] = res.F[:, 1] * 100000
    res.F[:, 2] = -res.F[:, 2] * 10000

    return best_F
