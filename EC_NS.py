# === Imports ===
import matplotlib
matplotlib.use('Agg') # Prevents errors in multi-threaded plotting (although I don't understand this well)
# import gurobipy as gp
import numpy as np
from gurobipy import GRB
from pymoo.core.problem import ElementwiseProblem
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import Hypervolume
from pymoo.algorithms.moo.unsga3 import UNSGA3
from pymoo.optimize import minimize
from Callback_mult import EarlyStopCallback, HistoryCallback, TimingCallback, MultiCallback
from multiprocessing.pool import ThreadPool
from pymoo.core.problem import StarmapParallelization
import time
from Data_input import Data_input
from Model_est1004 import Model_est
from Data_export import Data_export
from Res_analyze import Res_analyze
import pandas as pd

start = time.time()          # Or use time.perf_counter() for more precision

# Scenario setup
year = "97"  # 14 wet, 04 normal, 97 dry
print(year)
guihuaqi = 20
print(guihuaqi)
qianhou = ""
print(qianhou)
leixing = ""
print(leixing)
n_gen = 100
print(n_gen)
pop_size = 100
print(pop_size)
if guihuaqi == 20:
    M, C, J, R, E, W, D, Y, O, N, Q = 12, 10, 5, 8, 11, 6, 2, 6, 2, 8, 6
else:
    if qianhou == "1":
        M, C, J, R, E, W, D, Y, O, N, Q = 12, 10, 5, 11, 11, 7, 4, 10, 2, 8, 6
    else:
        M, C, J, R, E, W, D, Y, O, N, Q = 12, 10, 5, 11, 11, 7, 4, 11, 2, 8, 6

# Set initial grid solution
def make_eps_grid(f4_min, f4_max, f5_min, f5_max, x, y, pop_size, seed=1):
    # Generate x*y grid points on [f4_min, f4_max] × [f5_min, f5_max], with the remaining pop_size - x*y filled randomly; returns an array of (pop_size, 2), columns [ε4, ε5].
    rng = np.random.default_rng(seed)
    # 1) Grid
    g4 = np.linspace(f4_min, f4_max, num=max(1, x))
    g5 = np.linspace(f5_min, f5_max, num=max(1, y))
    G4, G5 = np.meshgrid(g4, g5, indexing="xy")
    grid = np.column_stack([G4.ravel(), G5.ravel()])     # (x*y, 2)
    # 2) Fill remaining
    rem = max(0, int(pop_size) - grid.shape[0])
    rand = rng.uniform([f4_min, f5_min], [f4_max, f5_max], size=(rem, 2))
    X_init = np.vstack([grid, rand])
    # If there are more grid points than the population size, truncate the excess
    if X_init.shape[0] > pop_size:
        X_init = X_init[:pop_size]
    return X_init
# Read parameters (keep original code unchanged)
ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)  # 3 objectives, partitions p=12
print("Number of reference points:", len(ref_dirs))  # Output number of reference points (should be C(3+12-1,12)=91)
grid_x, grid_y = 10, 10           # For example, 6×6=36 grid points

# ==================== Algorithm configuration ====================
# algorithm = UNSGA3(ref_dirs=ref_dirs, pop_size=100)

(ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, RFCR_cr, EFRR_rr, WDDR_dr, chuxvshui_r,
        LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
        IFWY_me, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
        SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, WSA_d, YHJW_c, WSA_cy, yuejun_m, RFDR_dr, NRE_m_lx, SKR_r, XLKR_r, one, zero,
        ob_pr,
        ERP, EWP, EDP, DCP,
        OCR_rc, OCW_wc, OCD_dc, ICD_dc, OBW_w)\
= Data_input(year, guihuaqi, qianhou, M, C, J, R, E, W, D, Y, O, N, Q)

def youhua_max_min(prio_f2, prio_f3, prio_f4):
    (fW, fS, fE, model,
        SWC_mcj, WCO_mcj, WCG_mcj, WC_mcj, IWR_mr, OFR_mr, SER_mr,
        LWSRCJ_mrcj, CWSRCJ_mrcj, LWDWCJ_mwcj, CWDWCJ_mwcj, WDY_mycj, WDD_md,
        ER_me, PE, RWCD_c, abs_diff) \
        = Model_est(
        ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, IFWY_me, chuxvshui_r,
        LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
        RFCR_cr, WDDR_dr, EFRR_rr, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
        SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, YHJW_c, WSA_d, WSA_cy, yuejun_m, RFDR_dr,
        NRE_m_lx, SKR_r, XLKR_r, one, zero,
        ERP, EWP, EDP, DCP, OCD_dc,
        M, C, J, R, E, W, D, Y, O, guihuaqi)
    # Priority is higher with a higher value
    model.setObjectiveN(fW, index=0, priority=prio_f2, abstol=0.0, reltol=0.0, name="obj3")
    model.setObjectiveN(fS, index=1, priority=prio_f3, abstol=0.0, reltol=0.0, name="obj4")
    model.setObjectiveN(fE, index=2, priority=prio_f4, abstol=0.0, reltol=0.0, name="obj5")
    # Solve the model
    # ……model is already constructed with addConstr / setObjectiveN ……
    model.optimize()

    # Assuming you have created a model object model
    # Get all variables
    vars = model.getVars()
    # Filter continuous variables (GRB.CONTINUOUS) and binary variables (GRB.BINARY)
    continuous_vars = [var for var in vars if var.VType == GRB.CONTINUOUS]
    binary_vars = [var for var in vars if var.VType == GRB.BINARY]
    # Get constraints
    constrs = model.getConstrs()
    # Output quantity
    # print(f"Continuous variables count: {len(continuous_vars)}")
    # print(f"Binary variables count: {len(binary_vars)}")
    # print(f"Constraints count: {len(constrs)}")

    # Assuming the model is already defined and all variables and constraints are added
    # model = gp.Model("your_model")
    # Get all variables
    vars = model.getVars()
    # Count each type of variable
    WCO_mcj_count = len([var for var in vars if var.VarName.startswith('WCO_mcj')])
    WCG_mcj_count = len([var for var in vars if var.VarName.startswith('WCG_mcj')])
    SER_mr_count = len([var for var in vars if var.VarName.startswith('SER_mr')])
    LWSRCJ_mrcj_count = len([var for var in vars if var.VarName.startswith('LWSRCJ_mrcj')])
    LWDWCJ_mwcj_count = len([var for var in vars if var.VarName.startswith('LWDWCJ_mwcj')])
    CWSRCJ_mrcj_count = len([var for var in vars if var.VarName.startswith('CWSRCJ_mrcj')])
    CWDWCJ_mwcj_count = len([var for var in vars if var.VarName.startswith('CWDWCJ_mwcj')])
    WDY_mycj_count = len([var for var in vars if var.VarName.startswith('WDY_mycj')])
    WDD_md_count = len([var for var in vars if var.VarName.startswith('WDD_md')])
    WSCR_mcjr_count = len([var for var in vars if var.VarName.startswith('WSCR_mcjr')])
    WSCE_mcje_count = len([var for var in vars if var.VarName.startswith('WSCE_mcje')])
    # Calculate total variable count
    total_vars = len(vars)
    # Calculate total count of all variables
    total_count = (WCO_mcj_count + WCG_mcj_count + SER_mr_count + LWSRCJ_mrcj_count +
                   LWDWCJ_mwcj_count + CWSRCJ_mrcj_count + CWDWCJ_mwcj_count + WDY_mycj_count +
                   WDD_md_count + WSCR_mcjr_count + WSCE_mcje_count)
    # Output the count of each variable type and total count
    print(f"Total number of variables in the model: {total_vars}")
    print(f"Sum of all variable counts: {total_count}")

    if model.status == GRB.OPTIMAL or model.status == GRB.INTERRUPTED:
        model.setParam(GRB.Param.ObjNumber, 0); f3_val = model.ObjNVal
        model.setParam(GRB.Param.ObjNumber, 1); f4_val = model.ObjNVal
        model.setParam(GRB.Param.ObjNumber, 2); f5_val = model.ObjNVal
        return f3_val, f4_val, f5_val
    else:
        return 100000000, 100000000, 100000000, 100000000

results = []
for i in range(6):
    time1 = time.time()
    f3_val, f4_val, f5_val = youhua_max_min(
        ob_pr[i, 0], ob_pr[i, 1], ob_pr[i, 2])
    print(".", end="")
    time2 = time.time()
    Dtime = time2 - time1
    print(Dtime, end="")
    results.append(
        [f3_val, f4_val, f5_val])
results_array = np.array(results)
# Calculate the min, max, and the difference between them for each objective
print(".")
f3_min, f3_max = results_array[:, 0].min(), results_array[:, 0].max()
f4_min, f4_max = results_array[:, 1].min(), results_array[:, 1].max()
f5_min, f5_max = results_array[:, 2].min(), results_array[:, 2].max()

# Print results
print(f"f3 (elastic water shortage) min: {f3_min / 10000:.4f}, max: {f3_max / 10000:.4f}")
print(f"f4 (Gini coefficient) min: {f4_min / 100000:.4f}, max: {f4_max / 100000:.4f}")
print(f"f5 (cross-sectional flow) min: {f5_min / 10000:.4f}, max: {f5_max / 10000:.4f}")

# === Initialize the first generation in ε-space based on single-objective extremes ===
X_init = make_eps_grid(f4_min, f4_max, f5_min, f5_max,
                       x=grid_x, y=grid_y, pop_size=pop_size, seed=1)

# === Key: Give our constructed first generation to UNSGA-III ===
(fW_base, fS_base, fE_base, base_model, *rest) \
    = Model_est(ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, IFWY_me, chuxvshui_r,
        LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
        RFCR_cr, WDDR_dr, EFRR_rr, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
        SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, YHJW_c, WSA_d, WSA_cy, yuejun_m, RFDR_dr,
        NRE_m_lx, SKR_r, XLKR_r, one, zero,
        ERP, EWP, EDP, DCP, OCD_dc,
        M, C, J, R, E, W, D, Y, O, guihuaqi)
base_model.update()

def youhua_E_yueshu(sob_E4, sob_E5, base_model=base_model):
    # 1) Copy a working model (one per time, thread-safe)
    m = base_model.copy()
    m.update()  # Key: After copying, must update to getVarByName
    # 2) Retrieve variables
    fW = m.getVarByName("fW")
    fS = m.getVarByName("fS")
    fE = m.getVarByName("fE")
    # 3) Add ε constraints (specific to this evaluation)
    m.addConstr(fS <= float(sob_E4), name="eps_f4")
    m.addConstr(fE <= float(sob_E5), name="eps_f5")
    # 4) Multi-objectives
    m.setObjectiveN(fW, index=0, priority=17, name="obj3")
    m.setObjectiveN(fS, index=1, priority=16, name="obj4")
    m.setObjectiveN(fE, index=2, priority=15, name="obj5")
    # 5) Solve
    m.optimize()
    if m.status in (GRB.OPTIMAL, GRB.INTERRUPTED):
        m.Params.ObjNumber = 0; f3_val = m.ObjNVal
        m.Params.ObjNumber = 1; f4_val = m.ObjNVal
        m.Params.ObjNumber = 2; f5_val = m.ObjNVal
        # Release memory after use (optional)
        m.dispose()
        return f3_val, f4_val, f5_val
    else:
        m.dispose()
        return (1e10, 1e10, 1e10)
dot_count = 0
class MyProblem(ElementwiseProblem):

    def __init__(self, **kwargs):
        n_var = 2
        super().__init__(n_var=n_var, n_obj=3, n_ieq_constr= 1, xl=[f4_min, f5_min], xu=[f4_max, f5_max], **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        global dot_count
        f3_val, f4_val, f5_val, *_ = youhua_E_yueshu(X[0], X[1])
        print(".", end="")
        dot_count += 1
        if dot_count % (pop_size / 2) == 0:
            print("")
        g1 = f4_val - 100001
        out["F"] = [f3_val, f4_val, f5_val]
        out["G"] = [g1]

# initialize the thread pool and create the runner
n_threads = 1
pool = ThreadPool(n_threads)
runner = StarmapParallelization(pool.starmap)

problem = MyProblem(elementwise_runner=runner)

approx_ideal = np.array([f3_min, f4_min, f5_min])
approx_nadir = np.array([f3_max, f4_max, f5_max])

metric = Hypervolume(ref_point=np.array([1.0, 1.0, 1.0]),
                     norm_ref_point=False,
                     zero_to_one=True,
                     ideal=approx_ideal,
                     nadir=approx_nadir)

history_cb = HistoryCallback(interval=1)
earlystop_cb = EarlyStopCallback(metric=metric, patience=10, threshold=0.005, confirm=10, min_hv=0.1)
timing_cb = TimingCallback()
# multi_cb = MultiCallback([history_cb, earlystop_cb, timing_cb])
multi_cb = MultiCallback([history_cb, timing_cb])
algorithm = UNSGA3(ref_dirs=ref_dirs, pop_size=pop_size, sampling=X_init)
# algorithm = UNSGA3(ref_dirs=ref_dirs, pop_size=pop_size)
res = minimize(
    problem,
    algorithm,
    termination=("n_gen", n_gen),
    seed=1,
    save_history=True,
    verbose=True,
    callback=multi_cb
)
pool.close()

# === Export: Cumulative time and HV for each generation ===
# 1) Get time per generation and accumulate
per_gen_time = np.asarray(timing_cb.times, dtype=float)          # Time per generation (seconds)
cum_time = np.cumsum(per_gen_time)                               # Cumulative time (seconds)
# 2) Get HV per generation (prefer using EarlyStopCallback's recorded HV, if not then calculate from HistoryCallback)
hv_hist = np.asarray(earlystop_cb.hv_history, dtype=float)
def _hv_from_history(history_list, metric):
    hv_list = []
    for rec in history_list:
        F = rec["F"]
        CV = rec["CV"]
        feas = np.where(CV <= 0.0)[0]
        if feas.size == 0:
            hv_list.append(0.0)
        else:
            hv_list.append(metric.do(F[feas]))
    return np.asarray(hv_list, dtype=float)
if hv_hist.size == 0 or hv_hist.size != len(history_cb.history):
    hv_hist = _hv_from_history(history_cb.history, metric)
# 3) Align lengths (take the shorter one)
L = int(min(cum_time.size, hv_hist.size))
cum_time = cum_time[:L]
hv_hist = hv_hist[:L]
# 4) Only two columns: Cumulative time (seconds) and HV
df = pd.DataFrame({
    "Cumulative Time (seconds)": cum_time,
    "HV": hv_hist})
out_path = f"time_hv_history_{year}{guihuaqi}{qianhou}{leixing}.xlsx"
df.to_excel(out_path, index=False)
print(f"Excel generated: {out_path}  ({L} generations)")

best_F = Res_analyze(res, year, guihuaqi, qianhou, leixing, f3_min, f4_min, f5_min, f3_max, f4_max, f5_max)
# best_decision[0], best_decision[1] = 1000000000, -0.8
F3_opt, F4_opt, F5_opt = best_F[0], best_F[1], best_F[2]
print(F3_opt, F4_opt, F5_opt)

(fW, fS, fE, model,
        SWC_mcj, WCO_mcj, WCG_mcj, WC_mcj, IWR_mr, OFR_mr, SER_mr,
        LWSRCJ_mrcj, CWSRCJ_mrcj, LWDWCJ_mwcj, CWDWCJ_mwcj, WDY_mycj, WDD_md,
        ER_me, PE, RWCD_c, abs_diff) \
    = Model_est(
    ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, IFWY_me, chuxvshui_r,
    LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
    RFCR_cr, WDDR_dr, EFRR_rr, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
    SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, YHJW_c, WSA_d, WSA_cy, yuejun_m, RFDR_dr,
    NRE_m_lx, SKR_r, XLKR_r, one, zero,
    ERP, EWP, EDP, DCP, OCD_dc,
    M, C, J, R, E, W, D, Y, O, guihuaqi)

model.addConstr((fW <= F3_opt + 0.01), name="sob_E_f3")
model.addConstr((fS <= F4_opt + 0.01), name="sob_E_f4")
model.addConstr((fE <= F5_opt + 0.01), name="sob_E_f5")

# Priority is higher with a higher value

model.setObjectiveN(fW, index=0, priority=19, abstol=0.0, reltol=0.0, name="obj3")
model.setObjectiveN(fS, index=1, priority=18, abstol=0.0, reltol=0.0, name="obj4")
model.setObjectiveN(fE, index=2, priority=17, abstol=0.0, reltol=0.0, name="obj5")

# Solve the model
model.optimize()
if model.status == GRB.OPTIMAL or model.status == GRB.INTERRUPTED:
    model.setParam(GRB.Param.ObjNumber, 0)
    f3_val = model.ObjNVal
    model.setParam(GRB.Param.ObjNumber, 1)
    f4_val = model.ObjNVal
    model.setParam(GRB.Param.ObjNumber, 2)
    f5_val = model.ObjNVal


    # Print results
    print(f"f3 (elastic water shortage): {f3_val / 10000:.4f}")
    print(f"f4 (Gini coefficient): {f4_val / 100000:.4f}")
    print(f"f5 (cross-sectional flow): {f5_val / 10000:.4f}")

    Data_export(
        f3_val, f4_val, f5_val,
        SWC_mcj, WCO_mcj, WCG_mcj, WC_mcj,
        OFR_mr, IWR_mr, SER_mr, LWSRCJ_mrcj, LWDWCJ_mwcj, CWSRCJ_mrcj, CWDWCJ_mwcj,
        WDY_mycj, WDD_md, ER_me, PE, RWCD_c, abs_diff,
        guihuaqi, year, qianhou, leixing, M, C, J, R, E, W, D, Y, O, N, Q)

end = time.time()
print(f"Run time: {end - start:.3f} seconds")
