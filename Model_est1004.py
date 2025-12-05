# === Imports ===
import matplotlib
matplotlib.use('Agg')
import gurobipy as gp
from gurobipy import GRB
# from itertools import product
# from collections import defaultdict

def Model_est(
    ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, IFWY_me, chuxvshui_r,
    LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
    RFCR_cr, WDDR_dr, EFRR_rr, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
    SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, YHJW_c, WSA_d, WSA_cy, yuejun_m, RFDR_dr,
    NRE_m_lx, SKR_r, XLKR_r, one, zero,
    ERP, EWP, EDP, DCP, OCD_dc,
    M, C, J, R, E, W, D, Y, O, guihuaqi):
    # create models
    model = gp.Model("basic_supply_model")
    model.setParam(gp.GRB.Param.OutputFlag, 0)
    model.setParam('NodeLimit', 10000)
    model.setParam('TimeLimit', 60)
    model.setParam('Cuts', 2)
    model.setParam('Presolve', 2)
    # decision variable
    WCO_mcj = model.addVars(M, C, J, vtype=GRB.CONTINUOUS, lb=0.0,
        ub={(m, c, j): OWA_c[c] * yuejun_m[m] for m in range(M) for c in range(C) for j in range(J)}, name="WCO_mcj")
    WCG_mcj = model.addVars(M, C, J, vtype=GRB.CONTINUOUS, lb=0.0,
        ub={(m, c, j): GWA_c[c] * yuejun_m[m] for m in range(M) for c in range(C) for j in range(J)}, name="WCG_mcj")
    SER_mr = model.addVars(M, R, vtype=GRB.CONTINUOUS, lb={(m, r): SKR_r[r] for m in range(M) for r in range(R)},
        ub={(m, r): XLKR_r[r] + SKR_r[r] for m in range(M) for r in range(R)}, name="SER_mr")
    LRP_keys = [(m, r, c, j) for m in range(M) for r in range(R) for c in range(C) for j in range(J) if LRP_rcj[r, c, j] == 1]
    LWSRCJ_mrcj = model.addVars(LRP_keys, vtype=GRB.CONTINUOUS,
        ub={(m, r, c, j): WSA_r[r] for m in range(M) for r in range(R) for c in range(C) for j in range(J)}, name="LWSRCJ_mrcj")
    LWP_keys = [(m, w, c, j) for m in range(M) for w in range(W) for c in range(C) for j in range(J) if LWP_wcj[w, c, j] == 1]
    LWDWCJ_mwcj = model.addVars(LWP_keys, vtype=GRB.CONTINUOUS,
        ub={(m, w, c, j): WSA_w[w] for m in range(M) for w in range(W) for c in range(C) for j in range(J)}, name="LWDWCJ_mwcj")
    CRP_keys = [(m, r, c, j) for m in range(M) for r in range(R) for c in range(C) for j in range(J) if CRP_rcj[r, c, j] == 1]
    CWSRCJ_mrcj = model.addVars(CRP_keys, vtype=GRB.CONTINUOUS,
        ub={(m, r, c, j): WSA_r[r] for m in range(M) for r in range(R) for c in range(C) for j in range(J)}, name="CWSRCJ_mrcj")
    CWP_keys = [(m, w, c, j) for m in range(M) for w in range(W) for c in range(C) for j in range(J) if CWP_wcj[w, c, j] == 1]
    CWDWCJ_mwcj = model.addVars(CWP_keys, vtype=GRB.CONTINUOUS,
        ub={(m, w, c, j): WSA_w[w] for m in range(M) for w in range(W) for c in range(C) for j in range(J)}, name="CWDWCJ_mwcj")
    DYP_keys = [(m, y, c, j) for m in range(M) for y in range(Y) for c in range(C) for j in range(J) if DYP_ycj[y, c, j] == 1]
    WDY_mycj = model.addVars(DYP_keys, vtype=GRB.CONTINUOUS,
        ub={(m, y, c, j): WSA_cy[c, y] for m in range(M) for y in range(Y) for c in range(C) for j in range(J)}, name="WDY_mycj")
    WDD_md = model.addVars(M, D, vtype=GRB.CONTINUOUS,
        ub={(m, d): WSA_d[d] for m in range(M) for d in range(D)}, name="WDD_md")

    RFCR_keys = [(m, c, j, r) for m in range(M) for c in range(C) for j in range(J) for r in range(R) if
                 RFCR_cr[c, r] >= 0.0001]
    WSCR_mcjr = model.addVars(RFCR_keys, vtype=GRB.CONTINUOUS,
                              ub={(m, c, j, r): RFCR_cr[c, r] * WYR_mr[m, r] for m in range(M)
                                  for m in range(M) for c in range(C) for j in range(J) for r in range(R)},
                              name="WSCR_mcjr")
    EFCE_keys = [(m, c, j, e) for m in range(M) for c in range(C) for j in range(J) for e in range(E) if
                 EFCE_ce[c, e] >= 0.0001]
    WSCE_mcje = model.addVars(EFCE_keys, vtype=GRB.CONTINUOUS,
                              ub={(m, c, j, e): (0 if IFWY_me[m, e] <= 0 else EFCE_ce[c, e] * IFWY_me[m, e])
                                  for m in range(M) for c in range(C) for j in range(J) for e in range(E)},
                              name="WSCE_mcje")
    # intermediate variable
    SWC_mcj = model.addVars(M, C, J, name="SWC_mcj")
    WSR_mr = model.addVars(M, R, vtype=GRB.CONTINUOUS, name="WSR_mr")
    WDW_mw = model.addVars(M, W, vtype=GRB.CONTINUOUS, name="WDW_mw")
    OFR_mr = model.addVars(M, R, vtype=GRB.CONTINUOUS, name="OFR_mr")
    # DWCGL = model.addVars(M, C, J, vtype=GRB.CONTINUOUS, name="DWCGL")
    WCS_mcj = model.addVars(M, C, J, vtype=GRB.CONTINUOUS, name="SWC_mcj")
    WC_mcj = model.addVars(M, C, J, vtype=GRB.CONTINUOUS, name="WC_mcj")
    IWR_mr = model.addVars(M, R, vtype=GRB.CONTINUOUS, name="IWR_mr")
    RWCD_c = model.addVars(C, vtype=GRB.CONTINUOUS, lb=0, ub=1.0, name="RWCD_c")
    ER_me = model.addVars(M, E, vtype=GRB.CONTINUOUS, name="ER_me")
    # ========================= Water supply volume calculation and water demand constraints =========================
    model.addConstrs((
        SWC_mcj[m, c, j] * (gp.quicksum(RFCR_cr[c, r] for r in range(R)) + gp.quicksum(EFCE_ce[c, e] for e in range(E))) ==
        (gp.quicksum(WSCR_mcjr.get((m, c, j, r), 0.0) for r in range(R)) + gp.quicksum(WSCE_mcje.get((m, c, j, e), 0.0) for e in range(E)))
        for m in range(M) for c in range(C) for j in range(J)), name="SWC_mcj")
    model.addConstrs((
        gp.quicksum(WSCR_mcjr.get((m, c, j, r), 0.0) for j in range(J)) <= RFCR_cr[c, r] * WYR_mr[m, r]
        for m in range(M) for c in range(C) for r in range(R)), name="RFCR_cr")
    model.addConstrs((
        gp.quicksum(WSCE_mcje.get((m, c, j, e), 0.0) for j in range(J)) <= (0 if IFWY_me[m, e] <= 0 else EFCE_ce[c, e] * IFWY_me[m, e])
        for m in range(M) for c in range(C) for e in range(E)
    ), name="cap_WE_month")
    model.addConstrs((
        WCS_mcj[m, c, j] ==
        gp.quicksum(LWSRCJ_mrcj.get((m, r, c, j), 0.0) for r in range(R)) +
        gp.quicksum(LWDWCJ_mwcj.get((m, w, c, j), 0.0) for w in range(W)) +
        gp.quicksum(CWSRCJ_mrcj.get((m, r, c, j), 0.0) for r in range(R)) +
        gp.quicksum(CWDWCJ_mwcj.get((m, w, c, j), 0.0) for w in range(W)) +
        gp.quicksum(WDY_mycj.get((m, y, c, j), 0.0) for y in range(Y)) +
        SWC_mcj[m, c, j]
        for m in range(M) for c in range(C) for j in range(J)), name="WCS_mcj")
    model.addConstrs((
        WC_mcj[m, c, j] ==
        WCS_mcj[m, c, j] + WCO_mcj[m, c, j] + WCG_mcj[m, c, j]
        for m in range(M) for c in range(C) for j in range(J)), name="sum_WC_mcj")
    model.addConstrs((
        gp.quicksum(WC_mcj[m, c, j] for m in range(M)) >= WCLB_cj[c, j]
        for c in range(C) for j in range(J)), name="water_demand")
    model.addConstrs((
        WC_mcj[m, c, j] <= WD_mcj[m, c, j]
        for m in range(M) for c in range(C) for j in range(J)), name="water_demand")
    # ========================= Water network connectivity =========================
    model.addConstrs((
        WSR_mr[m, r] ==
        gp.quicksum((LWSRCJ_mrcj.get((m, r, c, j), 0.0) + CWSRCJ_mrcj.get((m, r, c, j), 0.0)) for c in range(C) for j in range(J))
        for m in range(M) for r in range(R)), name="WSR_mr")
    model.addConstrs((
        WDW_mw[m, w] ==
        gp.quicksum((LWDWCJ_mwcj.get((m, w, c, j), 0.0) + CWDWCJ_mwcj.get((m, w, c, j), 0.0)) for c in range(C) for j in range(J))
        for m in range(M) for w in range(W)), name="WDW")
    model.addConstrs((
        IWR_mr[m, r] ==
        WYR_mr[m, r] -
        gp.quicksum(WSCR_mcjr.get((m, c, j, r), 0.0) for c in range(C) for j in range(J)) +
        gp.quicksum(WDD_md[m, d] * RFDR_dr[d, r] for d in range(D)) +
        gp.quicksum(OFR_mr[m, s] * EFRR_rr[r, s] for s in range(R))+
        gp.quicksum(ER_me[m, e] * EFRE_re[r, e] for e in range(E))
        for m in range(M) for r in range(R)), name="IWR_mr")
    model.addConstrs((
        OFR_mr[0, r] ==
        IWR_mr[0, r] + chuxvshui_r[r] - SER_mr[0, r] - WSR_mr[0, r] + gp.quicksum(WDD_md[0, d] * WDDR_dr[d, r] for d in range(D))
        for r in range(R)), name="OFR_init")
    model.addConstrs((
        OFR_mr[m, r] ==
        IWR_mr[m, r] + SER_mr[m - 1, r] - SER_mr[m, r] - WSR_mr[m, r] + gp.quicksum(WDD_md[m, d] * WDDR_dr[d, r] for d in range(D))
        for m in range(1, M) for r in range(R)), name="OFR")
    model.addConstrs((
        ER_me[m, e] == IFWY_me[m, e] - \
        gp.quicksum((WDW_mw[m, w] * EFWE_we[w, e]) for w in range(W)) - \
        gp.quicksum((WSCE_mcje.get((m, c, j, e), 0.0) for c in range(C) for j in range(J))) + \
        gp.quicksum((WDD_md[m, d] * EFDE_de[d, e]) for d in range(D)) + \
        gp.quicksum((OFR_mr[m, r] * EFER_er[e, r]) for r in range(R)) + \
        gp.quicksum((ER_me[m, f] * EFEE_ee[e, f]) for f in range(E))
        for m in range(M) for e in range(E)))
    # ========================= Reservoir capacity constraints =========================
    model.addConstrs((SER_mr[m, r] <= 1.0 * XLKR_r[r] + 1.0 * SKR_r[r] for m in range(M) for r in range(R)), name="xlkr")
    model.addConstrs((SER_mr[m, r] >= 1.0 * SKR_r[r] for m in range(M) for r in range(R)), name="xlkr")
    # ========================= Constraint on ecological base flow of the cross-section =========================
    model.addConstrs((ER_me[m, e] >= ERC_me[m, e]for m in range(M) for e in range(E)))
    # # Add constraints
    # ========================= Engineering water supply capacity constraint =========================
    model.addConstrs((
        gp.quicksum(WSR_mr[m, r] for m in range(M)) <= WSA_r[r]
        for r in range(R)), name="cap_r")
    model.addConstrs((
        gp.quicksum(WDW_mw[m, w] for m in range(M)) <= WSA_w[w]
        for w in range(W)), name="cap_w")
    if guihuaqi == 35:
        model.addConstrs((
            gp.quicksum(CWDWCJ_mwcj.get((m, 6, c, j), 0.0) for m in range(M) for j in range(J)) <= YHJW_c[c]
            for c in range(C)), name="cap_YHJW")
    model.addConstrs((
        gp.quicksum(WDD_md[m, d] for m in range(M)) <= WSA_d[d]
        for d in range(D)), name="cap_d")
    model.addConstrs((
        gp.quicksum(WSCR_mcjr.get((m, c, j, r), 0.0) for m in range(M) for j in range(J) for r in range(R)) +
        gp.quicksum(WSCE_mcje.get((m, c, j, e), 0.0) for m in range(M) for j in range(J) for e in range(E))
        <= (gp.quicksum(RFCR_cr[c, r] for r in range(R)) + gp.quicksum(EFCE_ce[c, e] for e in range(E))) * SWA_c[c]
        for c in range(C)), name="SWC")
    # model.addConstrs((
    #     gp.quicksum(WSCE_mcje[m, c, j, e] for m in range(M) for j in range(J)) <=
    #     for c in range(C) for e in range(E)), name="SWC")
    model.addConstrs((
        gp.quicksum(WDY_mycj.get((m, y, c, j), 0.0) for j in range(J)) <= WSA_cy[c, y] * yuejun_m[m]
        for y in range(Y)  for c in range(C) for m in range(M)), name="cap_y")
    model.addConstrs((
        gp.quicksum(WCO_mcj[m, c, j] for j in range(J)) <= OWA_c[c] * yuejun_m[m]
        for c in range(C) for m in range(M)), name="WCO")
    model.addConstrs((
        gp.quicksum(WCG_mcj[m, c, j] for j in range(J)) <= GWA_c[c] * yuejun_m[m]
        for c in range(C) for m in range(M)), name="WCG")
    # ========================= Water supply sequence =========================
    eps = 1e-6 * one
    eps0 = 1e-8 * one

    # NCW Remaining (City Level)
    lhs_ncw = model.addVars(M, C, vtype=GRB.CONTINUOUS, name="lhs_ncw")
    model.addConstrs(
        lhs_ncw[m, c] == OWA_c[c] * yuejun_m[m] - gp.quicksum(WCO_mcj[m, c, j] for j in range(J))
        for m in range(M) for c in range(C))
    BUG = model.addVars(M, C, vtype=GRB.BINARY, name="BUG")
    model.addConstrs(((BUG[m, c] == 1) >> (lhs_ncw[m, c] >= eps)) for m in range(M) for c in range(C))
    model.addConstrs(((BUG[m, c] == 0) >> (lhs_ncw[m, c] <= eps0)) for m in range(M) for c in range(C))
    # If there is any NCW remaining ⇒ Prohibit the use of GW (for all j)
    model.addConstrs(((BUG[m, c] == 1) >> (WCG_mcj[m, c, j] <= eps0)) for m in range(M) for c in range(C) for j in range(J))

    # YU Remainder (City Level)
    lhs_yu = model.addVars(M, C, vtype=GRB.CONTINUOUS, name="lhs_yu")
    model.addConstrs(
        lhs_yu[m, c] ==
        gp.quicksum(WSA_cy[c, y] * yuejun_m[m] for y in range(Y)) -
        gp.quicksum(WDY_mycj.get((m, y, c, j), 0.0) for y in range(Y) for j in range(J))
        for m in range(M) for c in range(C))
    BYU = model.addVars(M, C, vtype=GRB.BINARY, name="BYU")
    model.addConstrs(((BYU[m, c] == 1) >> (lhs_yu[m, c] >= eps)) for m in range(M) for c in range(C))
    model.addConstrs(((BYU[m, c] == 0) >> (lhs_yu[m, c] <= eps0)) for m in range(M) for c in range(C))
    # Only apply to the objects (c,j) that can receive water: If there is a remaining YU ⇒ Disable NCW
    # Whether (c,j) can be supplied water by irrigation or by drawing water from the Bai Longjiang River (any y connectivity is sufficient)
    Y_cap_pairs = {(c, j) for c in range(C) for j in range(J)
                   if any(DYP_ycj[y, c, j] == 1 for y in range(Y))}
    Y_cap_by_c = {c: [j for j in range(J) if (c, j) in Y_cap_pairs] for c in range(C)}
    model.addConstrs(
        ((BYU[m, c] == 1) >> (WCO_mcj[m, c, j] <= eps0))
        for m in range(M) for c in range(C) for j in Y_cap_by_c[c])

    # The inter-city water transfer within the province is greater than or equal to 0; the external transfer volume of local water sources is less than or equal to 0 (using Big-M linearization)
    CRW_mcj = model.addVars(M, C, J, name="CRW_mcj")
    CWR_mcj = model.addVars(M, C, name="CWR_mcj")
    model.addConstrs((
        CRW_mcj[m, c, j] == gp.quicksum(CWSRCJ_mrcj.get((m, r, c, j), 0.0) for r in range(R)) +
        gp.quicksum(CWDWCJ_mwcj.get((m, w, c, j), 0.0) for w in range(W))
        + gp.quicksum(DCP[d, c] * WDD_md[m, d] for d in range(D))
        for m in range(M) for c in range(C) for j in range(J)), name="CRW_mcj")
    # Identify local libraries/factories (belonging to city c)
    R_local = {c: [r for r in range(R) if any(LRP_rcj[r, c, j] == 1 for j in range(J))] for c in range(C)}
    W_local = {c: [w for w in range(W) if any(LWP_wcj[w, c, j] == 1 for j in range(J))] for c in range(C)}
    D_local = {c: [d for d in range(D) if OCD_dc[d, c] == 1] for c in range(C)}
    model.addConstrs(
        CWR_mcj[m, c] ==
        gp.quicksum(CWSRCJ_mrcj.get((m, r, c2, j), 0.0) for r in R_local[c] for c2 in range(C) if c2 != c for j in range(J)) +
        gp.quicksum(CWDWCJ_mwcj.get((m, w, c2, j), 0.0) for w in W_local[c] for c2 in range(C) if c2 != c for j in range(J)) +
        gp.quicksum(WDD_md[m, d] for d in D_local[c])
        for m in range(M) for c in range(C))
    BCL = model.addVars(M, C, J, vtype=GRB.BINARY, name="BCL")
    model.addConstrs((BCL[m, c, j] == 1) >> (CRW_mcj[m, c, j] >= eps)  for m in range(M) for c in range(C) for j in range(J))
    model.addConstrs((BCL[m, c, j] == 0) >> (CRW_mcj[m, c, j] <= eps0) for m in range(M) for c in range(C) for j in range(J))
    model.addConstrs((BCL[m, c, j] == 1) >> (CWR_mcj[m, c] <= eps) for m in range(M) for c in range(C) for j in range(J))

    # ========== objectives ==========
    fW = model.addVar(vtype=GRB.CONTINUOUS, lb=0, name="fW")
    model.addConstr(fW == gp.quicksum((WD_mcj[m, c, j] - WC_mcj[m, c, j]) for m in range(M) for c in range(C) for j in range(J)))  # water deficit

    # Gini coefficient (upper triangular matrix, dimension reduction)
    model.addConstrs((
        RWCD_c[c] * gp.quicksum(WD_mcj[m, c, j] for m in range(M) for j in range(J)) ==
        gp.quicksum(WC_mcj[m, c, j] for m in range(M) for j in range(J))
        for c in range(C)), name="RWCD_def")
    pairs = [(c, d) for c in range(C) for d in range(c + 1, C)]
    abs_diff = model.addVars(pairs, vtype=GRB.CONTINUOUS, lb=0.0, name="abs_diff")
    model.addConstrs(abs_diff[c, d] >= RWCD_c[c] - RWCD_c[d] for (c, d) in pairs)
    model.addConstrs(abs_diff[c, d] >= RWCD_c[d] - RWCD_c[c] for (c, d) in pairs)
    jinixishu = model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=1, name="jinixishu")
    model.addConstr(jinixishu * (2 * C * gp.quicksum(RWCD_c[c] for c in range(C))) ==
                    2 * gp.quicksum(abs_diff[c, d] for (c, d) in pairs))
    fS = model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=100000, name="fS")
    model.addConstr(fS == jinixishu * 100000)

    # Ecological section runoff (PE ≤ min(1, Qe/NRE))
    Qe = model.addVars(M, O, vtype=GRB.CONTINUOUS, name="Qe")
    PE = model.addVars(M, O, vtype=GRB.CONTINUOUS, lb=0, ub=1, name="Pe")
    model.addConstrs(Qe[m, 0] == ER_me[m, 7] for m in range(M))
    model.addConstrs(Qe[m, 1] == ER_me[m, 10] for m in range(M))

    model.addConstrs(PE[m, o] <= Qe[m, o] / NRE_m_lx[m, o] for m in range(M) for o in range(O))
    model.addConstrs(PE[m, o] <= 1 for m in range(M) for o in range(O))
    fE = model.addVar(vtype=GRB.CONTINUOUS, lb = -10000, ub = 0, name="fE")
    model.addConstr(fE == -gp.quicksum(PE[m, o] for m in range(M) for o in range(O)) / (M * O) * 10000)

    return (fW, fS, fE, model,
            SWC_mcj, WCO_mcj, WCG_mcj, WC_mcj, IWR_mr, OFR_mr, SER_mr,
            LWSRCJ_mrcj, CWSRCJ_mrcj, LWDWCJ_mwcj, CWDWCJ_mwcj, WDY_mycj, WDD_md,
            ER_me, PE, RWCD_c, abs_diff)