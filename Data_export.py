# === Imports ===
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from Data_input import Data_input

def Data_export(
        f3_val, f4_val, f5_val,
        SWC_mcj, WCO_mcj, WCG_mcj, WC_mcj,
        OFR_mr, IWR_mr, SER_mr, LWSRCJ_mrcj, LWDWCJ_mwcj, CWSRCJ_mrcj, CWDWCJ_mwcj,
        WDY_mycj, WDD_md, ER_me, PE, RWCD_c, abs_diff,
        guihuaqi, year, qianhou, leixing, M, C, J, R, E, W, D, Y, O, N, Q):

    (ERC_me, WD_mcj, WCLB_cj, WDG_mcj, WYR_mr, RFCR_cr, EFRR_rr, WDDR_dr, chuxvshui_r,
        LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
        IFWY_me, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
        SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, WSA_d, YHJW_c, WSA_cy, yuejun_m, RFDR_dr, NRE_m_lx, SKR_r, XLKR_r, one, zero,
        ob_pr,
        ERP, EWP, EDP, DCP,
        OCR_rc, OCW_wc, OCD_dc, ICD_dc, OBW_w
    ) = Data_input(year, guihuaqi, qianhou, M, C, J, R, E, W, D, Y, O, N, Q)

    # === Define result arrays for export ===
    SWC_array = np.zeros((M, C, J))
    WCO_array = np.zeros((M, C, J))
    WCG_array = np.zeros((M, C, J))
    WC_array = np.zeros((M, C, J))
    WDTL_array = np.zeros((M, C, J))
    IWR_array = np.zeros((M, R))
    OFR_array = np.zeros((M, R))
    SER_array = np.zeros((M, R))
    LWSRCJ_array = np.zeros((M, R, C, J), dtype=float)
    CWSRCJ_array = np.zeros((M, R, C, J), dtype=float)
    LWDWCJ_array = np.zeros((M, W, C, J), dtype=float)
    CWDWCJ_array = np.zeros((M, W, C, J), dtype=float)
    WDY_array = np.zeros((M, Y, C, J), dtype=float)
    WDD_array = np.zeros((M, D))
    DER_array = np.zeros((M, E))
    ER_array = np.zeros((M, E))
    GE_array = np.zeros((M, E))
    PE_array = np.zeros((M, O))
    RWCD_array = np.zeros((C))
    pairs = [(c, d) for c in range(C) for d in range(c + 1, C)]
    abs_diff_array = np.zeros((C, C))

    # === Extract values from model variables ===
    for m in range(M):
        for c in range(C):
            for j in range(J):
                SWC_array[m, c, j] = SWC_mcj[m, c, j].X
                WCO_array[m, c, j] = WCO_mcj[m, c, j].X
                WCG_array[m, c, j] = WCG_mcj[m, c, j].X
                WC_array[m, c, j] = WC_mcj[m, c, j].X
                WDTL_array[m, c, j] = WD_mcj[m, c, j] - WC_mcj[m, c, j].X
    for m in range(M):
        for r in range(R):
            IWR_array[m, r] = IWR_mr[m, r].X
            OFR_array[m, r] = OFR_mr[m, r].X
            SER_array[m, r] = SER_mr[m, r].X
    # for m in range(M):
    #     for c in range(C):
    #         for j in range(J):
    #             for r in range(R):
    #                 LWSRCJ_array[m, r, c, j] = LWSRCJ_mrcj[m, r, c, j].X
    #                 CWSRCJ_array[m, r, c, j] = CWSRCJ_mrcj[m, r, c, j].X
    #             for w in range(W):
    #                 LWDWCJ_array[m, w, c, j] = LWDWCJ_mwcj[m, w, c, j].X
    #                 CWDWCJ_array[m, w, c, j] = CWDWCJ_mwcj[m, w, c, j].X
    #             for y in range(Y):
    #                 WDY_array[m, y, c, j] = WDY_mycj[m, y, c, j].X

    # Only write variables that actually exist (non-existing indices naturally remain 0)
    def getX_or_zero(td, key):
        v = td.get(key)
        return v.X if v is not None else 0.0
    for (m, r, c, j), var in LWSRCJ_mrcj.items():
        LWSRCJ_array[m, r, c, j] = var.X
    for (m, r, c, j), var in CWSRCJ_mrcj.items():
        CWSRCJ_array[m, r, c, j] = var.X
    for (m, w, c, j), var in LWDWCJ_mwcj.items():
        LWDWCJ_array[m, w, c, j] = var.X
    for (m, w, c, j), var in CWDWCJ_mwcj.items():
        CWDWCJ_array[m, w, c, j] = var.X
    for (m, y, c, j), var in WDY_mycj.items():
        WDY_array[m, y, c, j] = var.X

    for m in range(M):
        for d in range(D):
            WDD_array[m, d] = WDD_md[m, d].X
    for m in range(M):
        for e in range(E):
            DER_array[m, e] = ER_me[m, e].X - ERC_me[m, e]
            ER_array[m, e] = ER_me[m, e].X
            # GE_array[m, e] = GE[m, e].X
    for m in range(M):
        for o in range(O):
            PE_array[m, o] = PE[m, o].X
    for c in range(C):
        RWCD_array[c] = RWCD_c[c].X
    # Only iterate over existing (c, d) with d > c, then mirror to (d, c)
    for (c, d) in pairs:
        val = abs_diff[c, d].X
        abs_diff_array[c, d] = val
        abs_diff_array[d, c] = val  # absolute difference is symmetric
    # Diagonal is naturally 0

    # Flatten 3D arrays into 2D arrays, e.g. (M, C*J)
    SWC_2d = SWC_array.reshape(M * C, J)
    WCO_2d = WCO_array.reshape(M * C, J)
    WCG_2d = WCG_array.reshape(M * C, J)
    WC_2d = WC_array.reshape(M * C, J)
    WDTL_2d = WDTL_array.reshape(M * C, J)
    IWR_2d = IWR_array.reshape(M, R)
    OFR_2d = OFR_array.reshape(M, R)
    SER_2d = SER_array.reshape(M, R)
    LWSRCJ_2d = LWSRCJ_array.reshape(M * R, C * J)
    CWSRCJ_2d = CWSRCJ_array.reshape(M * R, C * J)
    LWDWCJ_2d = LWDWCJ_array.reshape(M * W, C * J)
    CWDWCJ_2d = CWDWCJ_array.reshape(M * W, C * J)
    WDY_2d = WDY_array.reshape(M * Y, C * J)
    WDD_2d = WDD_array.reshape(M, D)
    DER_2d = DER_array.reshape(M, E)
    ER_2d = ER_array.reshape(M, E)
    GE_2d = GE_array.reshape(M, E)
    PE_2d = PE_array.reshape(M, O)

    RWCD_2d = RWCD_array.reshape(C)
    abs_diff_2d = abs_diff_array.reshape(C, C)

    DI_mc = (np.sum(CWDWCJ_array, axis=(1, 3)) + np.sum(CWSRCJ_array, axis=(1, 3)))
    DO_mc = np.sum(CWDWCJ_array, axis=(2, 3)) @ OCW_wc + np.sum(CWSRCJ_array,
                                                                axis=(2, 3)) @ OCR_rc + WDD_array @ OCD_dc  # inter-city outflow
    HJO_m = np.sum(np.sum(CWDWCJ_array, axis=(2, 3)) * OBW_w[np.newaxis, :], axis=1)  # Hanjiang outflow
    GWC_mc = np.sum(WCG_array, axis=2)  # groundwater
    WC_cj = np.sum(WC_array, axis=0)  # supplied water
    WDTL_cj = np.sum(WDTL_array, axis=0)  # flexible deficit
    GE_e = np.sum(GE_2d, axis=0) / 12
    PE_o = np.sum(PE_2d, axis=0) / 12
    GE_me = GE_2d
    PE_mo = PE_2d
    WDTL_mc = np.sum(WDTL_array, axis=2)  # flexible deficit
    WD_mc = np.sum(WD_mcj, axis=2)  # demand
    WLD_mc = WDTL_mc / WD_mc

    WD_c = np.sum(WD_mcj, axis=(0, 2))  # demand
    WC_c = np.sum(WC_cj, axis=1)
    WS_c = WD_c - WC_c
    WSF_c = WS_c / WD_c
    WD_cj = np.sum(WD_mcj, axis=(0))  # demand
    # ====== Combined indicators at city level ======
    WD_c_WC_c_WS_c_WSF_c = np.column_stack((WD_c, WC_c, WS_c, WSF_c))
    WD_c_WC_c_WS_c = np.column_stack((WD_c, WC_c, WS_c))
    LWC_c = np.sum(SWC_array, axis=(0, 2)) + np.sum(LWSRCJ_array, axis=(0, 1, 3)) + np.sum(LWDWCJ_array,
                                                                                           axis=(0, 1, 3))
    WCO_c = np.sum(WCO_array, axis=(0, 2))
    DI_c = np.sum(DI_mc, axis=0)
    WDY_c = np.sum(WDY_array, axis=(0, 1, 3))
    WCG_c = np.sum(WCG_array, axis=(0, 2))
    # ====== Combined supply sources ======
    LWC_c_WCO_c_DI_c_WDY_c_WCG_c = np.column_stack((LWC_c, WCO_c, DI_c, WDY_c, WCG_c))

    DW_cr = np.sum(CWSRCJ_array, axis=(0, 3)).T  # inflow from reservoirs
    DW_cw = np.sum(CWDWCJ_array, axis=(0, 3)).T  # inflow from waterworks / projects
    DW_cd = np.sum(WDD_array, axis=0) * ICD_dc.T
    DW_cy = np.sum(WDY_array, axis=(0, 3)).T
    # ====== Combined inflow decomposition ======
    DW_cr_DW_cw_DW_cd_DW_cy = np.column_stack((DW_cr, DW_cw, DW_cd, DW_cy))

    WCS_c = LWC_c + DI_c + WDY_c
    WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c = np.column_stack(
        (WD_cj, WD_c, WCS_c, WCG_c, WCO_c, WC_c, WS_c, WSF_c))

    # ====== Monthly deficit and potential supply (WS/WSU) ======
    WS_mc = np.sum(WD_mcj, axis=2) - np.sum(WC_array, axis=2)
    WSA_cy = np.asarray(WSA_cy)
    GWA_c = np.asarray(GWA_c)
    OWA_c = np.asarray(OWA_c)
    yuejun_m = np.asarray(yuejun_m)
    WSU_mc = (np.sum(yuejun_m[:, None, None] * WSA_cy[None, :, :], axis=2) - np.sum(WDY_array, axis=(1, 3)) +
             yuejun_m[:, None] * GWA_c[None, :] - np.sum(WCG_array, axis=2) + yuejun_m[:, None] * OWA_c[None, :] - np.sum(WCO_array, axis=2))
    WS_mc_WSU_mc = np.column_stack((WS_mc, WSU_mc)).reshape(M, 2, C)
    WS_mc_WSU_mc = np.transpose(WS_mc_WSU_mc, (0, 2, 1)).reshape(M, 2 * C)
    # ====== Monthly reservoir release (supply) ======
    WSR_mr = np.sum(LWSRCJ_array, axis=(2, 3)) + np.sum(CWSRCJ_array, axis=(2, 3))
    # ====== Combined by sector and city ======
    WS_cj = WD_cj - WC_cj
    RWS_cj = WS_cj / WD_cj
    WD_cj_WC_cj_WS_cj_RWS_cj = np.column_stack([WD_cj, WC_cj, WS_cj, RWS_cj])

    # Build column names: e.g., C0_J0, C0_J1, ..., etc.
    col_namesM = [f"M{m + 1}" for m in range(M)]
    col_namesC = [f"C{c + 1}" for c in range(C)]
    col_namesJ = [f"J{j + 1}" for j in range(J)]
    col_namesR = [f"R{r + 1}" for r in range(R)]
    col_namesCJ = [f"C{c}_J{j}" for c in range(C) for j in range(J)]
    col_namesD = [f"D{d + 1}" for d in range(D)]
    col_namesE = [f"E{e + 1}" for e in range(E)]
    col_namesO = [f"O{o + 1}" for o in range(O)]

    col_names_WD_c_WC_c_WS_c_WSF_c = ["需水量", "供水量", "缺水量", "缺水率"]
    col_names_LWC_c_WCO_c_DI_c_WDY_c_WCG_c = ["当地地表水", "非常规水", "省内外调水", "引黄", "地下水"]
    if guihuaqi == 20:
        col_names_DW_cr_DW_cw_DW_cd_DW_cy = ["石头河（宝鸡）", "冯家山（宝鸡）", "羊毛湾（咸阳）", "桃曲坡（铜川）",
                                             "玉皇阁（铜川）", "石堡川（延安）", "石门（汉中）", "安康（安康）",
                                             "林家村引水点（宝鸡）", "王家崖引水点（宝鸡）",
                                             "信邑沟引水点（宝鸡）", "大北沟引水点（咸阳）", "引乾济石（商洛）",
                                             "西郊引水点（咸阳）",
                                             "引冯济羊", "马栏引水", "禹门口抽黄", "东雷抽黄", "港口抽黄",
                                             "泥河沟引水", "盐环定扬黄定边", "延安引黄"]
    else:
        if qianhou == "1":
            col_names_DW_cr_DW_cw_DW_cd_DW_cy = ["小水河（宝鸡）", "石头河（宝鸡）", "冯家山（宝鸡）", "羊毛湾（咸阳）",
                                             "东庄（咸阳）", "桃曲坡（铜川）",
                                             "清峪（铜川）", "玉皇阁（铜川）", "石堡川（延安）", "石门（汉中）",
                                             "安康（安康）", "林家村引水点（宝鸡）", "王家崖引水点（宝鸡）",
                                             "信邑沟引水点（宝鸡）", "大北沟引水点（咸阳）", "引乾济石（商洛）",
                                             "西郊引水点（咸阳）", "引汉济渭（汉中）",
                                             "引冯济羊", "马栏引水", "引清济沋", "引嘉入汉", "禹门口抽黄",
                                             "东雷抽黄", "港口抽黄",
                                             "府谷引黄", "泥河沟引水", "盐环定扬黄定边", "延安引黄",
                                             "马镇引黄", "古贤引水枢纽", "白龙江引水工程"]
        else:
            col_names_DW_cr_DW_cw_DW_cd_DW_cy = ["小水河（宝鸡）", "石头河（宝鸡）", "冯家山（宝鸡）", "羊毛湾（咸阳）",
                                             "东庄（咸阳）", "桃曲坡（铜川）", "清峪（铜川）", "玉皇阁（铜川）", "石堡川（延安）",
                                             "石门（汉中）", "安康（安康）",
                                             "林家村引水点（宝鸡）", "王家崖引水点（宝鸡）", "信邑沟引水点（宝鸡）",
                                             "大北沟引水点（咸阳）", "引乾济石（商洛）", "西郊引水点（咸阳）", "引汉济渭（汉中）",
                                             "引冯济羊", "马栏引水", "引清济沋", "引嘉入汉",
                                             "禹门口抽黄", "东雷抽黄", "港口抽黄", "府谷引黄", "泥河沟引水", "盐环定扬黄定边",
                                             "延安引黄", "马镇引黄", "古贤引水枢纽", "黑山峡引水工程", "白龙江引水工程"]
    col_names_WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c = ["种植业", "林牧渔畜", "工业", "生态", "生活", "合计",
                                                              "地表水", "地下水", "非常规水", "合计", "缺水量",
                                                              "缺水率"]
    col_names_WS_mc_WSU_mc = ["西安(缺)", "西安(余)", "铜川(缺)", "铜川(余)", "宝鸡(缺)", "宝鸡(余)", "咸阳(缺)", "咸阳(余)", "渭南(缺)", "渭南(余)",
                              "延安(缺)", "延安(余)", "榆林(缺)", "榆林(余)", "汉中(缺)", "汉中(余)", "安康(缺)", "安康(余)", "商洛(缺)", "商洛(余)", ]
    col_names_WD_cj_WC_cj_WS_cj_RWS_cj = ["种植业(需水)", "林牧渔畜(需水)", "工业(需水)", "生态(需水)", "生活(需水)",
                                          "种植业(供水)", "林牧渔畜(供水)", "工业(供水)", "生态(供水)", "生活(供水)",
                                          "种植业(缺水)", "林牧渔畜(缺水)", "工业(缺水)", "生态(缺水)", "生活(缺水)",
                                          "种植业(缺水率)", "林牧渔畜(缺水率)", "工业(缺水率)", "生态(缺水率)",
                                          "生活(缺水率)"]
    # Build DataFrames
    SWC_df = pd.DataFrame(SWC_2d, columns=col_namesJ)
    WCO_df = pd.DataFrame(WCO_2d, columns=col_namesJ)
    WCG_df = pd.DataFrame(WCG_2d, columns=col_namesJ)
    WC_df = pd.DataFrame(WC_2d, columns=col_namesJ)
    WDTL_df = pd.DataFrame(WDTL_2d, columns=col_namesJ)
    IWR_df = pd.DataFrame(IWR_2d, columns=col_namesR)
    OFR_df = pd.DataFrame(OFR_2d, columns=col_namesR)
    SER_df = pd.DataFrame(SER_2d, columns=col_namesR)
    LWSRCJ_df = pd.DataFrame(LWSRCJ_2d, columns=col_namesCJ)
    CWSRCJ_df = pd.DataFrame(CWSRCJ_2d, columns=col_namesCJ)
    LWDWCJ_df = pd.DataFrame(LWDWCJ_2d, columns=col_namesCJ)
    CWDWCJ_df = pd.DataFrame(CWDWCJ_2d, columns=col_namesCJ)
    WDY_df = pd.DataFrame(WDY_2d, columns=col_namesCJ)
    WDD_df = pd.DataFrame(WDD_2d, columns=col_namesD)
    DER_df = pd.DataFrame(DER_2d, columns=col_namesE)
    ER_df = pd.DataFrame(ER_2d, columns=col_namesE)

    DI_mc_df = pd.DataFrame(DI_mc, columns=col_namesC)
    DO_mc_df = pd.DataFrame(DO_mc, columns=col_namesC)
    HJO_m_df = pd.DataFrame({'HJO_m': HJO_m})
    GWC_mc_df = pd.DataFrame(GWC_mc, columns=col_namesC)
    WC_cj_df = pd.DataFrame(WC_cj, columns=col_namesJ)
    WDTL_cj_df = pd.DataFrame(WDTL_cj, columns=col_namesJ)
    GE_e_df = pd.DataFrame({'GE_e': GE_e})
    PE_o_df = pd.DataFrame({'PE_o': PE_o})

    WLD_mc_df = pd.DataFrame(WLD_mc, columns=col_namesC)
    WDTL_mc_df = pd.DataFrame(WDTL_mc, columns=col_namesC)

    RWCD_c_df = pd.DataFrame({'RWCD_c': RWCD_2d})

    GE_me_df = pd.DataFrame(GE_me, columns=col_namesE)
    PE_mo_df = pd.DataFrame(PE_mo, columns=col_namesO)

    abs_diff_df = pd.DataFrame(abs_diff_2d, columns=col_namesC)
    WSR_mr_df = pd.DataFrame(WSR_mr, columns=col_namesR)
    WD_c_WC_c_WS_c_WSF_c_df = pd.DataFrame(WD_c_WC_c_WS_c_WSF_c, columns=col_names_WD_c_WC_c_WS_c_WSF_c)
    LWC_c_WCO_c_DI_c_WDY_c_WCG_c_df = pd.DataFrame(LWC_c_WCO_c_DI_c_WDY_c_WCG_c,
                                                   columns=col_names_LWC_c_WCO_c_DI_c_WDY_c_WCG_c)
    DW_cr_DW_cw_DW_cd_DW_cy_df = pd.DataFrame(DW_cr_DW_cw_DW_cd_DW_cy, columns=col_names_DW_cr_DW_cw_DW_cd_DW_cy)
    WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c_df = pd.DataFrame(WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c,
                                                                   columns=col_names_WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c)

    WS_mc_WSU_mc_df = pd.DataFrame(WS_mc_WSU_mc, columns=col_names_WS_mc_WSU_mc)
    WD_cj_WC_cj_WS_cj_RWS_cj_df = pd.DataFrame(WD_cj_WC_cj_WS_cj_RWS_cj, columns=col_names_WD_cj_WC_cj_WS_cj_RWS_cj)
    # Set row indices, e.g., months M1~M12 and cities
    SWC_df.index = [f"M{m + 1}_C{c + 1}" for m in range(M) for c in range(C)]
    WCO_df.index = [f"M{m + 1}_C{c + 1}" for m in range(M) for c in range(C)]
    WCG_df.index = [f"M{m + 1}_C{c + 1}" for m in range(M) for c in range(C)]
    WC_df.index = [f"M{m + 1}_C{c + 1}" for m in range(M) for c in range(C)]
    WDTL_df.index = [f"M{m + 1}_C{c + 1}" for m in range(M) for c in range(C)]
    IWR_df.index = [f"M{m + 1}" for m in range(M)]
    OFR_df.index = [f"M{m + 1}" for m in range(M)]
    SER_df.index = [f"M{m + 1}" for m in range(M)]
    LWSRCJ_df.index = [f"M{m + 1}_R{r + 1}" for m in range(M) for r in range(R)]
    CWSRCJ_df.index = [f"M{m + 1}_R{r + 1}" for m in range(M) for r in range(R)]
    LWDWCJ_df.index = [f"M{m + 1}_W{w + 1}" for m in range(M) for w in range(W)]
    CWDWCJ_df.index = [f"M{m + 1}_W{w + 1}" for m in range(M) for w in range(W)]
    WDY_df.index = [f"M{m + 1}_Y{y + 1}" for m in range(M) for y in range(Y)]
    WDD_df.index = [f"M{m + 1}" for m in range(M)]
    DER_df.index = [f"M{m + 1}" for m in range(M)]
    ER_df.index = [f"M{m + 1}" for m in range(M)]

    DI_mc_df.index = [f"M{m + 1}" for m in range(M)]
    DO_mc_df.index = [f"M{m + 1}" for m in range(M)]
    HJO_m_df.index = [f"M{m + 1}" for m in range(M)]
    GWC_mc_df.index = [f"M{m + 1}" for m in range(M)]
    WC_cj_df.index = [f"C{c + 1}" for c in range(C)]
    WDTL_cj_df.index = [f"C{c + 1}" for c in range(C)]
    GE_e_df.index = [f"E{e + 1}" for e in range(E)]
    PE_o_df.index = [f"E{o + 1}" for o in range(O)]
    GE_me_df.index = [f"M{m + 1}" for m in range(M)]
    PE_mo_df.index = [f"M{m + 1}" for m in range(M)]

    WLD_mc_df.index = [f"M{m + 1}" for m in range(M)]
    WDTL_mc_df.index = [f"M{m + 1}" for m in range(M)]

    RWCD_c_df.index = [f"C{c + 1}" for c in range(C)]
    abs_diff_df.index = [f"C{c + 1}" for c in range(C)]
    WS_mc_WSU_mc_df.index = [f"M{m + 1}" for m in range(M)]
    WSR_mr_df.index = [f"M{m + 1}" for m in range(M)]

    cities = ["西安市", "铜川市", "宝鸡市", "咸阳市", "渭南市",
              "延安市", "榆林市", "汉中市", "安康市", "商洛市"]

    # Assign city indices for city-level DataFrames
    WD_c_WC_c_WS_c_WSF_c_df.index = cities
    LWC_c_WCO_c_DI_c_WDY_c_WCG_c_df.index = cities
    DW_cr_DW_cw_DW_cd_DW_cy_df.index = cities
    WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c_df.index = cities
    WD_cj_WC_cj_WS_cj_RWS_cj_df.index = cities

    OBJ = [f3_val, f4_val, f5_val]
    OBJ_df = pd.DataFrame([OBJ], columns=["f3", "f4", "f5"])

    # Save all results to an Excel file
    output_path = f"gurobi_results{year}{guihuaqi}{qianhou}{leixing}.xlsx"
    with pd.ExcelWriter(output_path) as writer:
        SWC_df.to_excel(writer, sheet_name="SWC_mcj")
        WCO_df.to_excel(writer, sheet_name="WCO_mcj")
        WCG_df.to_excel(writer, sheet_name="WCG_mcj")
        WC_df.to_excel(writer, sheet_name="WC_mcj")
        WDTL_df.to_excel(writer, sheet_name="WDTL_mcj")
        IWR_df.to_excel(writer, sheet_name="IWR_mr")
        OFR_df.to_excel(writer, sheet_name="OFR_mr")
        SER_df.to_excel(writer, sheet_name="SER_mr")
        WSR_mr_df.to_excel(writer, sheet_name="WSR_mr")
        LWSRCJ_df.to_excel(writer, sheet_name="LWSRCJ_mrcj")
        CWSRCJ_df.to_excel(writer, sheet_name="CWSRCJ_mrcj")
        LWDWCJ_df.to_excel(writer, sheet_name="LWDWCJ_mwcj")
        CWDWCJ_df.to_excel(writer, sheet_name="CWDWCJ_mwcj")
        WDY_df.to_excel(writer, sheet_name="WDY_mycj")
        WDD_df.to_excel(writer, sheet_name="WDD_md")
        DER_df.to_excel(writer, sheet_name="DER_me")
        ER_df.to_excel(writer, sheet_name="ER_me")

        DI_mc_df.to_excel(writer, sheet_name="DI_mc")
        DO_mc_df.to_excel(writer, sheet_name="DO_mc")
        HJO_m_df.to_excel(writer, sheet_name="HJO_m")
        GWC_mc_df.to_excel(writer, sheet_name="GWC_mc")
        WC_cj_df.to_excel(writer, sheet_name="WC_cj")
        WDTL_cj_df.to_excel(writer, sheet_name="WDTL_cj")
        GE_e_df.to_excel(writer, sheet_name="GE_e")
        PE_o_df.to_excel(writer, sheet_name="PE_o")
        GE_me_df.to_excel(writer, sheet_name="GE_me")
        PE_mo_df.to_excel(writer, sheet_name="PE_mo")

        RWCD_c_df.to_excel(writer, sheet_name="RWCD_c")
        abs_diff_df.to_excel(writer, sheet_name="abs_diff")

        WD_c_WC_c_WS_c_WSF_c_df.to_excel(writer, sheet_name="WD_c_WC_c_WS_c_WSF_c_df")
        LWC_c_WCO_c_DI_c_WDY_c_WCG_c_df.to_excel(writer, sheet_name="LWC_c_WCO_c_DI_c_WDY_c_WCG_c_df")
        DW_cr_DW_cw_DW_cd_DW_cy_df.to_excel(writer, sheet_name="DW_cr_DW_cw_DW_cd_DW_cy_df")
        WD_cj_WD_c_WCS_c_WCG_c_WCO_c_WC_c_WS_c_WSF_c_df.to_excel(writer, sheet_name="gxfx_df")
        WD_cj_WC_cj_WS_cj_RWS_cj_df.to_excel(writer, sheet_name="WD_cj_WC_cj_WS_cj_RWS")

        WLD_mc_df.to_excel(writer, sheet_name="WLD_mc")
        WDTL_mc_df.to_excel(writer, sheet_name="WDTL_mc")
        WS_mc_WSU_mc_df.to_excel(writer, sheet_name="WS_mc_WSU_mc")
        OBJ_df.to_excel(writer, sheet_name="OBJ")
