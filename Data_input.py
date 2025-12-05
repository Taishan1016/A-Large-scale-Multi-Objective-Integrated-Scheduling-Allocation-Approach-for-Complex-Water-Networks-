# === Imports ===
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from openpyxl import load_workbook
import matplotlib.pyplot as plt
# from Cengci_jisuan import Cengci_jisuan
from Shuiwennian_jisuan import Shuiwennian_jisuan
from nianneibili_jisuan import nianneibili_jisuan
import os

def Data_input(year, guihuaqi, qianhou, M, C, J, R, E, W, D, Y, O, N, Q):
    excel_path = f"parameters.xlsx"
    excel_path_2 = f"Hydrological station runoff.xlsx"
    excel_path_3 = f"Planning water demand.xlsx"

    wb = load_workbook(excel_path, data_only=True)
    wb2 = load_workbook(excel_path_2, data_only=True)
    wb3 = load_workbook(excel_path_3, data_only=True)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    # === Excel Helper ===
    def read_named_range(wb, range_name):
        named_range = wb.defined_names[range_name]
        for title, coord in named_range.destinations:
            ws = wb[title]
            data = ws[coord]
            return pd.DataFrame([[cell.value for cell in row] for row in data])

    # 调用函数
    # _, GTB = Cengci_jisuan()
    WD_cj_GH = read_named_range(wb3, f'WD_cj{guihuaqi}').values.reshape(C, J).astype(np.float64)
    yongshui_bili_csj = Shuiwennian_jisuan()
    nianneibili_mcqj = np.zeros((M, C, Q, J), dtype=np.float64)
    yuejun_m = read_named_range(wb, 'yuejun_m').values.reshape(M)
    yuejun_m_fill = yuejun_m[:, np.newaxis, np.newaxis]
    yuejun_mcq = np.tile(yuejun_m_fill, (1, C, Q))
    for j in range(1, J):
        nianneibili_mcqj[:, :, :, j] = yuejun_mcq
    nianneibili_mcq = nianneibili_jisuan(M, C, N)
    nianneibili_mcqj[:, :, :, 0] = nianneibili_mcq
    WD_mcj = np.zeros((M, C, J))
    WD_cj = np.zeros((C, J))
    for c in range(C):
        for j in range(J):
            if guihuaqi == 20:
                for m in range(M):
                    if year == "14":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 1, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 0, j]
                    elif year == "04":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 2, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 1, j]
                    elif year == "97":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 2, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 2, j]
            elif guihuaqi == 35:
                for m in range(M):
                    if year == "14":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 1, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 3, j]
                    elif year == "04":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 2, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 4, j]
                    elif year == "97":
                        WD_cj[c, j] = WD_cj_GH[c, j] * yongshui_bili_csj[c, 2, j]
                        WD_mcj[m, c, j] = WD_cj[c, j] * nianneibili_mcqj[m, c, 5, j]
    # WDG_mcj = GTB * WD_mcj
    # WDG_mcj = WDG_mcj.reshape(M, C, J).astype(np.float64)
    WD_mcj = WD_mcj.reshape(M, C, J).astype(np.float64)
    WCLB = read_named_range(wb, f'WCLB_jc{year}{guihuaqi}').values.reshape(J, C).astype(np.float64)
    WCLB_cj = np.minimum(WCLB.T, WD_mcj.sum(axis=0))  # 先 sum 得到 (C, J)，再转置成 (J, C)
    # WCLB_jc = min(sum(WD_mcj for j in range(J)), WCLB)
    WYR_mr = read_named_range(wb2, f'WYR_mr{year}{guihuaqi}').values.reshape(M, R).astype(np.float64)
    XLKR_r = list(map(float, read_named_range(wb, f'XLKR_r{guihuaqi}').values.reshape(R).astype(np.float64)))
    SKR_r = list(map(float, read_named_range(wb, f'SKR_r{guihuaqi}').values.reshape(R).astype(np.float64)))
    ERC_me = read_named_range(wb, 'ERC_me').values.reshape(M, E).astype(np.float64)
    one = np.ones(1).reshape(1).astype(np.float64)  # 创建一个 1
    zero = np.zeros(1).reshape(1).astype(np.float64) # 创建一个 0
    IFWY_me = read_named_range(wb2, f'IFWY_me{year}{guihuaqi}').values.reshape(M, E).astype(np.float64)
    LRP_rcj = read_named_range(wb, f'LWSRCJ_mrcj_panduan{guihuaqi}').values.reshape(R, C, J).astype(np.float64)
    LWP_wcj = read_named_range(wb, f'LWDWCJ_mwcj_panduan{guihuaqi}').values.reshape(W, C, J).astype(np.float64)
    CRP_rcj = read_named_range(wb, f'CWSRCJ_mrcj_panduan{guihuaqi}').values.reshape(R, C, J).astype(np.float64)
    CWP_wcj = read_named_range(wb, f'CWDWCJ_mwcj_panduan{guihuaqi}').values.reshape(W, C, J).astype(np.float64)
    RP_rcj = LRP_rcj + CRP_rcj
    WP_wcj = LWP_wcj + CWP_wcj

    ERP = read_named_range(wb, f'ERP_er{guihuaqi}').values.reshape(E, R).astype(np.float64)
    EWP = read_named_range(wb, f'EWP_ew{guihuaqi}').values.reshape(E, W).astype(np.float64)
    EDP = read_named_range(wb, f'EDP_ed{guihuaqi}').values.reshape(E, D).astype(np.float64)
    DCP = read_named_range(wb, f'DCP_dc{guihuaqi}').values.reshape(D, C).astype(np.float64)


    DYP_ycj = read_named_range(wb, f'WDY_mycj_panduan{guihuaqi}{qianhou}').values.reshape(Y, C, J).astype(np.float64)
    EFRR_rr = read_named_range(wb2, f'EFRR_rr{guihuaqi}').values.reshape(R, R).astype(np.float64)
    EFRE_re = read_named_range(wb2, f'EFRE_re{guihuaqi}').values.reshape(R, E).astype(np.float64)
    EFER_er = read_named_range(wb2, f'EFER_er{guihuaqi}').values.reshape(E, R).astype(np.float64)
    EFEE_ee = read_named_range(wb2, f'EFEE_ee{guihuaqi}').values.reshape(E, E).astype(np.float64)


    EFWE_we = read_named_range(wb2, f'EFWE_we{guihuaqi}').values.reshape(W, E).astype(np.float64)
    EFCE_ce = read_named_range(wb2, f'EFCE_ce{guihuaqi}').values.reshape(C, E).astype(np.float64)
    EFDE_de = read_named_range(wb2, f'EFDE_de{guihuaqi}').values.reshape(D, E).astype(np.float64)
    RFCR_cr = read_named_range(wb2, f'RFCR_cr{guihuaqi}').values.reshape(C, R).astype(np.float64)
    RFDR_dr = read_named_range(wb2, f'RFDR_dr{guihuaqi}').values.reshape(D, R).astype(np.float64)
    WDDR_dr = read_named_range(wb2, f'WDDR_dr{guihuaqi}').values.reshape(D, R).astype(np.float64)
    WSA_r = list(map(float, read_named_range(wb, f'WSA_r{guihuaqi}').values.reshape(R).astype(np.float64)))
    WSA_w = list(map(float, read_named_range(wb, f'WSA_w{guihuaqi}').values.reshape(W).astype(np.float64)))
    WSA_d = list(map(float, read_named_range(wb, f'WSA_d{guihuaqi}').values.reshape(D).astype(np.float64)))
    YHJW_c = list(map(float, read_named_range(wb, f'YHJW_c').values.reshape(C).astype(np.float64)))
    WSA_cy = read_named_range(wb, f'WSA_cy{guihuaqi}{qianhou}').values.reshape(C, Y).astype(np.float64)
    SWA_c = list(map(float, read_named_range(wb, f'SWA_c{guihuaqi}{qianhou}').values.reshape(C).astype(np.float64)))
    GWA_c = list(map(float, read_named_range(wb, f'GWA_c{guihuaqi}').values.reshape(C).astype(np.float64)))
    OWA_c = list(map(float, read_named_range(wb, f'OWA_c{guihuaqi}').values.reshape(C).astype(np.float64)))

    yuejun_m = list(map(float, read_named_range(wb, 'yuejun_m').values.reshape(M).astype(np.float64)))
    NRE_m_lx = read_named_range(wb, 'NRE_m_lx').values.reshape(M, O).astype(np.float64)

    chuxvshui_r = read_named_range(wb, f'chuxvshui_r{year}{guihuaqi}').values.reshape(R).astype(np.float64)
    ob_pr = read_named_range(wb, 'ob_pr').values.reshape(6, 3)

    OCR_rc = read_named_range(wb, f'OCR_rc{guihuaqi}').values.reshape(R, C)
    OCW_wc = read_named_range(wb, f'OCW_wc{guihuaqi}').values.reshape(W, C)
    OCD_dc = read_named_range(wb, f'OCD_dc{guihuaqi}').values.reshape(D, C)
    ICD_dc = read_named_range(wb, f'ICD_dc{guihuaqi}').values.reshape(D, C)

    OBW_w = read_named_range(wb, f'OBW_w{guihuaqi}').values.reshape(W)

    # === 导出 WD_mcj 和 WDG_mcj 到 Excel ===
    output_path = f"Water demand.xlsx"
    with pd.ExcelWriter(output_path) as writer:
        for j in range(J):
            df_wd = pd.DataFrame(WD_mcj[:, :, j], columns=[f"城市{i+1}" for i in range(C)])
            df_wd.index = [f"{m+1}月" for m in range(M)]
            df_wd.to_excel(writer, sheet_name=f"WD_部门{j+1}")

            # df_wdg = pd.DataFrame(WDG_mcj[:, :, j], columns=[f"城市{i+1}" for i in range(C)])
            # df_wdg.index = [f"{m+1}月" for m in range(M)]
            # df_wdg.to_excel(writer, sheet_name=f"WDG_部门{j+1}")


    return (
        ERC_me, WD_mcj, WCLB_cj, 0, WYR_mr, RFCR_cr, EFRR_rr, WDDR_dr, chuxvshui_r,
        LRP_rcj, LWP_wcj, CRP_rcj, CWP_wcj, DYP_ycj, RP_rcj, WP_wcj,
        IFWY_me, EFRE_re, EFWE_we, EFCE_ce, EFDE_de, EFER_er, EFEE_ee,
        SWA_c, GWA_c, OWA_c, WSA_r, WSA_w, WSA_d, YHJW_c, WSA_cy, yuejun_m, RFDR_dr, NRE_m_lx, SKR_r, XLKR_r, one, zero,
        ob_pr,
        ERP, EWP, EDP, DCP,
        OCR_rc, OCW_wc, OCD_dc, ICD_dc, OBW_w)


