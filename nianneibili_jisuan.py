import numpy as np                         # 导入numpy用于数值运算
import pandas as pd                        # 导入pandas用于数据处理与输出
from openpyxl import load_workbook         # 导入openpyxl用于读取Excel数据
import os                                 # 导入os用于文件路径操作

def nianneibili_jisuan(M, C, N):
    # 1. 路径和参数
    excel_path = f"Irrigation program.xlsx"
    wb = load_workbook(excel_path, data_only=True)        # 读取Excel文件，data_only=True表示取单元格实际值

    # 2. 读取区域sheet（顺序：关中、陕北、陕南），后续通过q索引
    ws_list = [wb["关中"], wb["陕北"], wb["陕南"]]

    # 3. 读取各情景的定额数据（按区域q分字典存储，每个q的数组形状为M×J）
    nnggde201, nnggde202, nnggde203 = {}, {}, {}
    nnggde351, nnggde352, nnggde353 = {}, {}, {}
    for q, wsq in enumerate(ws_list):                                                # 遍历每个区域
        nnggde201[q] = np.array([[cell.value for cell in row] for row in wsq["B2:I13"]]).reshape(M, N)      # 20年平
        nnggde202[q] = np.array([[cell.value for cell in row] for row in wsq["B17:I28"]]).reshape(M, N)     # 20年偏枯
        nnggde203[q] = np.array([[cell.value for cell in row] for row in wsq["B32:I43"]]).reshape(M, N)     # 20年特枯
        # nnggde203[q] = np.array([[cell.value for cell in row] for row in wsq["B17:I28"]]).reshape(M, N)     # 20年特枯
        nnggde351[q] = np.array([[cell.value for cell in row] for row in wsq["L2:S13"]]).reshape(M, N)      # 35年平
        nnggde352[q] = np.array([[cell.value for cell in row] for row in wsq["L17:S28"]]).reshape(M, N)     # 35年偏枯
        nnggde353[q] = np.array([[cell.value for cell in row] for row in wsq["L32:S43"]]).reshape(M, N)     # 35年特枯
        # nnggde353[q] = np.array([[cell.value for cell in row] for row in wsq["L17:S28"]]).reshape(M, N)     # 35年特枯

    # 4. 读取基准年种植结构（10个城市×8个作物），假设在“2020种植结构”sheet的B2:I11区域
    ws_zzjg = wb["2020种植结构"]
    zzjg = np.array([[cell.value for cell in row] for row in ws_zzjg["B2:I11"]]).reshape(C, N)

    # 5. 城市归属设置（前五为关中0，六七为陕北1，八九十为陕南2）
    area_q = [0]*5 + [1]*2 + [2]*3                  # 按城市顺序指定归属区域
    city_names = [f"城市{i+1}" for i in range(C)]    # 生成城市名列表，如 城市1，城市2...
    month_names = [f"{m+1}月" for m in range(M)]     # 生成月份名列表，如 1月, 2月...

    # 6. 汇总各情景所有区域的数据（nnggde系列变量），方便后续循环处理
    nnggde_all = {
        "20年平": nnggde201,
        "20年偏枯": nnggde202,
        "20年特枯": nnggde203,
        "35年平": nnggde351,
        "35年偏枯": nnggde352,
        "35年特枯": nnggde353
    }

    # 7. 计算：每个情景保存一个C城市×M月的二维数组
    scene_arrays = {}                                 # 用于存储每个情景的结果数组
    for scene, dde_dict in nnggde_all.items():        # 遍历每个情景
        arr = np.zeros((C, M))                        # 初始化本情景下的结果数组
        for city_idx in range(C):                     # 遍历每个城市
            q = area_q[city_idx]                      # 获取该城市归属的区域编号
            crop_weight = zzjg[city_idx, :]           # 获取该城市的作物结构（权重）
            if np.nansum(crop_weight) == 0:           # 防止全为0导致除零错误
                crop_weight = np.ones(N)
            dde = dde_dict[q]                         # 取得该区域本情景的定额矩阵(M×J)
            weighted_by_month = dde * crop_weight[None, :]      # 乘以作物结构得到加权后定额(M×J)
            sum_j = np.nansum(weighted_by_month, axis=1)        # 每月对作物加和，得每月加权总定额(M,)
            sum_total = np.nansum(weighted_by_month)            # 所有月加总，得全年加权总定额(标量)
            ratio_month = sum_j / sum_total if sum_total > 0 else np.zeros_like(sum_j) # 年内比例
            arr[city_idx, :] = np.round(ratio_month, 6)         # 结果保留6位小数
        scene_arrays[scene] = arr                               # 保存本情景结果

    # 定义新顺序索引（6~12月, 1~5月），Python索引从0开始
    month_order = list(range(5,12)) + list(range(0,5))
    reordered_month_names = [month_names[i] for i in month_order]

    scene_list = ["20年平", "20年偏枯", "20年特枯", "35年平", "35年偏枯", "35年特枯"]
    nianneibili_mcq = np.zeros((M, C, len(scene_list)))

    with pd.ExcelWriter(os.path.join("nongguan_nianneibili.xlsx")) as writer:
        for idx, scene in enumerate(scene_list):
            arr = scene_arrays[scene]
            arr_reorder = arr.T[month_order, :]  # (M, C)
            df = pd.DataFrame(arr_reorder, index=reordered_month_names, columns=city_names)
            df.to_excel(writer, sheet_name=scene)
            nianneibili_mcq[:, :, idx] = arr_reorder
    return nianneibili_mcq
# M, C, N = 12, 10, 8                    # 月份数、城市数、作物种类数
# nianneibili_mcq = nianneibili_jisuan(M, C, N)
# print(nianneibili_mcq)

