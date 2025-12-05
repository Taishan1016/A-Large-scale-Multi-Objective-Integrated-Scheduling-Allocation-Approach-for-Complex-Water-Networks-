import numpy as np                         # Import numpy for numerical operations
import pandas as pd                        # Import pandas for data processing and output
from openpyxl import load_workbook         # Import openpyxl to read Excel data
import os                                 # Import os for file path operations

def Shuiwennian_jisuan():
    excel_path = f"Irrigation program.xlsx"  # Input Excel file path
    wb = load_workbook(excel_path, data_only=True)        # Read Excel file, data_only=True means taking the actual values of cells
    wsjg, wsde = [wb["2020种植结构"], wb["水平年灌溉定额"]]  # Get the specific sheets

    N, L, C, S = 8, 11, 10, 3  # Define constants for dimensions

    ngjg = np.array([[cell.value for cell in row] for row in wsjg["B2:I11"]]).reshape(C, N)  # Reshape data for irrigation structure
    lmjg = np.array([[cell.value for cell in row] for row in wsjg["K2:U11"]]).reshape(C, L)  # Reshape data for forest-grass irrigation structure

    ngde = np.array([[cell.value for cell in row] for row in wsde["B2:Y11"]]).reshape(C, N, S)  # Reshape data for irrigation quota
    lmde = np.array([[cell.value for cell in row] for row in wsde["B15:AH24"]]).reshape(C, L, S)  # Reshape data for forest-grass irrigation quota

    yongshuiN = np.zeros((C, N, S))  # Initialize the array for agricultural water usage
    yongshuiL = np.zeros((C, L, S))  # Initialize the array for forest-grass water usage
    for c in range(C):
        for n in range(N):
            for s in range(S):
                yongshuiN[c][n][s] = (ngjg[c][n] * 1000) * (ngde[c][n][s] * 15 / 10000) * 0.71 * 0.9 * 1.06  # Convert to 10,000 m³ per hectare
    for c in range(C):
        for l in range(4):
            for s in range(S):
                yongshuiL[c][l][s] = (lmjg[c][l]) * (lmde[c][l][s] * 15 / 10000) * 0.71 * 0.9 * 1.06  # Convert to 10,000 m³ per hectare
        for l in range(4, 10):
            for s in range(S):
                yongshuiL[c][l][s] = (lmjg[c][l]) * (lmde[c][l][s] / 1000 / 10000 * 365)  # Convert to 10,000 m³ per hectare
        for s in range(S):
            yongshuiL[c][10][s] = (lmjg[c][10]) * (lmde[c][10][s] * 15 / 10000)  # Convert to 10,000 m³ per hectare
    yongshuiN_cs = np.sum(yongshuiN, axis = (1))  # Sum the agricultural water usage
    yongshuiL_cs = np.sum(yongshuiL, axis = (1))  # Sum the forest-grass water usage

    yongshuiN_bili_cs = np.zeros((C, S))  # Initialize the array for the ratio of agricultural water usage
    yongshuiL_bili_cs = np.zeros((C, S))  # Initialize the array for the ratio of forest-grass water usage
    for s in range(S):
        for c in range(C):
            yongshuiN_bili_cs[c][s] = yongshuiN_cs[c][s] / yongshuiN_cs[c][1]  # Calculate the ratio for agricultural water
            yongshuiL_bili_cs[c][s] = yongshuiL_cs[c][s] / yongshuiL_cs[c][1]  # Calculate the ratio for forest-grass water

    # Define city names and hydrological year labels
    cities = ["Xi'an", "Tongchuan", "Baoji", "Xianyang", "Weinan", "Yan'an", "Yulin", "Hanzhong", "Ankang", "Shangluo"]
    Season = ["Flood", "Normal", "Drought"]

    # Construct DataFrames for the results
    df_N = pd.DataFrame(yongshuiN_cs, index=cities, columns=Season)  # DataFrame for agricultural water usage
    df_L = pd.DataFrame(yongshuiL_cs, index=cities, columns=Season)  # DataFrame for forest-grass water usage
    df_NB = pd.DataFrame(yongshuiN_bili_cs, index=cities, columns=Season)  # DataFrame for agricultural water usage ratio
    df_LB = pd.DataFrame(yongshuiL_bili_cs, index=cities, columns=Season)  # DataFrame for forest-grass water usage ratio

    # Write the results to an Excel file
    output_path = f"Summary of water consumption and proportion by hydrological year.xlsx"
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df_N.to_excel(writer, sheet_name="Agricultural Water Usage")
        df_L.to_excel(writer, sheet_name="Forest-Grass Water Usage")
        df_NB.to_excel(writer, sheet_name="Agricultural Water Usage Ratio")
        df_LB.to_excel(writer, sheet_name="Forest-Grass Water Usage Ratio")

    one_array = np.ones((C, S))  # Array of ones for later calculations
    yongshui_bili_csj = np.stack([yongshuiN_bili_cs, yongshuiL_bili_cs, one_array, one_array, one_array], axis=-1)  # Stack the ratios for all categories

    return yongshui_bili_csj

# yongshui_bili_csj = Shuiwennian_jisuan()
# print(yongshui_bili_csj)
# print(yongshui_bili_csj.shape)
