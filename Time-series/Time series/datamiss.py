import os
import pandas as pd

FEATURES = [
    "AMB_TEMP", "CO", "NO", "NO2", "NOx", "O3",
    "PM10", "PM2.5", "RAINFALL", "RH", "SO2",
    "WD_HR", "WIND_DIREC", "WIND_SPEED", "WS_HR"
]

def check_missing_rate(folder_path="air_qaulity_data", years=[2023, 2024]):
    for year in years:
        file_path = os.path.join(folder_path, f"林口_{year}.csv")
        if not os.path.exists(file_path):
            print(f" 檔案不存在: {file_path}")
            continue

        # 資料轉成長格式
        df_raw = pd.read_csv(file_path)
        df_long = pd.melt(
            df_raw,
            id_vars=["測站", "日期", "測項"],
            value_vars=[f"{i:02d}" for i in range(24)],
            var_name="Hour",
            value_name="Value"
        )
        df_long["Hour"] = df_long["Hour"].astype(int)
        df_long["timestamp"] = pd.to_datetime(df_long["日期"].str.strip(), errors="coerce") + pd.to_timedelta(df_long["Hour"], unit="h")
        df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

        print(f"\n===== {year} 年缺值統計 =====")
        total_all = df_long["Value"].shape[0]
        missing_all = df_long["Value"].isna().sum()
        missing_rate_all = (missing_all / total_all) * 100 if total_all > 0 else 0
        print(f"{'測項':<12} {'Total':>10} {'Missing':>10} {'Missing Rate (%)':>18}")
        print("-" * 52)
        print(f"{'ALL':<12} {total_all:>10} {missing_all:>10} {missing_rate_all:>18.2f}")
        
        for feature in FEATURES:
            df_target = df_long[df_long["測項"] == feature]
            total = df_target["Value"].shape[0]
            missing = df_target["Value"].isna().sum()
            missing_rate = (missing / total) * 100 if total > 0 else 0
            print(f"{feature:<12} {total:>10} {missing:>10} {missing_rate:>18.2f}")


check_missing_rate(years=[2018,2019,2020,2021,2022,2023,2024])
