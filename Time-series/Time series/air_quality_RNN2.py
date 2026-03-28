import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# ─────────── 用隨機森林補值 ───────────
def fill_missing_with_rf(df, target_col="Value"):
    df = df.copy()
    df["year"] = df.index.year
    df["month"] = df.index.month
    df["day"] = df.index.day
    df["hour"] = df.index.hour

    features = ["year", "month", "day", "hour"]

    known = df[df[target_col].notna()]
    unknown = df[df[target_col].isna()]

    if len(unknown) == 0 or len(known) == 0:
        return df[target_col]

    X_train = known[features]
    y_train = known[target_col]
    X_missing = unknown[features]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_missing)
    df.loc[df[target_col].isna(), target_col] = y_pred

    return df[target_col]

# ─────────── 資料預處理 ───────────
def preprocess_data_for_years(folder_path, years, target_feature, window_size):
    all_values = []
    timestamps = []

    for year in years:
        file_path = os.path.join(folder_path, f"林口_{year}.csv")
        df_raw = pd.read_csv(file_path)
        df_long = pd.melt(
            df_raw,
            id_vars=["測站", "日期", "測項"],
            value_vars=[f"{i:02d}" for i in range(24)],
            var_name="Hour",
            value_name="Value"
        )
        df_long["Hour"] = df_long["Hour"].astype(int)
        df_long["timestamp"] = pd.to_datetime(df_long["日期"].str.strip(), errors='coerce') + pd.to_timedelta(df_long["Hour"], unit="h")
        df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

        # 取出目標測項並補值
        df_target = df_long[df_long["測項"] == target_feature].sort_values("timestamp")

        df_target = df_target.set_index("timestamp")
        df_target["Value"] = fill_missing_with_rf(df_target, "Value")

        values = df_target["Value"].values
        ts = df_target.index.to_numpy()

        # ── 雨量特別：先做 log1p 以減少極端值壓力 ──
        if target_feature == "RAINFALL":
            values = np.log1p(values)

        # 風向特別：轉成 sin/cos 兩維
        if target_feature in ["WD_HR", "WIND_DIREC"]:
            radians = np.deg2rad(values)
            values = np.column_stack([np.sin(radians), np.cos(radians)])
        else:
            values = values.reshape(-1, 1)

        all_values.extend(values)
        timestamps.extend(ts)

    all_values = np.array(all_values)

    def create_sequences(values, window_size):
        X, y = [], []
        for i in range(len(values) - window_size):
            X.append(values[i:i + window_size])
            y.append(values[i + window_size])
        return np.array(X), np.array(y)

    X, y = create_sequences(all_values, window_size)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), timestamps, all_values


# ─────────── 模型定義 (RNN) ───────────
class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


# ─────────── 暴雨加權損失：只給 RAINFALL 用 ───────────
class WeightedMSELoss(nn.Module):
    def __init__(self, threshold_mm_per_hr=20.0, extreme_weight=20.0):
        super().__init__()
        self.threshold_log = np.log1p(threshold_mm_per_hr)
        self.extreme_weight = float(extreme_weight)

    def forward(self, pred, target):
        # target / pred 都在 log1p 尺度
        weights = torch.where(target > self.threshold_log, self.extreme_weight, 1.0)
        return torch.mean(weights * (pred - target) ** 2)


def train_model(model, train_loader, num_epochs=50, lr=0.001, patience=5, min_delta=1e-4, loss_fn=None):
  
    criterion = loss_fn if loss_fn is not None else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    epoch_losses = []

    best_loss = float("inf")
    wait = 0  # 紀錄沒進步的 epoch 次數

    for epoch in range(num_epochs):
        batch_losses = []
        for batch_x, batch_y in train_loader:
            output = model(batch_x)
            loss = criterion(output, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        avg_loss = np.mean(batch_losses) if batch_losses else float("inf")
        epoch_losses.append(avg_loss)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.6f}")

        # Early Stopping 檢查
        if avg_loss < best_loss - min_delta:
            best_loss = avg_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Loss 未改善，提前停止於 Epoch {epoch+1}")
                break

    return epoch_losses


# ─────────── 預測與繪圖 (加上 95% CI) ───────────
def predict_and_plot(model, X_test, y_test, timestamps, window_size, feature_name, save_path, ci_level=0.95):
    model.eval()
    with torch.no_grad():
        preds = model(X_test).numpy()
    actual = y_test.numpy()

    # RAINFALL 在預測輸出與真值都需要從 log1p 還原
    if feature_name == "RAINFALL":
        preds = np.expm1(preds)
        actual = np.expm1(actual)

    plot_timestamps = timestamps[window_size:]

    # 如果是風向，要轉回角度（風向沒有 log 轉換）
    if feature_name in ["WD_HR", "WIND_DIREC"]:
        pred_angles = np.rad2deg(np.arctan2(preds[:, 0], preds[:, 1])) % 360
        actual_angles = np.rad2deg(np.arctan2(actual[:, 0], actual[:, 1])) % 360
        preds_plot, actual_plot = pred_angles, actual_angles
    else:
        preds_plot, actual_plot = preds.squeeze(), actual.squeeze()

    # ---- 信賴區間計算（以殘差常態近似）----
    residuals = actual_plot - preds_plot
    sigma = np.std(residuals) if residuals.size > 1 else 0.0
    z = 1.96  # 對應 95% CI
    ci_upper = preds_plot + z * sigma
    ci_lower = preds_plot - z * sigma

    # 指標
    mae = np.mean(np.abs(preds_plot - actual_plot))
    rmse = np.sqrt(np.mean((preds_plot - actual_plot) ** 2))
    mask = actual_plot != 0
    mape = np.mean(np.abs((preds_plot[mask] - actual_plot[mask]) / actual_plot[mask])) * 100 if np.any(mask) else np.nan

    plt.figure(figsize=(15, 5))
    plt.plot(plot_timestamps, actual_plot, label="Actual", alpha=0.7)
    plt.plot(plot_timestamps, preds_plot, label="Predicted", alpha=0.7)
    plt.fill_between(plot_timestamps, ci_lower, ci_upper, color="gray", alpha=0.3, label="95% CI")
    plt.title(f"RNN Prediction for {feature_name} (2024)\nMAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")
    plt.xlabel("Time")
    plt.ylabel(feature_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    return mae, rmse, mape


# ─────────── 畫歷年趨勢圖 ───────────
def plot_historical_trend(folder, years, feature_name, save_path):
    _, _, timestamps, values = preprocess_data_for_years(folder, years, feature_name, window_size=1)

    if feature_name in ["WD_HR", "WIND_DIREC"]:
        angles = np.rad2deg(np.arctan2(values[:, 0], values[:, 1])) % 360
        values_plot = angles
    else:
        # RAINFALL 在這裡 values 是 preprocess 後的序列單點，非還原值
        # 為避免誤解，這裡顯示原始尺度的趨勢，比較直觀
        if feature_name == "RAINFALL":
            values_plot = np.expm1(values.squeeze())
        else:
            values_plot = values.squeeze()

    plt.figure(figsize=(15, 5))
    plt.plot(timestamps, values_plot, label=f"{feature_name} Trend", alpha=0.8)
    plt.title(f"Historical Trend for {feature_name} ({years[0]}-{years[-1]})")
    plt.xlabel("Time")
    plt.ylabel(feature_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ─────────── 畫 loss 曲線 ───────────
def plot_loss_curve(losses, feature_name, save_path):
    plt.figure(figsize=(15, 5))
    plt.plot(range(1, len(losses)+1), losses, marker="o")
    plt.title(f"Training Loss Curve for {feature_name} (RNN)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ─────────── 主程式：訓練並儲存所有結果 ───────────
if __name__ == "__main__":
    # 使用腳本所在目錄的絕對路徑
    script_dir = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(script_dir, "air_quality_data")
    
    # 建立輸出資料夾
    output_dir = os.path.join(script_dir, "RNN_results")
    os.makedirs(output_dir, exist_ok=True)
    
    window_size = 24

    feature_options = [
        "AMB_TEMP", "CO"
    ]

    # 儲存所有指標
    metrics_summary = []

    print("開始訓練所有 feature (RNN)...")
    for feature in feature_options:
        print(f"\n{'='*60}")
        print(f"→ 正在處理: {feature}")
        print(f"{'='*60}")
        
        # 訓練資料 (2018-2023)
        X_train, y_train, _, _ = preprocess_data_for_years(folder, [2018, 2019, 2020, 2021, 2022, 2023], feature, window_size)
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

        model = RNNModel(input_size=X_train.shape[-1])

        # RAINFALL 用暴雨加權；其餘用 MSE
        loss_fn = WeightedMSELoss(threshold_mm_per_hr=20.0, extreme_weight=10.0) if feature == "RAINFALL" else nn.MSELoss()
        losses = train_model(model, train_loader, num_epochs=50, loss_fn=loss_fn)

        # 測試資料 (2024)
        X_test, y_test, test_timestamps, _ = preprocess_data_for_years(folder, [2024], feature, window_size)
        
        # 儲存預測圖
        pred_path = os.path.join(output_dir, f"{feature}_prediction.png")
        mae, rmse, mape = predict_and_plot(model, X_test, y_test, test_timestamps, window_size, feature, pred_path)
        
        # 儲存趨勢圖
        trend_path = os.path.join(output_dir, f"{feature}_trend.png")
        plot_historical_trend(folder, [2018, 2019, 2020, 2021, 2022, 2023, 2024], feature, trend_path)

        # 儲存 loss 曲線圖
        loss_path = os.path.join(output_dir, f"{feature}_loss.png")
        plot_loss_curve(losses, feature, loss_path)

        # 記錄指標
        metrics_summary.append({
            "Feature": feature,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })
        
        print(f"✓ {feature} 完成！MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")
    
    # 儲存指標摘要
    metrics_df = pd.DataFrame(metrics_summary)
    metrics_path = os.path.join(output_dir, "metrics_summary.csv")
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    
    print(f"\n{'='*60}")
    print("所有 feature 計算完成！")
    print(f"結果已儲存至: {output_dir}")
    print(f"{'='*60}")
    print("\n指標摘要:")
    print(metrics_df.to_string(index=False))