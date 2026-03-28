# Time Series LSTM model

This project implements a time-series prediction system for multiple air quality and weather-related features (e.g., PM2.5, NOx, O3, Rainfall, Wind Direction).  
The system is built using PyTorch LSTM models, combined with a UI for visualization.

The goal is to:
- Train predictive models for each feature from historical monitoring data (2018–2023).
- Forecast 2024 values for selected features.
- Visualize training curves, historical trends, and predictions with confidence intervals.

## Key Features
1. **Data Preprocessing**
   - Reads yearly CSV files (`林口_YYYY.csv`).
   - Converts hourly data into a long time-series format.
   - Handles missing values with a **Random Forest Regressor imputation**.
   - Applies feature-specific preprocessing:
     - **Rainfall**: log1p transformation to stabilize extreme values.
     - **Wind Direction**: encoded into `(sin, cos)` vectors to preserve cyclic nature.
     - Others: used as raw numeric features.

2. **Model**
   - **LSTM** model for sequence prediction:
     - Input: sliding windows of past values.
     - Output: next-step forecast.
   - Configurable hidden size and number of layers.

3. **Custom Loss Function**
   - Standard `MSELoss` for most features.
   - **Weighted MSE Loss** for rainfall:
     - Penalizes large errors in heavy rainfall events (`> 20 mm/hr`).
     - Prevents the model from underestimating extreme rainfall.

4. **Training**
   - Early stopping to avoid overfitting.
   - Loss history tracking for visualization.

5. **Prediction & Visualization**
   - Forecasts 2024 feature values.
   - Computes error metrics: **MAE, RMSE, MAPE**.
   - Provides **95% confidence intervals** for predictions.
   - Generates:
     - Historical trends (2018–2024).
     - 2024 predictions.
     - Training loss curves.

6. **Interactive UI**
   - Built with **Flet** for cross-platform access.
   - Dropdown menu for feature selection.
   - Three visualization modes:
     - Historical Trend
     - 2024 Forecast
     - Training Loss Curve
   - Metrics displayed alongside prediction plots.