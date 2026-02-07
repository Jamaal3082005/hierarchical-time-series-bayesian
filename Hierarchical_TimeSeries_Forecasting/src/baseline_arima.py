import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("data/simulated_timeseries.csv")

train_size = int(len(df) * 0.8)
mae_list, rmse_list = [], []

for col in df.columns:
    train, test = df[col][:train_size], df[col][train_size:]
    model = ARIMA(train, order=(1,1,1))
    fitted = model.fit()
    forecast = fitted.forecast(steps=len(test))
    mae_list.append(mean_absolute_error(test, forecast))
    rmse_list.append(np.sqrt(mean_squared_error(test, forecast)))

with open("results/baseline_metrics.txt", "w") as f:
    f.write(f"Mean MAE: {np.mean(mae_list)}\n")
    f.write(f"Mean RMSE: {np.mean(rmse_list)}\n")
