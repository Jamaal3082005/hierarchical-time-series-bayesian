import numpy as np
import pandas as pd

np.random.seed(42)

n_series = 12
n_timesteps = 120
time = np.arange(n_timesteps)

global_trend = 0.05 * time
global_seasonality = 2 * np.sin(2 * np.pi * time / 12)

data = {}

for i in range(n_series):
    noise = np.random.normal(0, 1, n_timesteps)
    series_effect = np.random.normal(0, 1)
    data[f"series_{i+1}"] = global_trend + global_seasonality + series_effect + noise

df = pd.DataFrame(data)
df.to_csv("data/simulated_timeseries.csv", index=False)
