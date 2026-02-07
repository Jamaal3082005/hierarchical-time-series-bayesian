import pymc as pm
import pandas as pd
import numpy as np
import arviz as az

df = pd.read_csv("data/simulated_timeseries.csv")
data = df.values
n_time, n_series = data.shape

with pm.Model() as hbm:
    mu_global = pm.Normal("mu_global", 0, 5)
    sigma_global = pm.HalfNormal("sigma_global", 5)
    mu_series = pm.Normal("mu_series", mu=mu_global, sigma=sigma_global, shape=n_series)
    sigma = pm.HalfNormal("sigma", 2)
    obs = pm.Normal("obs", mu=mu_series, sigma=sigma, observed=data)
    trace = pm.sample(500, tune=500, target_accept=0.9)

az.summary(trace).to_csv("results/posterior_summary.txt")
