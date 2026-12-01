"""3-week rolling forecasts on operational greenhouse data, with and without
data assimilation (KF, EnKF, particle filter), using the laboratory-trained posterior.

Writes per-row and per-regime metrics (NRMSE, directional accuracy, CRPS) to
./output_graphs/ and one forecast figure per method.
"""
import os
import numpy as np
import pandas as pd
from jax import jit

from src.utils.model_HBSSM_paper import _jax_simulate_discrete_model_1stage_mummy_raw
from src.utils.containers import GreenhouseExperiment
from src.utils.preprocessing import data_preprocess
from src.utils.plotting import (
    plot_rolling_3week_predictions,
    plot_rolling_3week_predictions_KF,
    plot_rolling_3week_predictions_EnKF,
    plot_rolling_3week_predictions_PF,
)
from src.utils.evaluation import rolling_horizon_metrics

SEED = 42
NUM_PREDICTION_SAMPLES = 500
HORIZON = 3
np.random.seed(SEED)
os.makedirs('./output_graphs', exist_ok=True)

fitted_jax = jit(_jax_simulate_discrete_model_1stage_mummy_raw, static_argnums=(2,))

# Posterior samples from the 2024 laboratory fit: {param_name: array(num_samples, ...)}
samples_dict = dict(np.load('./src/saved_model/lab_posterior_2024.npz'))

methods = {
    'Vanilla': lambda exp: plot_rolling_3week_predictions(
        exp, samples_dict, fitted_jax,
        prediction_horizon=HORIZON, num_prediction_samples=NUM_PREDICTION_SAMPLES),
    'KF': lambda exp: plot_rolling_3week_predictions_KF(
        exp, samples_dict, fitted_jax,
        prediction_horizon=HORIZON, num_prediction_samples=NUM_PREDICTION_SAMPLES,
        phase_1_assimilation=True, phase_2_assimilation=False, normalize_scale_bool=False),
    'EnKF': lambda exp: plot_rolling_3week_predictions_EnKF(
        exp, samples_dict, fitted_jax,
        prediction_horizon=HORIZON, num_prediction_samples=NUM_PREDICTION_SAMPLES,
        phase_1_assimilation=True, phase_2_assimilation=False),
    'PF': lambda exp: plot_rolling_3week_predictions_PF(
        exp, samples_dict, fitted_jax,
        prediction_horizon=HORIZON, num_prediction_samples=NUM_PREDICTION_SAMPLES,
        phase_1_assimilation=True, phase_2_assimilation=False),
}

experiment = GreenhouseExperiment()
experiment.gen_experiment_unique_id()
per_row_list, per_regime_list = [], []

for data_year, path in [(2025, './data/2025_pch_grouped.pkl'),
                        (2026, './data/2026_pch_grouped.pkl')]:
    experiment = data_preprocess(path, experiment, lambda _: 1.0)
    experiment.model_year = 2024
    experiment.data_year = data_year
    experiment.scaling_fn = 'no_scaling'
    experiment.compute_padded_arrays()

    for method, run in methods.items():
        per_row, per_regime = rolling_horizon_metrics(run(experiment), prediction_horizon=HORIZON)
        for df in (per_row, per_regime):
            df['method'] = method
            df['data_year'] = data_year
        per_row_list.append(per_row)
        per_regime_list.append(per_regime)

tag = experiment.download_id
pd.concat(per_row_list, ignore_index=True).to_csv(f'./output_graphs/metrics_per_row_{tag}.csv', index=False)
pd.concat(per_regime_list, ignore_index=True).to_csv(f'./output_graphs/metrics_per_regime_{tag}.csv', index=False)
print(f'Saved metrics to ./output_graphs/metrics_per_*_{tag}.csv')
