# From research to operation: biocontrol forecasting with data assimilation

Code and data accompanying the manuscript on transferring a hierarchical Bayesian
state-space model (HBSSM) of aphid–parasitoid–predator dynamics from a research
greenhouse to semi-commercial greenhouse compartments, with and without sequential
data assimilation.

## Contents

```
data/                     row-level observations (individuals per stem)
  Macro_Colemani_no_interpolation.pkl   2024 research greenhouse (training)
  2025_pch_grouped.pkl
  2026_pch_grouped.pkl
src/saved_model/          posterior samples
  lab_posterior_2024.npz                        2024 research greenhouse fit
  2025_tritrophic_959RT.pkl                     operational refit, tritrophic regime
  2026_ditrophic_O02Q9.pkl                      operational refit, ditrophic regime
  2026_escape_UOG2J.pkl                         operational refit, enemy-escape regime
src/utils/
  model_HBSSM_paper.py    NumPyro model and JAX process simulator
  model_HBSSM_KF.py       Kalman filter
  model_HBSSM_EnKF.py     ensemble Kalman filter
  model_HBSSM_PF.py       particle filter / auxiliary particle filter
  preprocessing.py, containers.py, helper.py, evaluation.py, plotting.py
fit.py                    model fitting / refitting (NUTS)
forecast.py               3-week rolling forecasts: no filter vs KF vs EnKF vs PF
```

`lab_posterior_2024.npz` loads with `dict(np.load(path))`. The refit files are
pickled dicts; posterior samples are under the `samples_dict` key.

## Install

```
pip install -r requirements.txt
```

JAX is pinned to a CPU build; see the JAX documentation for GPU installation.

## Reproducing

Run from the repository root. Figures and metric tables are written to `output_graphs/`.

```
python forecast.py   # uses the shipped laboratory posterior
python fit.py        # optional: refit (default: 2024 research greenhouse data)
```

The particle filter is slow; lower `NUM_PREDICTION_SAMPLES` in `forecast.py` for a
quick check.

## Model

Discrete-time, nonlinear tritrophic process model with three observed states
(*Myzus persicae*, *Aphidius colemani* mummies, *Macrolophus pygmaeus*) and two
hidden states (*A. colemani* adults, ready-to-emerge mummies). Parameters are
estimated hierarchically across rows in NumPyro. Forecasts draw from the
population-level posterior.

## Data

Row-level counts, averaged over ten stems per row, in individuals per stem.

## Licence

Code (`src/`, `*.py`) is released under the MIT License. The datasets in `data/`
and the posterior sample files in `src/saved_model/` are released under
CC BY 4.0. See `LICENSE`.
