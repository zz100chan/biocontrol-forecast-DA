"""Fit the hierarchical Bayesian state-space model (HBSSM) with NUTS.

Default: refit on the 2024 laboratory greenhouse data. The posterior used in the
paper is shipped as src/saved_model/lab_posterior_2024.npz,
so running this script is only needed to reproduce or extend the fit.
"""
import jax
import numpy as np
from jax import jit
from numpyro.infer import MCMC, NUTS, init_to_median

from src.utils.model_HBSSM_paper import (
    hbssm_model_vectorized_from_lists,
    _jax_simulate_discrete_model_1stage_mummy_raw,
)
from src.utils.preprocessing import data_preprocess

DATA = './data/Macro_Colemani_no_interpolation.pkl'   # or 2025_pch_grouped.pkl / 2026_pch_grouped.pkl
REGIME = None                                         # 2026 only: 'ditrophic' or 'escape'
NUM_WARMUP, NUM_SAMPLES = 1000, 1000

experiment = data_preprocess(DATA, regime=REGIME)
experiment.gen_experiment_unique_id()
experiment.summary()
experiment.compute_padded_arrays()
experiment.fitted_jax = jit(_jax_simulate_discrete_model_1stage_mummy_raw, static_argnums=(2,))

kernel = NUTS(hbssm_model_vectorized_from_lists,
              init_strategy=init_to_median(num_samples=20),
              target_accept_prob=0.95)
mcmc_run = MCMC(kernel, num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
                progress_bar=True, num_chains=1)
mcmc_run.run(jax.random.PRNGKey(42), **experiment.get_mcmc_args())
mcmc_run.print_summary(exclude_deterministic=False)

out = f'./src/saved_model/posterior_{experiment.download_date}_{experiment.download_id}.npz'
np.savez_compressed(out, **{k: np.asarray(v) for k, v in mcmc_run.get_samples().items()})
print(f'Saved posterior samples to {out}')
