import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import arviz as az
import properscoring as ps
from .model_HBSSM_paper import simulate_aphids_given_enemies_raw
import pandas as pd
import jax.numpy as jnp
import csv

def az_plot_trace(mcmc_run, experiment):
    az_data = az.from_numpyro(mcmc_run)
    az.plot_trace(az_data, compact=True)
    fig = plt.gcf()
    fig.tight_layout()
    #fig.show()
    fig.savefig(f"./src/param_graphs/az_plot_trace_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png", dpi=300, bbox_inches="tight")

def plot_params_dist_per_row(samples_dict, rows_list=None, experiment=None):
    
    params = ['r', 'K', 'a1', 'a2', 'alt_base',  'b2', 
                 'b_alt', 'Em','can_param', 'd0', 'd1_a', 'd1_m', 'd2', 
                   ] 
    
    params_simplified = {
    'r': 'Aphid growth ($r$)',
    'K': 'Aphid carrying capacity ($K$)',
    'a1': 'A. colemani attack ($a_{Pa}$)',
    'a2': 'M. pygmaeus attack ($a_{M}$)',
    'b1': '$b_{Pm}$',
    'b2': 'M. pygmaeus conversion ($b_{M}$)',
    'Em': 'A. colemani emergence ($Em$)',
    'd0': 'Aphid mortality ($d_{A}$)',
    'd1_m': 'A. colemani mummies mortality ($d_{Pm}$)',
    'd1_a': 'A. colemani adult mortality ($d_{Pa}$)',
    'd2': 'M. pygmaeus mortality ($d_{M}$)',
    'b_alt': 'Alternative food conversion ($b_{alt}$)',
    'refuge_a': '$\\rho_P$',
    'refuge_m': '$\\rho_M$',
    'alt_base': 'Alternative food capacity ($R_0$)',
    'decay_rate_alt': '$\\delta$',
    'can_param': 'Cannibalism threshold ($\\theta_{can}$)'
}
                 
    fig, axes = plt.subplots(5, 3, figsize=(15, 18))
    axes = axes.flatten()
    
    for i, param in enumerate(params):
        if param in samples_dict:
            samples = samples_dict[param]
            n_experiments = samples.shape[1]  # Number of experiments (columns)
            
            # Prepare data for violin plot - each experiment's MCMC samples
            experiment_data = [samples[:, col].flatten() for col in range(n_experiments)]
            print()
            print(f"Plotting parameter: {param}, Number of experiments: {n_experiments}, {[round(float(np.mean(x)),3) for x in experiment_data]}")
            print(f"")
            # Create violin plot
            parts = axes[i].violinplot(experiment_data, positions=range(n_experiments), 
                                       showmeans=True, showmedians=True,
                                       widths=0.7)
            
            # Customize appearance
            for pc in parts['bodies']:
                pc.set_alpha(0.7)
            
            axes[i].set_title(params_simplified.get(param, param))
            axes[i].set_xlabel('Row')
            axes[i].set_ylabel('Parameter value')
            axes[i].set_xticks(range(n_experiments))
            if rows_list is None:
                axes[i].set_xticklabels(range(n_experiments), rotation=90)
            else:
                axes[i].set_xticklabels(rows_list, rotation=90)
            axes[i].grid(axis='y', alpha=0.3)

    for j in range(len(params), len(axes)):
        fig.delaxes(axes[j])        
        
    plt.tight_layout()
    fig.savefig(f"./output_graphs/plot_param_dist_per_row_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png",
                dpi=300, bbox_inches="tight")



# R-squared calculation with safety checks (unchanged)
def r_squared(observed, predicted):
    if np.all(observed == observed[0]):  # Check if all values are identical
        return 0.0  # No variation to explain
    
    ss_res = np.sum((observed - predicted)**2)
    ss_tot = np.sum((observed - np.mean(observed))**2)
    
    if ss_tot == 0:
        return 0.0  # Avoid division by zero
        
    r2 = 1 - (ss_res / ss_tot)
    return max(0, min(1, r2))  # Constrain between 0 and 1


def confidence_interval_scipy(data, confidence=0.95):
    """Calculate confidence interval using t-distribution"""
    data = np.array(data)
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of the mean
    
    # Calculate CI using t-distribution
    ci = stats.t.interval(confidence, df=n-1, loc=mean, scale=sem)
    return ci

def plot_all_params(experiment, samples_dict, is_long_flags):
    # Convert to boolean properly
    is_long_bool = is_long_flags.astype(bool)
    
    params = ['Em', 'K', 'a1', 'a2', 'alt_base', 'b1', 'b2', 
                 'b_alt', 'can_param', 'd0', 'd1_a', 'd1_m', 'd2', 
                 'decay_rate_alt', 'r', 'refuge_a', 'refuge_m']
    
    fig, axes = plt.subplots(6, 3, figsize=(15, 18))
    axes = axes.flatten()
    
    for i, param in enumerate(params):
        if param in samples_dict:
            samples = samples_dict[param]
            
            # Short experiments (0.0 values)
            short_samples = samples[:, ~is_long_bool].flatten()
            short_samples_mean = short_samples.mean()
            cf_short = confidence_interval_scipy(short_samples)
            axes[i].hist(short_samples, alpha=0.6, label='Short', )
            
            # Long experiments (1.0 values) 
            long_samples = samples[:, is_long_bool].flatten()
            long_samples_mean = long_samples.mean()
            cf_long=confidence_interval_scipy(long_samples)
 
            text = f'Short: {short_samples_mean:.3f} [{cf_short[0]:.3f}, {cf_short[1]:.3f}]\nLong: {long_samples_mean:.3f} [{cf_long[0]:.3f}, {cf_long[1]:.3f}]'
            axes[i].text(0.95, 0.95, text, 
                        transform=axes[i].transAxes,  # Use axes coordinates (0-1)
                        fontsize=10,
                        verticalalignment='top',      # Align to top
                        horizontalalignment='right',  # Align to right
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))  # Optional background box
        
            axes[i].hist(long_samples, alpha=0.6, label='Long',)

            axes[i].set_title(param.replace('', ''))
            axes[i].legend()
            
    plt.tight_layout()
    #plt.show()
    fig.savefig(f"./output_graphs/plot_all_params_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png", dpi=300, bbox_inches="tight")


def plot_all_params_by_subset(experiment, samples_dict, subset_flags, subset_labels=None):
    """
    Plot parameter distributions grouped by multiple subsets.
    
    Parameters:
    -----------
    experiment : GreenhouseExperiment
    samples_dict : dict
        Posterior samples
    subset_flags : array-like
        Numeric flags indicating subset membership (e.g., 0.0, 1.0, 2.0, 3.0)
    subset_labels : dict, optional
        Mapping from flag values to labels, e.g., {0.0: 'Short', 1.0: 'Long', 2.0: 'Val'}
        If None, uses generic labels
    """
    unique_subsets = np.unique(subset_flags)
    n_subsets = len(unique_subsets)
    
    # Default labels if not provided
    if subset_labels is None:
        subset_labels = {s: f'Subset {int(s)}' for s in unique_subsets}
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    params = ['Em', 'K', 'a1', 'a2', 'alt_base', 'b1', 'b2',
              'b_alt', 'can_param', 'd0', 'd1_a', 'd1_m', 'd2',
              'decay_rate_alt', 'r', 'refuge_a', 'refuge_m']
    
    fig, axes = plt.subplots(6, 3, figsize=(15, 18))
    axes = axes.flatten()
    
    for i, param in enumerate(params):
        if param not in samples_dict:
            continue
            
        samples = samples_dict[param]
        
        # Build text for all subsets
        text_lines = []
        
        for subset_id in unique_subsets:
            mask = (subset_flags == subset_id)
            subset_samples = samples[:, mask].flatten()
            
            if len(subset_samples) == 0:
                continue
                
            subset_mean = subset_samples.mean()
            ci = confidence_interval_scipy(subset_samples)
            label = subset_labels.get(subset_id, f'Subset {int(subset_id)}')
            color = colors[int(subset_id) % len(colors)]
            
            # Plot histogram
            axes[i].hist(subset_samples, alpha=0.5, label=label, color=color, bins=20)
            
            # Add to text
            text_lines.append(f'{label}: {subset_mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]')
        
        # Add combined text box
        text = '\n'.join(text_lines)
        axes[i].text(0.95, 0.95, text,
                    transform=axes[i].transAxes,
                    fontsize=9,
                    verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        axes[i].set_title(param)
        axes[i].legend(fontsize=8, loc='upper left')
    
    plt.tight_layout()
    fig.savefig(f"./output_graphs/plot_all_params_subsets_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png",
                dpi=300, bbox_inches="tight")
    
    return fig

def plot_params_violins(experiment, samples_dict, subset_flags, subset_labels):
    """Violin plots for better distribution comparison"""
    import seaborn as sns
    
    unique_subsets = np.unique(subset_flags)
    params = ['r', 'K', 'a1', 'a2', 'b1', 'b2', 'd0', 'd1_a', 'd1_m', 'd2', 
              'b_alt', 'refuge_a', 'refuge_m', 'Em']
    
    fig, axes = plt.subplots(5, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    for i, param in enumerate(params):
        if param not in samples_dict:
            continue
        
        samples = samples_dict[param]
        
        # Prepare data for seaborn
        data_list = []
        for subset_id in unique_subsets:
            mask = (subset_flags == subset_id)
            subset_samples = samples[:, mask].flatten()
            if len(subset_samples) > 0:
                df_temp = pd.DataFrame({
                    'value': subset_samples,
                    'subset': subset_labels.get(subset_id, f'S{int(subset_id)}')
                })
                data_list.append(df_temp)
        
        if data_list:
            df_plot = pd.concat(data_list, ignore_index=True)
            sns.violinplot(data=df_plot, x='subset', y='value', ax=axes[i], cut=0)
            axes[i].set_title(param, fontweight='bold')
            axes[i].set_xlabel('')
            axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    fig.savefig(f"./output_graphs/plot_all_params_subsets_violin_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png",
                dpi=300, bbox_inches="tight")
    return fig


_PARAM_LABELS = {
    'r': 'Aphid growth ($r$)',
    'K': 'Aphid carrying capacity ($K$)',
    'a1': 'A. colemani attack ($a_{Pa}$)',
    'a2': 'M. pygmaeus attack ($a_{M}$)',
    'b1': '$b_{Pm}$',
    'b2': 'M. pygmaeus conversion ($b_{M}$)',
    'Em': 'A. colemani emergence ($Em$)',
    'd0': 'Aphid mortality ($d_{A}$)',
    'd1_m': 'A. colemani mummies mortality ($d_{Pm}$)',
    'd1_a': 'A. colemani adult mortality ($d_{Pa}$)',
    'd2': 'M. pygmaeus mortality ($d_{M}$)',
    'b_alt': 'Alternative food conversion ($b_{alt}$)',
    'refuge_a': '$\\rho_P$',
    'refuge_m': '$\\rho_M$',
    'alt_base': 'Alternative food capacity ($R_0$)',
    'decay_rate_alt': '$\\delta$',
    'can_param': 'Cannibalism threshold ($\\theta_{can}$)',
}


def plot_prior_posterior_violins(sources, params=None, title=None, savepath=None, labels=None):
    """
    Overlay parameter distributions from two or more SEPARATE fits — e.g. the
    2024 lab fit ('prior') vs an operational refit ('posterior').

    Unlike plot_params_violins (which splits ROWS within one fit), this overlays
    distinct fits. Pass mu_* names to compare POPULATION parameters (the headline
    "did the population value shift lab->operational"), or plain names (r, K, ...)
    to compare the pooled per-row estimates.

    Parameters
    ----------
    sources : dict {label: samples_dict}
        e.g. {'2024 lab': prior_samples, 'operational': refit_samples}.
        Each samples_dict maps param -> array (n_mcmc,) or (n_mcmc, n_rows).
    params : list of str, optional. Default: the population mu_* set.
    savepath : str, optional. If given, save the figure there.
    """
    import seaborn as sns
    if params is None:
        params = ['mu_r', 'mu_K', 'mu_a1', 'mu_a2', 'mu_d0', 'mu_d1_m',
                  'mu_d1_a', 'mu_d2', 'mu_Em', 'mu_b_alt', 'mu_refuge_a',
                  'mu_refuge_m', 'mu_alt_base', 'mu_can_param']

    ncol = 3
    nrow = int(np.ceil(len(params) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3 * nrow))
    axes = np.atleast_1d(axes).flatten()

    for i, param in enumerate(params):
        frames = []
        for label, sd in sources.items():
            if param not in sd:
                continue
            vals = np.asarray(sd[param]).reshape(-1)  # flatten mcmc (and rows)
            frames.append(pd.DataFrame({'value': vals, 'source': label}))
        if not frames:
            continue
        dfp = pd.concat(frames, ignore_index=True)
        sns.violinplot(data=dfp, x='source', y='value', hue='source', ax=axes[i], cut=0, legend=False)
        disp = (labels or _PARAM_LABELS).get(param.replace('mu_', ''), param)
        axes[i].set_title(f'({chr(ord("a") + i)}) {disp}', fontweight='bold', loc='left')
        axes[i].set_xlabel('')
        axes[i].tick_params(axis='x', rotation=20)

    for j in range(len(params), len(axes)):
        fig.delaxes(axes[j])
    if title:
        fig.suptitle(title, y=1.0, fontsize=17, fontweight='bold', 
        )
    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=800, bbox_inches="tight")
    return fig

def Stats_analysis(experiment, T_actual_obs_jnp, A_obs_padded, P_m_obs_padded, M_obs_padded, all_row_predictions_A, all_row_predictions_P, all_row_predictions_M):
    csv_data = []
    headers = [
        'Row_ID', 'N_weeks', 
        'Dir_Acc_A', 'Dir_Acc_Pm', 'Dir_Acc_M',
        'Coverage_A', 'Coverage_Pm', 'Coverage_M',
        'Peak_Error_A_weeks', 'Peak_Error_Pm_weeks', 'Peak_Error_M_weeks',
        'RMSE_A', 'RMSE_Pm', 'RMSE_M',
        'NRMSE_A', 'NRMSE_Pm', 'NRMSE_M',
        'Max_Obs_A', 'Max_Obs_Pm', 'Max_Obs_M'
    ]


    for row in range(experiment.N_rows_actual):
        T_obs = T_actual_obs_jnp[row]

        obs_diff_A = np.diff(A_obs_padded[row, :T_obs])
        pred_diff_A = np.diff(np.mean(all_row_predictions_A[row, :, :], axis=0)[:T_obs])
        obs_diff_Pm = np.diff(P_m_obs_padded[row, :T_obs])
        pred_diff_Pm = np.diff(np.mean(all_row_predictions_P[row, :, :], axis=0)[:T_obs])
        obs_diff_M = np.diff(M_obs_padded[row, :T_obs])
        pred_diff_M = np.diff(np.mean(all_row_predictions_M[row, :, :], axis=0)[:T_obs])

        same_direction_A = np.sign(obs_diff_A) == np.sign(pred_diff_A)
        same_direction_Pm = np.sign(obs_diff_Pm) == np.sign(pred_diff_Pm)
        same_direction_M = np.sign(obs_diff_M) == np.sign(pred_diff_M)

        directional_accuracy_A = np.mean(same_direction_A) * 100
        directional_accuracy_Pm = np.mean(same_direction_Pm) * 100
        directional_accuracy_M = np.mean(same_direction_M) * 100

        print(f"")
        T_obs_this_row = T_actual_obs_jnp[row]
        interval_list_A, interval_list_Pm, interval_list_M = [], [], []
        for time in range(T_obs_this_row):
            hdi_lower_A, hdi_upper_A = az.hdi(all_row_predictions_A[row, :, time], hdi_prob=0.9)
            hdi_lower_Pm, hdi_upper_Pm = az.hdi(all_row_predictions_P[row, :, time], hdi_prob=0.9)
            hdi_lower_M, hdi_upper_M = az.hdi(all_row_predictions_M[row, :, time], hdi_prob=0.9)

            A_obs, Pm_obs, M_obs = A_obs_padded[row, time], P_m_obs_padded[row, time], M_obs_padded[row, time]

            is_within_interval_A = (A_obs >= hdi_lower_A) & (A_obs <= hdi_upper_A)
            is_within_interval_Pm = (Pm_obs >= hdi_lower_Pm) & (Pm_obs <= hdi_upper_Pm)
            is_within_interval_M = (M_obs >= hdi_lower_M) & (M_obs <= hdi_upper_M)
        
            interval_list_A.append(is_within_interval_A)
            interval_list_Pm.append(is_within_interval_Pm)
            interval_list_M.append(is_within_interval_M)

        coverage_percentage_A = np.mean(interval_list_A) * 100
        coverage_percentage_Pm = np.mean(interval_list_Pm) * 100
        coverage_percentage_M = np.mean(interval_list_M) * 100

        # === PREDICTIONS AND OBSERVATIONS ===
        pred_A = np.mean(all_row_predictions_A[row, :, :T_obs], axis=0)
        pred_Pm = np.mean(all_row_predictions_P[row, :, :T_obs], axis=0)
        pred_M = np.mean(all_row_predictions_M[row, :, :T_obs], axis=0)
        
        obs_A = A_obs_padded[row, :T_obs]
        obs_Pm = P_m_obs_padded[row, :T_obs]
        obs_M = M_obs_padded[row, :T_obs]

        # === PEAK TIMING ===
        obs_peak_week_A = np.argmax(obs_A)
        pred_peak_week_A = np.argmax(pred_A)
        peak_error_A = abs(obs_peak_week_A - pred_peak_week_A)
        
        obs_peak_week_Pm = np.argmax(obs_Pm)
        pred_peak_week_Pm = np.argmax(pred_Pm)
        peak_error_Pm = abs(obs_peak_week_Pm - pred_peak_week_Pm)

        obs_peak_week_M = np.argmax(obs_M)
        pred_peak_week_M = np.argmax(pred_M)
        peak_error_M = abs(obs_peak_week_M - pred_peak_week_M)
        
        # === RMSE ===
        rmse_a = np.sqrt(np.mean((obs_A - pred_A)**2))
        rmse_pm = np.sqrt(np.mean((obs_Pm - pred_Pm)**2))
        rmse_m = np.sqrt(np.mean((obs_M - pred_M)**2))
        
        # === NRMSE ===
        max_obs_A = np.max(obs_A)
        max_obs_Pm = np.max(obs_Pm) if np.max(obs_Pm) > 0 else 1
        max_obs_M = np.max(obs_M) if np.max(obs_M) > 0 else 1
        
        nrmse_a = (rmse_a / max_obs_A) * 100
        nrmse_pm = (rmse_pm / max_obs_Pm) * 100
        nrmse_m = (rmse_m / max_obs_M) * 100

        print(f'Row {experiment.rows_for_model[row]} (N={T_obs_this_row}), coverage_percentage_A: {coverage_percentage_A:.1f}%\t _Pm: {coverage_percentage_Pm:.1f}%\t _M: {coverage_percentage_M:.1f}%\t Directional Accuracy_A: {directional_accuracy_A:.1f}%\t _Pm: {directional_accuracy_Pm:.1f}%\t _M: {directional_accuracy_M:.1f}%')

        # === STORE FOR CSV ===
        csv_data.append([
            experiment.rows_for_model[row], T_obs,
            directional_accuracy_A, directional_accuracy_Pm, directional_accuracy_M,
            coverage_percentage_A, coverage_percentage_Pm, coverage_percentage_M,
            peak_error_A, peak_error_Pm, peak_error_M,
            rmse_a, rmse_pm, rmse_m,
            nrmse_a, nrmse_pm, nrmse_m,
            max_obs_A, max_obs_Pm, max_obs_M
        ])

    #=== WRITE CSV ===
    csv_filename = f'./output_graphs/stat_analysis_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.csv'
    with open(csv_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)
        writer.writerows(csv_data)


def calculate_directional_accuracy(predictions, observations):
    """
    Calculate percentage of time steps where predicted and observed 
    direction of change agree.
    
    Returns: (accuracy_percentage, n_correct, n_total)
    """
    if len(predictions) < 2 or len(observations) < 2:
        return 0.0, 0, 0
    
    # Calculate differences (changes from one week to next)
    pred_diff = np.diff(predictions)
    obs_diff = np.diff(observations)
    
    # Check if signs match (both increase, both decrease, or both flat)
    same_direction = np.sign(pred_diff) == np.sign(obs_diff)
    
    n_correct = np.sum(same_direction)
    n_total = len(same_direction)
    accuracy = (n_correct / n_total * 100) if n_total > 0 else 0
    
    return accuracy, n_correct, n_total


def calculate_peak_timing_error(predictions, observations):
    """
    Calculate difference in timing of peak aphid abundance.
    Returns weeks difference (negative = predicted peak too early)
    """
    pred_peak_week = np.argmax(predictions)
    obs_peak_week = np.argmax(observations)
    return pred_peak_week - obs_peak_week


_PARAM_NAMES_FOR_GLOBAL = [
    'r', 'K', 'a1', 'a2', 'b1', 'b2', 'd0', 'd1_m', 'd1_a', 'd2',
    'b_alt', 'refuge_a', 'refuge_m', 'alt_base', 'decay_rate_alt', 'Em', 'can_param'
]


def _get_global_mu(samples_dict):
    """Return dict of name -> 1D ndarray of mu_<name> posterior samples."""
    return {name: np.array(samples_dict[f'mu_{name}']) for name in _PARAM_NAMES_FOR_GLOBAL}


def _global_bio_params(mu, post_sample_idx):
    """Build the 17-tuple expected by the model from mu_* samples."""
    return tuple(float(mu[name][post_sample_idx]) for name in _PARAM_NAMES_FOR_GLOBAL)


def _crps_ensemble(samples, y):
    """Empirical CRPS of a 1D forecast ensemble against scalar observation y
    (properscoring.crps_ensemble; lower is better, obs units)."""
    x = np.asarray(samples, dtype=float)
    if x.size == 0:
        return np.nan
    return float(ps.crps_ensemble(y, x))


def _regime_of(row_id):
    """Comp/regime key from a row id:
    'TPCH_2025_Aphid_51_3' -> 'TPCH_2025_Aphid_51'."""
    s = str(row_id)
    return s.rsplit('_', 1)[0] if '_' in s else s


def rolling_forecast(experiment, fitted_jax, samples_dict,
                     prediction_horizon=3, num_samples=100):
    """
    PRODUCER. Run the FULL coupled model as a rolling forecast (global mu_* / lab
    params) and return the predictions only — no metrics, no plotting.

    Returns
    -------
    predictions : dict keyed by row id, in the contract consumed by
                  rolling_horizon_metrics():
        {row_id: {
            'regime': str,
            'T_obs':  int,
            'obs':    {'A','Pm','M': ndarray length T_obs},
            'forecasts': {start_t: {'A','Pm','M': ndarray (n_samples, pred_length),
                                    column 0 = anchor at start_t}},
        }}
    """
    mu = _get_global_mu(samples_dict)
    n_posterior = mu['r'].shape[0]
    sample_indices = np.random.choice(n_posterior, min(num_samples, n_posterior), replace=False)

    species = ('A', 'Pm', 'M')
    predictions = {}

    for row_idx in range(experiment.N_rows_actual):
        row_id = experiment.rows_for_model[row_idx]
        T_obs = int(experiment.T_actual_obs_jnp[row_idx])
        if T_obs < 2:
            continue

        obs = {
            'A':  np.asarray(experiment.A_obs_padded[row_idx, :T_obs], dtype=float),
            'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :T_obs], dtype=float),
            'M':  np.asarray(experiment.M_obs_padded[row_idx, :T_obs], dtype=float),
        }
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]

        forecasts = {}
        for start_t in range(T_obs - 1):
            end_t = min(start_t + prediction_horizon + 1, T_obs)
            pred_length = end_t - start_t
            if pred_length < 2:
                continue

            preds = {sp: np.zeros((len(sample_indices), pred_length)) for sp in species}

            adjusted_release_t = current_release_t - start_t
            adjusted_release_t = np.where(adjusted_release_t < 0, -1, adjusted_release_t)
            adjusted_release_t = np.where(adjusted_release_t >= pred_length, -1, adjusted_release_t)
            eps_zeros = jnp.zeros(pred_length)

            for s_i, post_idx in enumerate(sample_indices):
                bio_params = _global_bio_params(mu, post_idx)
                A_p, P_p, M_p = fitted_jax(
                    bio_params,
                    (float(obs['A'][start_t]), float(obs['Pm'][start_t]), float(obs['M'][start_t])),
                    pred_length,
                    current_has_aphidius, current_has_macro,
                    adjusted_release_t, current_release_ac, current_release_m,
                    eps_zeros, eps_zeros, eps_zeros,
                )
                preds['A'][s_i, :] = np.asarray(A_p)
                preds['Pm'][s_i, :] = np.asarray(P_p)
                preds['M'][s_i, :] = np.asarray(M_p)

            forecasts[start_t] = {sp: preds[sp] for sp in species}  # (n_samples, pred_length)

        predictions[row_id] = {
            'regime': _regime_of(row_id),
            'T_obs': T_obs,
            'obs': obs,
            'forecasts': forecasts,
        }

    return predictions


def rolling_horizon_metrics(predictions, prediction_horizon=3, flat_tol=0.0, species=('A', 'Pm', 'M')):
    """
    PURE REDUCER. Does NOT run any forecast — consumes the `predictions` dict
    from rolling_forecast() (or any producer emitting the same contract).

    "total h weeks" = the forecast evaluated cumulatively over its first h weekly
    STEPS (nested: h=2 includes h=1). Per row, species (A, Pm, M) and horizon h,
    pooled over all forecast origins t and steps s = 1..h:
        DirAcc_h = mean( sign(pm[s]-pm[s-1]) == sign(obs[t+s]-obs[t+s-1]) ) * 100
        NRMSE_h  = RMSE(pm[s], obs[t+s]) / max(obs_row) * 100
        CRPS_h   = mean CRPS(ensemble[:, s], obs[t+s]) / max(obs_row) * 100
    Point/direction use the posterior-mean trajectory pm; CRPS uses the full
    ensemble. Direction is week-to-week (captures peak/crash), not vs the origin.

    Aggregation: origin -> (avg) row -> (avg) regime. STOPS at regime; never pools
    metrics across regimes (n<=2 per cell; illustrative case studies).

    Returns
    -------
    per_row    : DataFrame (row, regime, species, horizon, nrmse, dir_acc, crps, n)
    per_regime : DataFrame (regime, species, horizon, nrmse, dir_acc, crps, n_rows)
    """
    records = []

    for row_id, rec in predictions.items():
        obs = rec['obs']
        T_obs = rec['T_obs']
        regime = _regime_of(row_id)
        row_max = {sp: (np.max(obs[sp]) if np.max(obs[sp]) > 0 else 1.0) for sp in species}

        for sp in species:
            for h in range(1, prediction_horizon + 1):
                preds, obss, matches, crps_vals = [], [], [], []
                for start_t, fc in rec['forecasts'].items():
                    ens = np.atleast_2d(np.asarray(fc[sp], dtype=float))  # (n_samples, pred_length), col 0 = anchor
                    pm = ens.mean(axis=0)                                 # posterior-mean trajectory
                    L = ens.shape[1]
                    for s in range(1, h + 1):                             # cumulative weekly steps 1..h
                        if s >= L or start_t + s >= T_obs:
                            continue
                        y = obs[sp][start_t + s]
                        pred_step = pm[s] - pm[s - 1]
                        obs_step = y - obs[sp][start_t + s - 1]
                        pd_dir = 0.0 if abs(pred_step) <= flat_tol else np.sign(pred_step)
                        ob_dir = 0.0 if abs(obs_step) <= flat_tol else np.sign(obs_step)
                        matches.append(pd_dir == ob_dir)
                        preds.append(pm[s])
                        obss.append(y)
                        crps_vals.append(_crps_ensemble(ens[:, s], y))
                if len(matches) == 0:
                    continue
                pr = np.asarray(preds)
                ob = np.asarray(obss)
                records.append({
                    'row': row_id, 'regime': regime, 'species': sp, 'horizon': h,
                    'nrmse': np.sqrt(np.mean((pr - ob) ** 2)) / row_max[sp] * 100,
                    'dir_acc': np.mean(matches) * 100,
                    'crps': np.nanmean(crps_vals) / row_max[sp] * 100,
                    'n': len(matches),
                })

    per_row = pd.DataFrame.from_records(records)
    if len(per_row):
        per_regime = (per_row
                      .groupby(['regime', 'species', 'horizon'], as_index=False)
                      .agg(nrmse=('nrmse', 'mean'),
                           dir_acc=('dir_acc', 'mean'),
                           crps=('crps', 'mean'),
                           n_rows=('row', 'nunique')))
    else:
        per_regime = per_row.copy()

    return per_row, per_regime