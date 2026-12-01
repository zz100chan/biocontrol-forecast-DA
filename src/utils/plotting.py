
import matplotlib.pyplot as plt
import arviz as az 
import numpy as np
import warnings
import jax.numpy as jnp
warnings.filterwarnings("ignore", message="hdi currently interprets 2d data as \\(draw, shape\\)")
warnings.filterwarnings("ignore", category=FutureWarning, module="arviz")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .model_HBSSM_KF import KF_model
from .model_HBSSM_EnKF import EnKF_model
from .model_HBSSM_PF import Auxiliary_PF_model


def plot_greenhouse_experiment(experiment):
    """
    Plot greenhouse experiment data with each row as a subplot using original data_df.
    
    Parameters:
    experiment: GreenhouseExperiment object containing the preprocessed data and data_df
    """
    
    # Get unique row IDs from data_df to show all data, not just filtered
    all_row_ids = sorted(experiment.data_df['Row ID'].unique())
    print(f'all_rows_ids in plot eperiment: {all_row_ids}')
    n_rows = len(all_row_ids)
    
    # Calculate subplot layout (try to make it roughly square)
    n_cols = int(np.ceil(np.sqrt(n_rows)))
    n_rows_plot = int(np.ceil(n_rows / n_cols))
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_rows_plot, n_cols, figsize=(4*n_cols, 3*n_rows_plot))
    
    # Ensure axes is always a 2D array for consistent indexing
    if n_rows == 1:
        axes = np.array([[axes]])
    elif axes.ndim == 1:
        axes = axes.reshape(1, -1)
    
    # Plot each row
    for i, row_id in enumerate(all_row_ids):
        row_idx = i // n_cols
        col_idx = i % n_cols
        ax = axes[row_idx, col_idx]
        
        # Get data for this row from the original data_df
        row_data = experiment.data_df[experiment.data_df['Row ID'] == row_id].copy()
        row_data = row_data.sort_values('Week').reset_index(drop=True)
        
        # Extract the three species data
        weeks = row_data['Week'].values
        aphid_data = row_data['Aphid_per_stem'].values
        aphidius_data = row_data['Aphidius_C_per_stem'].values
        macro_data = row_data['Macro_per_stem'].values
        
        # Create secondary y-axes for the three species
        ax2 = ax.twinx()
        ax3 = ax.twinx()
        
        # Offset the third y-axis
        ax3.spines['right'].set_position(('outward', 60))
        
        # Plot the three species
        line1 = ax.plot(weeks, aphid_data, 'r-o', linewidth=2, markersize=6, label='Aphids', alpha=0.8)
        line2 = ax2.plot(weeks, aphidius_data, 'b-s', linewidth=2, markersize=6, label='Aphidius', alpha=0.8)
        line3 = ax3.plot(weeks, macro_data, 'g-^', linewidth=2, markersize=6, label='Macrolophus', alpha=0.8)
        
        # Set labels and colors for y-axes
        ax.set_xlabel('Week', fontsize=10)
        ax.set_ylabel('Aphids per stem', color='red', fontsize=10)
        ax2.set_ylabel('Aphidius per stem', color='blue', fontsize=10)
        ax3.set_ylabel('Macrolophus per stem', color='green', fontsize=10)
        
        # Color the y-axis labels and ticks
        ax.tick_params(axis='y', labelcolor='red')
        ax2.tick_params(axis='y', labelcolor='blue')
        ax3.tick_params(axis='y', labelcolor='green')
        
        # Set title for each subplot
        ax.set_title(f'{row_id}', fontsize=11, pad=20)
        
        # Set x-axis to show integer weeks only
        ax.set_xticks(weeks)
        
        # Add grid for better readability
        ax.grid(True, alpha=0.3)
        
        # Set reasonable y-axis limits (avoid negative values)
        ax.set_ylim(bottom=0)
        ax2.set_ylim(bottom=0)
        ax3.set_ylim(bottom=0)
    
    # Hide empty subplots
    for i in range(n_rows, n_rows_plot * n_cols):
        row_idx = i // n_cols
        col_idx = i % n_cols
        axes[row_idx, col_idx].set_visible(False)
    
    # Add a legend at the figure level
    # Get the lines from the first subplot for legend
    lines1 = axes[0, 0].get_lines()
    lines2 = axes[0, 0].get_shared_x_axes().get_siblings(axes[0, 0])[1].get_lines() if len(axes[0, 0].get_shared_x_axes().get_siblings(axes[0, 0])) > 1 else []
    lines3 = axes[0, 0].get_shared_x_axes().get_siblings(axes[0, 0])[2].get_lines() if len(axes[0, 0].get_shared_x_axes().get_siblings(axes[0, 0])) > 2 else []
    
    # Create a simpler legend
    fig.legend(['Aphids (red)', 'Aphidius (blue)', 'Macrolophus (green)'], 
              loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=3, fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)  # Make room for legend
    
    fig.savefig(f"./output_graphs/plot_greenhouse_experiment_{experiment.trial}_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png", dpi=300, bbox_inches="tight")

    return fig

def plot_predictions_for_all_rows(experiment, fitted_jax, samples_dict, num_prediction_samples=2000, N_rows_actual=14, T_max_actual=100,):

    """
    Generates predictions for each row using posterior samples and plots them.
    Here it is designed to visualize the posterior predictive check, thats why the specific row_idx is used to query the sampled_dict parameters. 
    For other use cases (3weeks sequential prediction/simulation on demand), we can modify the code to loop through all rows and generate predictions for each row using the corresponding parameters.
    """
    
    # Extract necessary parameters from samples_dict
    # These will have shape (num_chains * post_warmup_samples, N_rows_model)
    posterior_r = samples_dict['r']
    posterior_K = samples_dict['K']

    posterior_a1 = samples_dict['a1']
    posterior_a2 = samples_dict['a2']
    posterior_b1 = samples_dict['b1'] 
    posterior_b2 = samples_dict['b2']
    posterior_d0 = samples_dict['d0']
    posterior_d1_m = samples_dict['d1_m'] 
    posterior_d1_a = samples_dict['d1_a']
    posterior_d2 = samples_dict['d2']
    posterior_b_alt = samples_dict['b_alt']
    posterior_refuge_a = samples_dict['refuge_a']
    posterior_refuge_m = samples_dict['refuge_m']
    posterior_decay_rate_alt = samples_dict['decay_rate_alt']
    posterior_alt_base = samples_dict['alt_base']
    posterior_Em = samples_dict['Em']
    posterior_can_param = samples_dict['can_param']

    posterior_eps_N_row = samples_dict['eps_N']
    posterior_eps_Pm_row = samples_dict['eps_Pm']
    posterior_eps_M_row = samples_dict['eps_M']
    posterior_N_true = samples_dict['N_0_true']
    posterior_Pm_true = samples_dict['P_m_0_true']
    posterior_M_true = samples_dict['M_0_true']

    num_total_posterior_samples = posterior_r.shape[0]
    
    # Randomly select a subset of posterior samples to generate predictions
    # to save computation time for plotting.
    if num_total_posterior_samples > num_prediction_samples:
        pred_indices = np.random.choice(num_total_posterior_samples, num_prediction_samples, replace=False)
    else:
        pred_indices = np.arange(num_total_posterior_samples)

    # Store all predictions: list of ( (A_preds_for_row, P_preds_for_row, M_preds_for_row), ... )
    # Each element in the tuple will be (num_prediction_samples, T_max_actual)
    all_row_predictions_A = np.zeros((N_rows_actual, num_prediction_samples, T_max_actual))
    all_row_predictions_P = np.zeros((N_rows_actual, num_prediction_samples, T_max_actual))
    all_row_predictions_M = np.zeros((N_rows_actual, num_prediction_samples, T_max_actual))

    print(f"Generating predictions for {N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    for i in range(N_rows_actual): # Loop through each row
        print(f"  Processing row {i+1}/{N_rows_actual} (ID: {experiment.rows_for_model[i]})")
        
        # Get data for the current row
        current_initial_A = experiment.initial_A_jnp[i]
        current_initial_P_m = experiment.initial_P_m_jnp[i]
        current_initial_M = experiment.initial_M_jnp[i]
        current_has_aphidius = experiment.has_aphidius_flags_jnp[i]
        current_has_macro = experiment.has_macro_flags_jnp[i]
        current_release_t = experiment.release_t_padded_jnp[i, :] # Shape (max_releases,)
        current_release_ac = experiment.release_ac_num_jnp[i]
        current_release_m = experiment.release_m_num_jnp[i]
        
        # Simulate for each selected posterior sample for this row
        for k_idx, post_sample_idx in enumerate(pred_indices):
            # Construct bio_params_tuple for this row and this posterior sample
            current_bio_params_tuple = (
                posterior_r[post_sample_idx, i], posterior_K[post_sample_idx, i],
                posterior_a1[post_sample_idx, i], posterior_a2[post_sample_idx, i],
                posterior_b1[post_sample_idx, i], posterior_b2[post_sample_idx, i], 
                posterior_d0[post_sample_idx, i], posterior_d1_m[post_sample_idx, i], 
                posterior_d1_a[post_sample_idx, i], posterior_d2[post_sample_idx, i], 
                posterior_b_alt[post_sample_idx, i], posterior_refuge_a[post_sample_idx, i],
                posterior_refuge_m[post_sample_idx, i], posterior_alt_base[post_sample_idx, i],
                posterior_decay_rate_alt[post_sample_idx, i], posterior_Em[post_sample_idx, i], 
                posterior_can_param[post_sample_idx, i]
            )

            current_eps_N = posterior_eps_N_row[post_sample_idx, i] 
            current_eps_Pm = posterior_eps_Pm_row[post_sample_idx, i]
            current_eps_M = posterior_eps_M_row[post_sample_idx, i]

            current_initial_values_tuple = (current_initial_A, current_initial_P_m, current_initial_M)

            
            A_pred, P_m_pred, M_pred = fitted_jax(
                current_bio_params_tuple,
                current_initial_values_tuple,
                T_max_actual,
                current_has_aphidius,
                current_has_macro,
                current_release_t,
                current_release_ac,
                current_release_m,
                current_eps_N, 
                current_eps_Pm, 
                current_eps_M
            )

            all_row_predictions_A[i, k_idx, :] = A_pred
            all_row_predictions_P[i, k_idx, :] = P_m_pred
            all_row_predictions_M[i, k_idx, :] = M_pred

    # --- Plotting ---
    num_cols_plot = 3
    num_rows_plot = int(np.ceil(N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, figsize=(5 * num_cols_plot, 4 * num_rows_plot * 3), sharex=False)
    if N_rows_actual == 1: 
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    axes = axes.flatten() 
    
    plot_idx = 0
    for i in range(N_rows_actual):
        T_obs_this_row = experiment.T_actual_obs_jnp[i]
        time_points_obs = np.arange(T_obs_this_row)
        time_points_pred = np.arange(T_max_actual)

        # Aphids
        ax_a = axes[plot_idx]
        mean_A_pred = np.mean(all_row_predictions_A[i, :, :], axis=0)
        median_A_pred = np.median(all_row_predictions_A[i, :, :], axis=0)
        hdi_A_pred = az.hdi(all_row_predictions_A[i, :, :], hdi_prob=0.9) # 90% HDI
        percentile_A_pred = np.percentile(all_row_predictions_A[i, :, :], [5, 95], axis=0)
        ax_a.fill_between(time_points_pred, percentile_A_pred[0], percentile_A_pred[1], 
                        color='blue', alpha=0.3, label='90% Percentile CI')
        ax_a.plot(time_points_pred, mean_A_pred, color='blue', label='Mean Pred A', linestyle='--')
        #ax_a.fill_between(time_points_pred, hdi_A_pred[:,0], hdi_A_pred[:,1], color='blue', alpha=0.3, label='90% HDI A')
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[i, :T_obs_this_row], color='blue', marker='o', label='Obs A', s=10)
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[i]} - Aphids")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        plot_idx +=1

        # Parasitoids (Mummies)
        ax_p = axes[plot_idx]
        if experiment.has_aphidius_flags_jnp[i]:
            mean_P_pred = np.mean(all_row_predictions_P[i, :, :], axis=0)
            median_P_pred = np.median(all_row_predictions_P[i, :, :], axis=0)
            hdi_P_pred = az.hdi(all_row_predictions_P[i, :, :], hdi_prob=0.9)
            percentile_P_pred = np.percentile(all_row_predictions_P[i, :, :], [5, 95], axis=0)
            ax_p.fill_between(time_points_pred, percentile_P_pred[0], percentile_P_pred[1], 
                        color='green', alpha=0.3, label='90% Percentile CI')
            ax_p.plot(time_points_pred, mean_P_pred, color='green', label='Mean Pred P_m', linestyle='--')
            #ax_p.fill_between(time_points_pred, hdi_P_pred[:,0], hdi_P_pred[:,1], color='green', alpha=0.3, label='90% HDI P_m')
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[i, :T_obs_this_row], color='green', marker='s', label='Obs P_m', s=10)
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[i]} - Mummies")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        plot_idx +=1
        
        # Predators
        ax_m = axes[plot_idx]
        if experiment.has_macro_flags_jnp[i]:
            mean_M_pred = np.mean(all_row_predictions_M[i, :, :], axis=0)
            hdi_M_pred = az.hdi(all_row_predictions_M[i, :, :], hdi_prob=0.9)
            percentile_M_pred = np.percentile(all_row_predictions_M[i, :, :], [5, 95], axis=0)
            ax_m.fill_between(time_points_pred, percentile_M_pred[0], percentile_M_pred[1], 
                        color='red', alpha=0.3, label='90% Percentile CI')
            ax_m.plot(time_points_pred, mean_M_pred, color='red', label='Mean Pred M', linestyle='--')
            #ax_m.fill_between(time_points_pred, hdi_M_pred[:,0], hdi_M_pred[:,1], color='red', alpha=0.3, label='90% HDI M')
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[i, :T_obs_this_row], color='red', marker='^', label='Obs M', s=10)
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[i]} - Macrolophus")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        plot_idx +=1

    # Remove any unused subplots if N_rows_actual * 3 is not a multiple of num_cols_plot
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])

    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    #plt.show()
    fig.savefig(f"./output_graphs/plot_predictions_for_all_rows_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}.png", dpi=300, bbox_inches="tight")

    return all_row_predictions_A, all_row_predictions_P, all_row_predictions_M

def plot_predictions_for_one_row(fitted_jax, samples_dict, observation, t_prediction, initial_A, initial_P_m, initial_M, has_aphidius, has_macro, release_t, release_ac, release_m, num_prediction_samples=2000):
    """
    Generates predictions for each row using posterior samples and plots them.
    """
    
    # Extract necessary parameters from samples_dict
    # These will have shape (num_chains * post_warmup_samples, N_rows_model)
    posterior_r = samples_dict['r']
    posterior_K = samples_dict['K']

    posterior_a1 = samples_dict['a1']
    posterior_a2 = samples_dict['a2']
    posterior_b1 = samples_dict['b1'] 
    posterior_b2 = samples_dict['b2']
    posterior_d0 = samples_dict['d0']
    posterior_d1_m = samples_dict['d1_m'] 
    posterior_d1_a = samples_dict['d1_a'] 
    posterior_d2 = samples_dict['d2']
    posterior_b_alt = samples_dict['b_alt']
    posterior_refuge_a = samples_dict['refuge_a']
    posterior_refuge_m = samples_dict['refuge_m']
    posterior_decay_rate_alt = samples_dict['decay_rate_alt']
    posterior_alt_base = samples_dict['alt_base']
    posterior_Em = samples_dict['Em']
    posterior_can_param = samples_dict['can_param']

    num_total_posterior_samples = posterior_r.shape[0]
    
    # Randomly select a subset of posterior samples to generate predictions
    # to save computation time for plotting.
    if num_total_posterior_samples > num_prediction_samples:
        pred_indices = np.random.choice(num_total_posterior_samples, num_prediction_samples, replace=False)
    else:
        pred_indices = np.arange(num_total_posterior_samples)

    # Store all predictions: list of ( (A_preds_for_row, P_preds_for_row, M_preds_for_row), ... )
    # Each element in the tuple will be (num_prediction_samples, t_prediction)
    all_row_predictions_A = np.zeros((1, num_prediction_samples, t_prediction))
    all_row_predictions_P = np.zeros((1, num_prediction_samples, t_prediction))
    all_row_predictions_M = np.zeros((1, num_prediction_samples, t_prediction))


    for i in range(1): # Loop through each row
        
        # Get data for the current row
        current_initial_A = jnp.array(initial_A)
        current_initial_P_m = jnp.array(initial_P_m)
        current_initial_M = jnp.array(initial_M)
        current_has_aphidius = jnp.array(has_aphidius)
        current_has_macro = jnp.array(has_macro)
        current_release_t = jnp.array(release_t) # Shape (max_releases,)
        current_release_ac = jnp.array(release_ac)
        current_release_m = jnp.array(release_m)
        
        # Simulate for each selected posterior sample for this row
        for k_idx, post_sample_idx in enumerate(pred_indices):
            # Construct bio_params_tuple for this row and this posterior sample
            current_bio_params_tuple = (
                posterior_r[post_sample_idx, i], posterior_K[post_sample_idx, i],
                posterior_a1[post_sample_idx, i], posterior_a2[post_sample_idx, i],
                posterior_b1[post_sample_idx, i], posterior_b2[post_sample_idx, i], 
                posterior_d0[post_sample_idx, i], posterior_d1_m[post_sample_idx, i], 
                posterior_d1_a[post_sample_idx, i], posterior_d2[post_sample_idx, i], 
                posterior_b_alt[post_sample_idx, i], posterior_refuge_a[post_sample_idx, i],
                posterior_refuge_m[post_sample_idx, i], posterior_alt_base[post_sample_idx, i],
                posterior_decay_rate_alt[post_sample_idx, i], posterior_Em[post_sample_idx, i], 
                posterior_can_param[post_sample_idx, i]
            )
            current_initial_values_tuple = (current_initial_A, current_initial_P_m, current_initial_M)

            eps_zeros = jnp.zeros(t_prediction)

            A_pred, P_m_pred, M_pred = fitted_jax(
                current_bio_params_tuple,
                current_initial_values_tuple,
                t_prediction, 
                current_has_aphidius,
                current_has_macro,
                current_release_t,
                current_release_ac,
                current_release_m,
                eps_zeros, eps_zeros, eps_zeros,
            )

            all_row_predictions_A[i, k_idx, :] = A_pred
            all_row_predictions_P[i, k_idx, :] = P_m_pred
            all_row_predictions_M[i, k_idx, :] = M_pred


    # --- Plotting ---
    num_cols_plot = 3
    num_rows_plot = 1
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, figsize=(5 * num_cols_plot, 4 * num_rows_plot * 3), sharex=False)

    axes = np.array([[axes[0]], [axes[1]], [axes[2]]]) 
    axes = axes.flatten() 
    
    plot_idx = 0
    for i in range(1):
        T_obs_this_row = len(observation[0])
        time_points_obs = np.arange(T_obs_this_row)
        time_points_pred = np.arange(t_prediction)

        # Aphids
        ax_a = axes[plot_idx]
        # Calculate mean and HDI for predictions
        mean_A_pred = np.mean(all_row_predictions_A[i, :, :], axis=0)
        hdi_A_pred = az.hdi(all_row_predictions_A[i, :, :], hdi_prob=0.9) # 90% HDI

        ax_a.plot(time_points_pred, mean_A_pred, color='blue', label='Mean Pred A', linestyle='--')
        ax_a.fill_between(time_points_pred, hdi_A_pred[:,0], hdi_A_pred[:,1], color='blue', alpha=0.3, label='90% HDI A')
        ax_a.scatter(time_points_obs, observation[0], color='blue', marker='o', label='Obs A', s=10)
        ax_a.set_title(f"Aphids")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        plot_idx +=1

        # Parasitoids (Mummies)
        ax_p = axes[plot_idx]
        mean_P_pred = np.mean(all_row_predictions_P[i, :, :], axis=0)
        hdi_P_pred = az.hdi(all_row_predictions_P[i, :, :], hdi_prob=0.9)
        ax_p.plot(time_points_pred, mean_P_pred, color='green', label='Mean Pred P_m', linestyle='--')
        ax_p.fill_between(time_points_pred, hdi_P_pred[:,0], hdi_P_pred[:,1], color='green', alpha=0.3, label='90% HDI P_m')
        ax_p.scatter(time_points_obs, observation[1], color='green', marker='s', label='Obs P_m', s=10)
        ax_p.set_title(f"Mummies")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        plot_idx +=1
        
        # Predators
        ax_m = axes[plot_idx]
        mean_M_pred = np.mean(all_row_predictions_M[i, :, :], axis=0)
        hdi_M_pred = az.hdi(all_row_predictions_M[i, :, :], hdi_prob=0.9)
        ax_m.plot(time_points_pred, mean_M_pred, color='red', label='Mean Pred M', linestyle='--')
        ax_m.fill_between(time_points_pred, hdi_M_pred[:,0], hdi_M_pred[:,1], color='red', alpha=0.3, label='90% HDI M')
        ax_m.scatter(time_points_obs, observation[2], color='red', marker='^', label='Obs M', s=10)
        ax_m.set_title(f"Macrolophus")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        plot_idx +=1

    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])

    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()

    print("Plotting predictions for one row...")
    fig.savefig(f"./output_graphs/plot_predictions_for_one_row_{release_ac}Ap.png", dpi=300, bbox_inches="tight")

    return all_row_predictions_A, all_row_predictions_P, all_row_predictions_M

def plot_rolling_3week_predictions(experiment, samples_dict, fitted_jax, prediction_horizon=3, num_prediction_samples=100):
    """
    Generates 3-week ahead predictions starting from each observation point for each row.
    Each row gets its own plot with multiple prediction lines starting from different time points.
    
    Parameters:
    - samples_dict: MCMC posterior samples
    - prediction_horizon: Number of weeks to predict ahead (default 3)
    - num_prediction_samples: Number of posterior samples to use for predictions
    """
    
    # Extract posterior parameters
    posterior_r = samples_dict['r']

    num_total_posterior_samples = posterior_r.shape[0]
    
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_prediction_samples, num_total_posterior_samples),
                                    replace=False
                                )

    print(f"Generating 3-week rolling predictions for {experiment.N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    # Setup plotting
    num_cols_plot = min(3, experiment.N_rows_actual)
    num_rows_plot = int(np.ceil(experiment.N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, 
                            figsize=(6 * num_cols_plot, 5 * num_rows_plot * 3))
    
    if experiment.N_rows_actual == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif num_rows_plot == 1:
        axes = axes.reshape(3, -1)
    
    axes = axes.flatten()
    
    # Color map for different starting points
    colors = plt.cm.brg(np.linspace(0, 1, 7)) 
    
    plot_idx = 0
    
    predictions = {}
    for row_idx in range(experiment.N_rows_actual): 
        print(f"  Processing row {row_idx+1}/{experiment.N_rows_actual} (ID: {experiment.rows_for_model[row_idx]})")
        
        T_obs_this_row = experiment.T_actual_obs_jnp[row_idx]
        
        # Get row-specific data
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]
        
        # Axes for this row
        ax_a = axes[plot_idx]      # Aphids
        ax_p = axes[plot_idx + 1]  # Parasitoids  
        ax_m = axes[plot_idx + 2]  # Predators
        
        # Plot observed data
        time_points_obs = np.arange(T_obs_this_row)
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[row_idx, :T_obs_this_row], 
                    color='blue', marker='o', label='Obs A', s=30, zorder=10)
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[row_idx, :T_obs_this_row], 
                    color='green', marker='s', label='Obs P_m', s=30, zorder=10)
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[row_idx, :T_obs_this_row], 
                    color='red', marker='^', label='Obs M', s=30, zorder=10)
        
        # Generate predictions starting from each observation point
        prediction_legend_added = False
        
        for start_t in range(T_obs_this_row):  # Include predictions from all observation points
            
            # Initial conditions from observations at start_t
            initial_A_at_t = experiment.A_obs_padded[row_idx, start_t]
            initial_P_m_at_t = experiment.P_m_obs_padded[row_idx, start_t]
            initial_M_at_t = experiment.M_obs_padded[row_idx, start_t]
            
            # Storage for predictions from this starting point
            A_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            
            # Generate predictions for each posterior sample
            for k_idx, post_sample_idx in enumerate(pred_indices):
                current_bio_params_tuple = (
                                            samples_dict['mu_r'][post_sample_idx],
                                            samples_dict['mu_K'][post_sample_idx],
                                            samples_dict['mu_a1'][post_sample_idx],
                                            samples_dict['mu_a2'][post_sample_idx],
                                            samples_dict['mu_b1'][post_sample_idx],
                                            samples_dict['mu_b2'][post_sample_idx],
                                            samples_dict['mu_d0'][post_sample_idx],
                                            samples_dict['mu_d1_m'][post_sample_idx],
                                            samples_dict['mu_d1_a'][post_sample_idx],
                                            samples_dict['mu_d2'][post_sample_idx],
                                            samples_dict['mu_b_alt'][post_sample_idx],
                                            samples_dict['mu_refuge_a'][post_sample_idx],
                                            samples_dict['mu_refuge_m'][post_sample_idx],
                                            samples_dict['mu_alt_base'][post_sample_idx],
                                            samples_dict['mu_decay_rate_alt'][post_sample_idx],
                                            samples_dict['mu_Em'][post_sample_idx],
                                            samples_dict['mu_can_param'][post_sample_idx],
                                        )

                adjusted_release_t = current_release_t - start_t 
                adjusted_release_t = jnp.where(adjusted_release_t < 0, -1, adjusted_release_t)
                adjusted_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)

                cv_observation = 0.5
                initial_A_sample = np.random.lognormal(
                    mean=np.log(initial_A_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_P_m_sample = np.random.lognormal(
                    mean=np.log(initial_P_m_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_M_sample = np.random.lognormal(
                    mean=np.log(initial_M_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )

                current_initial_values_tuple = (initial_A_at_t, initial_P_m_at_t, initial_M_at_t)
                current_initial_values_tuple = (initial_A_sample, initial_P_m_sample, initial_M_sample)
                eps_zeros = jnp.zeros(prediction_horizon + 1)
                
                A_pred, P_m_pred, M_pred = fitted_jax(
                    current_bio_params_tuple,
                    current_initial_values_tuple,
                    prediction_horizon + 1,  # +1 to include the starting point
                    current_has_aphidius,
                    current_has_macro,
                    adjusted_release_t,
                    current_release_ac,
                    current_release_m,
                    eps_zeros, eps_zeros, eps_zeros,
                )
                
                A_preds_from_t[k_idx, :] = A_pred
                P_preds_from_t[k_idx, :] = P_m_pred
                M_preds_from_t[k_idx, :] = M_pred
            
            # Calculate mean and confidence intervals
            mean_A_pred = np.mean(A_preds_from_t, axis=0)
            mean_P_pred = np.mean(P_preds_from_t, axis=0)
            mean_M_pred = np.mean(M_preds_from_t, axis=0)
            
            percentile_A_pred = np.percentile(A_preds_from_t, [5, 95], axis=0)
            percentile_P_pred = np.percentile(P_preds_from_t, [5, 95], axis=0)
            percentile_M_pred = np.percentile(M_preds_from_t, [5, 95], axis=0)
            
            # Time points for this prediction
            pred_time_points = np.arange(start_t, start_t + prediction_horizon + 1)
            color = colors[start_t % len(colors)]
            
            # Plot predictions
            pred_label = 'Predictions' if not prediction_legend_added else None
            if pred_label:
                prediction_legend_added = True
                
            _row_id = experiment.rows_for_model[row_idx]
            if _row_id not in predictions:
                _T = int(experiment.T_actual_obs_jnp[row_idx])
                predictions[_row_id] = {
                    'T_obs': _T,
                    'obs': {
                        'A':  np.asarray(experiment.A_obs_padded[row_idx, :_T], dtype=float),
                        'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :_T], dtype=float),
                        'M':  np.asarray(experiment.M_obs_padded[row_idx, :_T], dtype=float),
                    },
                    'forecasts': {},
                }
            predictions[_row_id]['forecasts'][int(start_t)] = {
                'A': np.asarray(A_preds_from_t), 'Pm': np.asarray(P_preds_from_t), 'M': np.asarray(M_preds_from_t),
            }
            ax_a.plot(pred_time_points, mean_A_pred, color=color, alpha=0.8, linewidth=2, label=pred_label)
            #ax_a.fill_between(pred_time_points, hdi_A_pred[:, 0], hdi_A_pred[:, 1], 
            #                color=color, alpha=0.2)
            ax_a.fill_between(pred_time_points, percentile_A_pred[0, :], percentile_A_pred[1, :], 
                  color=color, alpha=0.2)
            if current_has_aphidius:
                ax_p.plot(pred_time_points, mean_P_pred, color=color, alpha=0.8, linewidth=2)
                #ax_p.fill_between(pred_time_points, hdi_P_pred[:, 0], hdi_P_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_p.fill_between(pred_time_points, percentile_P_pred[0, :], percentile_P_pred[1, :], 
                  color=color, alpha=0.2)
            if current_has_macro:
                ax_m.plot(pred_time_points, mean_M_pred, color=color, alpha=0.8, linewidth=2)
                #ax_m.fill_between(pred_time_points, hdi_M_pred[:, 0], hdi_M_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_m.fill_between(pred_time_points, percentile_M_pred[0, :], percentile_M_pred[1, :], 
                  color=color, alpha=0.2)
                d_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            
        # Formatting
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Aphids (3-week predictions)")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        ax_a.grid(True, alpha=0.3)
        
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Mummies (3-week predictions)")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        ax_p.grid(True, alpha=0.3)
        
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Macrolophus (3-week predictions)")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        ax_m.grid(True, alpha=0.3)
        
        plot_idx += 3
    
    # Remove unused subplots
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])
    # Force the interactive window to match the pixel dimensions
    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    #plt.show()
    fig.savefig(f"./output_graphs/plot_rolling_3week_predictions_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}_{experiment.scaling_fn}.png", dpi=300, bbox_inches="tight")
    print("3-week rolling predictions visualization complete!")
    return predictions

def plot_rolling_3week_predictions_row_specific(experiment, samples_dict, fitted_jax, prediction_horizon=3, num_prediction_samples=100):
    """
    Generates 3-week ahead predictions starting from each observation point for each row.
    Each row gets its own plot with multiple prediction lines starting from different time points.
    
    Parameters:
    - samples_dict: MCMC posterior samples
    - prediction_horizon: Number of weeks to predict ahead (default 3)
    - num_prediction_samples: Number of posterior samples to use for predictions
    """
    
    # Extract posterior parameters
    posterior_r = samples_dict['r']
    posterior_K = samples_dict['K']
    posterior_a1 = samples_dict['a1']
    posterior_a2 = samples_dict['a2']
    posterior_b1 = samples_dict['b1']
    posterior_b2 = samples_dict['b2']
    posterior_d0 = samples_dict['d0']
    posterior_d1_m = samples_dict['d1_m']
    posterior_d1_a = samples_dict['d1_a']
    posterior_d2 = samples_dict['d2']
    posterior_b_alt = samples_dict['b_alt']
    posterior_refuge_a = samples_dict['refuge_a']
    posterior_refuge_m = samples_dict['refuge_m']
    posterior_decay_rate_alt = samples_dict['decay_rate_alt']
    posterior_alt_base = samples_dict['alt_base']
    posterior_Em = samples_dict['Em']
    posterior_can_param = samples_dict['can_param']
    posterior_eps_N_row = samples_dict['eps_N']
    posterior_eps_Pm_row = samples_dict['eps_Pm']
    posterior_eps_M_row = samples_dict['eps_M']

    num_total_posterior_samples = posterior_r.shape[0]
    
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_prediction_samples, num_total_posterior_samples),
                                    replace=False
                                )

    print(f"Generating 3-week rolling predictions for {experiment.N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    # Setup plotting
    num_cols_plot = min(3, experiment.N_rows_actual)
    num_rows_plot = int(np.ceil(experiment.N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, 
                            figsize=(6 * num_cols_plot, 5 * num_rows_plot * 3))
    
    if experiment.N_rows_actual == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif num_rows_plot == 1:
        axes = axes.reshape(3, -1)
    
    axes = axes.flatten()
    
    # Color map for different starting points
    colors = plt.cm.brg(np.linspace(0, 1, 7))  # Support up to 20 starting points
    
    plot_idx = 0
    
    predictions = {}
    for row_idx in range(experiment.N_rows_actual): #range(4): #
        print(f"  Processing row {row_idx+1}/{experiment.N_rows_actual} (ID: {experiment.rows_for_model[row_idx]})")
        
        T_obs_this_row = experiment.T_actual_obs_jnp[row_idx]
        
        # Get row-specific data
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]
        
        # Axes for this row
        ax_a = axes[plot_idx]      # Aphids
        ax_p = axes[plot_idx + 1]  # Parasitoids  
        ax_m = axes[plot_idx + 2]  # Predators
        
        # Plot observed data
        time_points_obs = np.arange(T_obs_this_row)
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[row_idx, :T_obs_this_row], 
                    color='blue', marker='o', label='Obs A', s=30, zorder=10)
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[row_idx, :T_obs_this_row], 
                    color='green', marker='s', label='Obs P_m', s=30, zorder=10)
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[row_idx, :T_obs_this_row], 
                    color='red', marker='^', label='Obs M', s=30, zorder=10)
        
        # Generate predictions starting from each observation point
        prediction_legend_added = False
        
        for start_t in range(T_obs_this_row):  # Include predictions from all observation points
            
            # Initial conditions from observations at start_t
            initial_A_at_t = experiment.A_obs_padded[row_idx, start_t]
            initial_P_m_at_t = experiment.P_m_obs_padded[row_idx, start_t]
            initial_M_at_t = experiment.M_obs_padded[row_idx, start_t]
            
            # Storage for predictions from this starting point
            A_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            
            # Generate predictions for each posterior sample
            for k_idx, post_sample_idx in enumerate(pred_indices):
                current_bio_params_tuple = (
                                            posterior_r[post_sample_idx, row_idx],
                                            posterior_K[post_sample_idx, row_idx],
                                            posterior_a1[post_sample_idx, row_idx],
                                            posterior_a2[post_sample_idx, row_idx],
                                            posterior_b1[post_sample_idx, row_idx],
                                            posterior_b2[post_sample_idx, row_idx],
                                            posterior_d0[post_sample_idx, row_idx],
                                            posterior_d1_m[post_sample_idx, row_idx],
                                            posterior_d1_a[post_sample_idx, row_idx],
                                            posterior_d2[post_sample_idx, row_idx],
                                            posterior_b_alt[post_sample_idx, row_idx],
                                            posterior_refuge_a[post_sample_idx, row_idx],
                                            posterior_refuge_m[post_sample_idx, row_idx],
                                            posterior_alt_base[post_sample_idx, row_idx],
                                            posterior_decay_rate_alt[post_sample_idx, row_idx],
                                            posterior_Em[post_sample_idx, row_idx],
                                            posterior_can_param[post_sample_idx, row_idx],
                                        )

                
                # Adjust release times to be relative to start_t
                adjusted_release_t = current_release_t - start_t 
                adjusted_release_t = jnp.where(adjusted_release_t < 0, -1, adjusted_release_t)
                adjusted_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
                cv_observation = 0.5
                initial_A_sample = np.random.lognormal(
                    mean=np.log(initial_A_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_P_m_sample = np.random.lognormal(
                    mean=np.log(initial_P_m_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_M_sample = np.random.lognormal(
                    mean=np.log(initial_M_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )

                current_initial_values_tuple = (initial_A_at_t, initial_P_m_at_t, initial_M_at_t)
                current_initial_values_tuple = (initial_A_sample, initial_P_m_sample, initial_M_sample)
                eps_zeros = jnp.zeros(prediction_horizon + 1)

                current_eps_N = posterior_eps_N_row[post_sample_idx, row_idx] 
                current_eps_Pm = posterior_eps_Pm_row[post_sample_idx, row_idx]
                current_eps_M = posterior_eps_M_row[post_sample_idx, row_idx] 

                #current_initial_values_tuple = (current_initial_A, current_initial_P_m, current_initial_M)
                A_pred, P_m_pred, M_pred = fitted_jax(
                    current_bio_params_tuple,
                    current_initial_values_tuple,
                    prediction_horizon + 1,  # +1 to include the starting point
                    current_has_aphidius,
                    current_has_macro,
                    adjusted_release_t,
                    current_release_ac,
                    current_release_m,
                    current_eps_N, current_eps_Pm, current_eps_M
                )
                
                A_preds_from_t[k_idx, :] = A_pred
                P_preds_from_t[k_idx, :] = P_m_pred
                M_preds_from_t[k_idx, :] = M_pred
            
            # Calculate mean and confidence intervals
            mean_A_pred = np.mean(A_preds_from_t, axis=0)
            mean_P_pred = np.mean(P_preds_from_t, axis=0)
            mean_M_pred = np.mean(M_preds_from_t, axis=0)
            
            # Use ArviZ HDI (warning is now suppressed)
            # OPTION 1: Consistent 90% HDI (matches your other function)
            hdi_A_pred = az.hdi(A_preds_from_t, hdi_prob=0.9)
            hdi_P_pred = az.hdi(P_preds_from_t, hdi_prob=0.9)
            hdi_M_pred = az.hdi(M_preds_from_t, hdi_prob=0.9)

            # OPTION 2: 90% Percentile intervals (more intuitive, includes mean more often)
            percentile_A_pred = np.percentile(A_preds_from_t, [5, 95], axis=0)
            percentile_P_pred = np.percentile(P_preds_from_t, [5, 95], axis=0)
            percentile_M_pred = np.percentile(M_preds_from_t, [5, 95], axis=0)
            
            # Time points for this prediction
            pred_time_points = np.arange(start_t, start_t + prediction_horizon + 1)
            color = colors[start_t % len(colors)]
            
            # Plot predictions
            pred_label = 'Predictions' if not prediction_legend_added else None
            if pred_label:
                prediction_legend_added = True
                
            _row_id = experiment.rows_for_model[row_idx]
            if _row_id not in predictions:
                _T = int(experiment.T_actual_obs_jnp[row_idx])
                predictions[_row_id] = {
                    'T_obs': _T,
                    'obs': {
                        'A':  np.asarray(experiment.A_obs_padded[row_idx, :_T], dtype=float),
                        'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :_T], dtype=float),
                        'M':  np.asarray(experiment.M_obs_padded[row_idx, :_T], dtype=float),
                    },
                    'forecasts': {},
                }
            predictions[_row_id]['forecasts'][int(start_t)] = {
                'A': np.asarray(A_preds_from_t), 'Pm': np.asarray(P_preds_from_t), 'M': np.asarray(M_preds_from_t),
            }
            ax_a.plot(pred_time_points, mean_A_pred, color=color, alpha=0.8, linewidth=2, label=pred_label)
            #ax_a.fill_between(pred_time_points, hdi_A_pred[:, 0], hdi_A_pred[:, 1], 
            #                color=color, alpha=0.2)
            ax_a.fill_between(pred_time_points, percentile_A_pred[0, :], percentile_A_pred[1, :], 
                  color=color, alpha=0.2)
            if current_has_aphidius:
                ax_p.plot(pred_time_points, mean_P_pred, color=color, alpha=0.8, linewidth=2)
                #ax_p.fill_between(pred_time_points, hdi_P_pred[:, 0], hdi_P_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_p.fill_between(pred_time_points, percentile_P_pred[0, :], percentile_P_pred[1, :], 
                  color=color, alpha=0.2)
            if current_has_macro:
                ax_m.plot(pred_time_points, mean_M_pred, color=color, alpha=0.8, linewidth=2)
                #ax_m.fill_between(pred_time_points, hdi_M_pred[:, 0], hdi_M_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_m.fill_between(pred_time_points, percentile_M_pred[0, :], percentile_M_pred[1, :], 
                  color=color, alpha=0.2)
                d_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            
        # Formatting
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Aphids (3-week predictions)")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        ax_a.grid(True, alpha=0.3)
        
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Mummies (3-week predictions)")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        ax_p.grid(True, alpha=0.3)
        
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Macrolophus (3-week predictions)")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        ax_m.grid(True, alpha=0.3)
        
        plot_idx += 3
    
    # Remove unused subplots
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])
    # Force the interactive window to match the pixel dimensions
    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    #plt.show()
    fig.savefig(f"./output_graphs/plot_rolling_3week_predictions_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}_{experiment.scaling_fn}.png", dpi=300, bbox_inches="tight")
    print("3-week rolling predictions visualization complete!")
    return predictions

def plot_rolling_3week_predictions_KF(experiment, samples_dict, fitted_jax, 
                                      prediction_horizon=3, num_prediction_samples=100, 
                                      phase_1_assimilation=False, phase_2_assimilation=False,normalize_scale_bool=False):
    """
    Generates 3-week ahead predictions starting from each observation point for each row.
    Each row gets its own plot with multiple prediction lines starting from different time points.
    
    Parameters:
    - samples_dict: MCMC posterior samples
    - prediction_horizon: Number of weeks to predict ahead (default 3)
    - num_prediction_samples: Number of posterior samples to use for predictions
    """
    
    # Extract posterior parameters
    posterior_r = samples_dict['r']

    num_total_posterior_samples = posterior_r.shape[0]
    
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_prediction_samples, num_total_posterior_samples),
                                    replace=False
                                )

    print(f"Generating 3-week rolling predictions for {experiment.N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    # Setup plotting
    num_cols_plot = min(3, experiment.N_rows_actual)
    num_rows_plot = int(np.ceil(experiment.N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, 
                            figsize=(6 * num_cols_plot, 5 * num_rows_plot * 3))
    
    if experiment.N_rows_actual == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif num_rows_plot == 1:
        axes = axes.reshape(3, -1)
    
    axes = axes.flatten()
    
    # Color map for different starting points
    colors = plt.cm.brg(np.linspace(0, 1, 7)) 
    
    plot_idx = 0
    
    predictions = {}
    for row_idx in range(experiment.N_rows_actual): #range(0, 4): #[1]: # 
        print(f"  Processing row {row_idx+1}/{experiment.N_rows_actual} (ID: {experiment.rows_for_model[row_idx]})")
        
        T_obs_this_row = experiment.T_actual_obs_jnp[row_idx]
        
        # Get row-specific data
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]
        
        # Axes for this row
        ax_a = axes[plot_idx]      # Aphids
        ax_p = axes[plot_idx + 1]  # Parasitoids  
        ax_m = axes[plot_idx + 2]  # Predators
        
        # Plot observed data
        time_points_obs = np.arange(T_obs_this_row)
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[row_idx, :T_obs_this_row], 
                    color='blue', marker='o', label='Obs A', s=30, zorder=10)
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[row_idx, :T_obs_this_row], 
                    color='green', marker='s', label='Obs P_m', s=30, zorder=10)
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[row_idx, :T_obs_this_row], 
                    color='red', marker='^', label='Obs M', s=30, zorder=10)
        
        # Generate predictions starting from each observation point
        prediction_legend_added = False
        
        for start_t in range(T_obs_this_row):  # Include predictions from all observation points
            print(f"    Generating predictions starting from week {start_t}")
            
            # Initial conditions from observations at start_t
            initial_A_at_t = experiment.A_obs_padded[row_idx, start_t]
            initial_P_m_at_t = experiment.P_m_obs_padded[row_idx, start_t]
            initial_M_at_t = experiment.M_obs_padded[row_idx, start_t]
            
            if normalize_scale_bool:
                normalize_scale = 200/initial_A_at_t.max() if initial_A_at_t.max() > 200 else 1.0
            else:
                normalize_scale = 1.0

            # Storage for predictions from this starting point
            A_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            A_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            
            # Generate predictions for each posterior sample
            for k_idx, post_sample_idx in enumerate(pred_indices):
                current_bio_params_tuple = (
                                            samples_dict['mu_r'][post_sample_idx],
                                            samples_dict['mu_K'][post_sample_idx],
                                            samples_dict['mu_a1'][post_sample_idx],
                                            samples_dict['mu_a2'][post_sample_idx],
                                            samples_dict['mu_b1'][post_sample_idx],
                                            samples_dict['mu_b2'][post_sample_idx],
                                            samples_dict['mu_d0'][post_sample_idx],
                                            samples_dict['mu_d1_m'][post_sample_idx],
                                            samples_dict['mu_d1_a'][post_sample_idx],
                                            samples_dict['mu_d2'][post_sample_idx],
                                            samples_dict['mu_b_alt'][post_sample_idx],
                                            samples_dict['mu_refuge_a'][post_sample_idx],
                                            samples_dict['mu_refuge_m'][post_sample_idx],
                                            samples_dict['mu_alt_base'][post_sample_idx],
                                            samples_dict['mu_decay_rate_alt'][post_sample_idx],
                                            samples_dict['mu_Em'][post_sample_idx],
                                            samples_dict['mu_can_param'][post_sample_idx],
                                        )

                # Adjust release times to be relative to start_t
                adjusted_release_t = current_release_t - start_t 
                adjusted_release_t = jnp.where(adjusted_release_t < 0, -1, adjusted_release_t)
                adjusted_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)

                cv_observation = 0.5
                initial_A_sample = np.random.lognormal(
                    mean=np.log(initial_A_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_P_m_sample = np.random.lognormal(
                    mean=np.log(initial_P_m_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )
                initial_M_sample = np.random.lognormal(
                    mean=np.log(initial_M_at_t + 0.1),  # Small offset for zeros
                    sigma=cv_observation
                )

                current_initial_values_tuple = (initial_A_at_t, initial_P_m_at_t, initial_M_at_t)
                current_initial_values_tuple = (initial_A_sample, initial_P_m_sample, initial_M_sample)
                eps_zeros = jnp.zeros(prediction_horizon + 1)
                
                A_pred, P_m_pred, M_pred, P_a_pred, A_upd, P_m_upd, M_upd, P_a_upd = KF_model(
                                                                                                experiment,
                                                                                                row_idx,
                                                                                                start_t,
                                                                                                current_bio_params_tuple,
                                                                                                current_initial_values_tuple,
                                                                                                prediction_horizon + 1,  # +1 to include the starting point
                                                                                                current_has_aphidius,
                                                                                                current_has_macro,
                                                                                                adjusted_release_t,
                                                                                                current_release_ac,
                                                                                                current_release_m,
                                                                                                eps_zeros, eps_zeros, eps_zeros,
                                                                                                phase_1_assimilation=phase_1_assimilation,
                                                                                                phase_2_assimilation=phase_2_assimilation,
                                                                                                scale = normalize_scale
                                                                                            )
                
                # KF_model now returns real-scale (denormalized) values
                A_preds_from_t[k_idx, :] = A_pred
                P_preds_from_t[k_idx, :] = P_m_pred
                M_preds_from_t[k_idx, :] = M_pred
                P_a_preds_from_t[k_idx, :] = P_a_pred
                A_upd_from_t[k_idx, :] = A_upd
                P_upd_from_t[k_idx, :] = P_m_upd
                M_upd_from_t[k_idx, :] = M_upd
                P_a_upd_from_t[k_idx, :] = P_a_upd
            
            # Calculate mean and confidence intervals
            mean_A_pred = np.mean(A_preds_from_t, axis=0)
            mean_P_pred = np.mean(P_preds_from_t, axis=0)
            mean_M_pred = np.mean(M_preds_from_t, axis=0)
            mean_P_a_pred = np.mean(P_a_preds_from_t, axis=0)
            mean_A_upd = np.mean(A_upd_from_t, axis=0)
            mean_P_upd = np.mean(P_upd_from_t, axis=0) 
            mean_M_upd = np.mean(M_upd_from_t, axis=0)
            mean_P_a_upd = np.mean(P_a_upd_from_t, axis=0)
            
            percentile_A_pred = np.percentile(A_preds_from_t, [5, 95], axis=0)
            percentile_P_pred = np.percentile(P_preds_from_t, [5, 95], axis=0)
            percentile_M_pred = np.percentile(M_preds_from_t, [5, 95], axis=0)
            percentile_P_a_pred = np.percentile(P_a_preds_from_t, [5, 95], axis=0)

            # Time points for this prediction
            pred_time_points = np.arange(start_t, start_t + prediction_horizon + 1)
            color = colors[start_t % len(colors)]
            
            # Plot predictions
            pred_label = 'Predictions' if not prediction_legend_added else None
            if pred_label:
                prediction_legend_added = True
                
            _row_id = experiment.rows_for_model[row_idx]
            if _row_id not in predictions:
                _T = int(experiment.T_actual_obs_jnp[row_idx])
                predictions[_row_id] = {
                    'T_obs': _T,
                    'obs': {
                        'A':  np.asarray(experiment.A_obs_padded[row_idx, :_T], dtype=float),
                        'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :_T], dtype=float),
                        'M':  np.asarray(experiment.M_obs_padded[row_idx, :_T], dtype=float),
                    },
                    'forecasts': {},
                }
            predictions[_row_id]['forecasts'][int(start_t)] = {
                'A': np.asarray(A_preds_from_t), 'Pm': np.asarray(P_preds_from_t), 'M': np.asarray(M_preds_from_t),
            }
            ax_a.plot(pred_time_points, mean_A_pred, color=color, alpha=0.8, linewidth=2, label=pred_label)
            ax_a.plot(pred_time_points, mean_A_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
            #ax_a.fill_between(pred_time_points, hdi_A_pred[:, 0], hdi_A_pred[:, 1], 
            #                color=color, alpha=0.2)
            ax_a.fill_between(pred_time_points, percentile_A_pred[0, :], percentile_A_pred[1, :], 
                  color=color, alpha=0.2)
            
            if current_has_aphidius:
                ax_p.plot(pred_time_points, mean_P_pred, color=color, alpha=0.8, linewidth=2)
                ax_p.plot(pred_time_points, mean_P_upd, color=color, alpha=0.4, linewidth=1, label='Updated P_m')
                #ax_p.fill_between(pred_time_points, hdi_P_pred[:, 0], hdi_P_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_p.fill_between(pred_time_points, percentile_P_pred[0, :], percentile_P_pred[1, :], 
                  color=color, alpha=0.2)
                
                ax_p.plot(pred_time_points, mean_P_a_pred, color=color, alpha=0.8, linewidth=2, linestyle=':')
                ax_p.plot(pred_time_points, mean_P_a_upd, color=color, alpha=0.4, linewidth=1, linestyle=':', label='Updated P_a')
                ax_p.fill_between(pred_time_points, percentile_P_a_pred[0, :], percentile_P_a_pred[1, :], 
                  color=color, alpha=0.2)
                
            if current_has_macro:
                ax_m.plot(pred_time_points, mean_M_pred, color=color, alpha=0.8, linewidth=2)
                ax_m.plot(pred_time_points, mean_M_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
                #ax_m.fill_between(pred_time_points, hdi_M_pred[:, 0], hdi_M_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_m.fill_between(pred_time_points, percentile_M_pred[0, :], percentile_M_pred[1, :], 
                  color=color, alpha=0.2)
                d_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            
        # Formatting
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Aphids (3-week predictions)")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        ax_a.grid(True, alpha=0.3)
        
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Mummies (3-week predictions)")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        ax_p.grid(True, alpha=0.3)
        
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Macrolophus (3-week predictions)")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        ax_m.grid(True, alpha=0.3)
        
        plot_idx += 3
    
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])
    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    fig.savefig(f"./output_graphs/plot_rolling_3week_predictions_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}_{experiment.scaling_fn}_KF_phase1={phase_1_assimilation}_phase2={phase_2_assimilation})_Normalized{normalize_scale_bool}.png", dpi=300, bbox_inches="tight")
    print("3-week rolling predictions visualization complete!")
    return predictions

def plot_rolling_3week_predictions_EnKF(experiment, samples_dict, fitted_jax, 
                                      prediction_horizon=3, num_prediction_samples=100, 
                                      phase_1_assimilation=False, phase_2_assimilation=False,):
    """
    Generates 3-week ahead predictions starting from each observation point for each row.
    Each row gets its own plot with multiple prediction lines starting from different time points.
    
    Parameters:
    - samples_dict: MCMC posterior samples
    - prediction_horizon: Number of weeks to predict ahead (default 3)
    - num_prediction_samples: Number of posterior samples to use for predictions
    """
    
    # Extract posterior parameters
    posterior_r = samples_dict['r']

    num_total_posterior_samples = posterior_r.shape[0]
    
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_prediction_samples, num_total_posterior_samples),
                                    replace=False
                                )

    print(f"Generating 3-week rolling predictions for {experiment.N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    # Setup plotting
    num_cols_plot = min(3, experiment.N_rows_actual)
    num_rows_plot = int(np.ceil(experiment.N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, 
                            figsize=(6 * num_cols_plot, 5 * num_rows_plot * 3))
    
    if experiment.N_rows_actual == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif num_rows_plot == 1:
        axes = axes.reshape(3, -1)
    
    axes = axes.flatten()
    
    # Color map for different starting points
    colors = plt.cm.brg(np.linspace(0, 1, 7)) 
    
    plot_idx = 0
    
    predictions = {}
    for row_idx in range(experiment.N_rows_actual): 
        print(f"  Processing row {row_idx+1}/{experiment.N_rows_actual} (ID: {experiment.rows_for_model[row_idx]})")
        
        T_obs_this_row = experiment.T_actual_obs_jnp[row_idx]
        
        # Get row-specific data
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]
        
        # Axes for this row
        ax_a = axes[plot_idx]      # Aphids
        ax_p = axes[plot_idx + 1]  # Parasitoids  
        ax_m = axes[plot_idx + 2]  # Predators
        
        # Plot observed data
        time_points_obs = np.arange(T_obs_this_row)
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[row_idx, :T_obs_this_row], 
                    color='blue', marker='o', label='Obs A', s=30, zorder=10)
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[row_idx, :T_obs_this_row], 
                    color='green', marker='s', label='Obs P_m', s=30, zorder=10)
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[row_idx, :T_obs_this_row], 
                    color='red', marker='^', label='Obs M', s=30, zorder=10)
        
        # Generate predictions starting from each observation point
        prediction_legend_added = False
        
        for start_t in range(T_obs_this_row):  # Include predictions from all observation points
            print(f"    Generating predictions starting from week {start_t}")
            
            # Initial conditions from observations at start_t
            initial_A_at_t = experiment.A_obs_padded[row_idx, start_t]
            initial_P_m_at_t = experiment.P_m_obs_padded[row_idx, start_t]
            initial_M_at_t = experiment.M_obs_padded[row_idx, start_t]
            
            # Storage for predictions from this starting point
            A_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            A_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))

            # Adjust release times to be relative to start_t
            adjusted_release_t = current_release_t - start_t 
            adjusted_release_t = jnp.where(adjusted_release_t < 0, -1, adjusted_release_t)
            adjusted_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            cv_observation = 0.5
            initial_A_sample = np.random.lognormal(
                mean=np.log(initial_A_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            initial_P_m_sample = np.random.lognormal(
                mean=np.log(initial_P_m_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            initial_M_sample = np.random.lognormal(
                mean=np.log(initial_M_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            current_initial_values_tuple = (initial_A_at_t, initial_P_m_at_t, initial_M_at_t)
            current_initial_values_tuple = (initial_A_sample, initial_P_m_sample, initial_M_sample)
            eps_zeros = jnp.zeros(prediction_horizon + 1)

            # Generate predictions for each posterior sample
            A_pred, P_m_pred, M_pred, P_a_pred, A_upd, P_m_upd, M_upd, P_a_upd = EnKF_model( 
                                                                                            experiment,
                                                                                            row_idx,
                                                                                            start_t,
                                                                                            samples_dict,
                                                                                            current_initial_values_tuple,
                                                                                            prediction_horizon + 1,
                                                                                            current_has_aphidius,
                                                                                            current_has_macro,
                                                                                            release_t_array=adjusted_release_t,
                                                                                            release_ac_val = current_release_ac,
                                                                                            release_m_val = current_release_m,
                                                                                            eps_N=eps_zeros, eps_Pm=eps_zeros, eps_M=eps_zeros,
                                                                                            num_member=num_prediction_samples
                                                                                        )
            
            A_preds_from_t = A_pred
            P_preds_from_t = P_m_pred
            M_preds_from_t = M_pred
            P_a_preds_from_t = P_a_pred

            mean_A_pred = np.mean(A_preds_from_t, axis=0)
            mean_P_pred = np.mean(P_preds_from_t, axis=0)
            mean_M_pred = np.mean(M_preds_from_t, axis=0)
            mean_P_a_pred = np.mean(P_a_preds_from_t, axis=0)

            percentile_A_pred = np.percentile(A_preds_from_t, [5, 95], axis=0)
            percentile_P_pred = np.percentile(P_preds_from_t, [5, 95], axis=0)
            percentile_M_pred = np.percentile(M_preds_from_t, [5, 95], axis=0)
            percentile_P_a_pred = np.percentile(P_a_preds_from_t, [5, 95], axis=0)


            # Time points for this prediction
            pred_time_points = np.arange(start_t, start_t + prediction_horizon + 1)
            color = colors[start_t % len(colors)]
            
            # Plot predictions
            pred_label = 'Predictions' if not prediction_legend_added else None
            if pred_label:
                prediction_legend_added = True
            _row_id = experiment.rows_for_model[row_idx]

            if _row_id not in predictions:
                _T = int(experiment.T_actual_obs_jnp[row_idx])
                predictions[_row_id] = {
                    'T_obs': _T,
                    'obs': {
                        'A':  np.asarray(experiment.A_obs_padded[row_idx, :_T], dtype=float),
                        'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :_T], dtype=float),
                        'M':  np.asarray(experiment.M_obs_padded[row_idx, :_T], dtype=float),
                    },
                    'forecasts': {},
                }
            predictions[_row_id]['forecasts'][int(start_t)] = {
                'A': np.asarray(A_preds_from_t), 'Pm': np.asarray(P_preds_from_t), 'M': np.asarray(M_preds_from_t),
            }
            ax_a.plot(pred_time_points, mean_A_pred, color=color, alpha=0.8, linewidth=2, label=pred_label)
            #ax_a.plot(pred_time_points, mean_A_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
            #ax_a.fill_between(pred_time_points, hdi_A_pred[:, 0], hdi_A_pred[:, 1], 
            #                color=color, alpha=0.2)
            ax_a.fill_between(pred_time_points, percentile_A_pred[0, :], percentile_A_pred[1, :], 
                  color=color, alpha=0.2)
            
            if current_has_aphidius:
                ax_p.plot(pred_time_points, mean_P_pred, color=color, alpha=0.8, linewidth=2)
                #ax_p.plot(pred_time_points, mean_P_upd, color=color, alpha=0.4, linewidth=1, label='Updated P_m')
                #ax_p.fill_between(pred_time_points, hdi_P_pred[:, 0], hdi_P_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_p.fill_between(pred_time_points, percentile_P_pred[0, :], percentile_P_pred[1, :], 
                  color=color, alpha=0.2)
                
                ax_p.plot(pred_time_points, mean_P_a_pred, color=color, alpha=0.8, linewidth=2, linestyle=':')
                #ax_p.plot(pred_time_points, mean_P_a_upd, color=color, alpha=0.4, linewidth=1, linestyle=':', label='Updated P_a')
                ax_p.fill_between(pred_time_points, percentile_P_a_pred[0, :], percentile_P_a_pred[1, :], 
                  color=color, alpha=0.2)
                
            if current_has_macro:
                ax_m.plot(pred_time_points, mean_M_pred, color=color, alpha=0.8, linewidth=2)
                #ax_m.plot(pred_time_points, mean_M_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
                #ax_m.fill_between(pred_time_points, hdi_M_pred[:, 0], hdi_M_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_m.fill_between(pred_time_points, percentile_M_pred[0, :], percentile_M_pred[1, :], 
                  color=color, alpha=0.2)
                d_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            
        # Formatting
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Aphids (3-week predictions)")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        ax_a.grid(True, alpha=0.3)
        
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Mummies (3-week predictions)")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        ax_p.grid(True, alpha=0.3)
        
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Macrolophus (3-week predictions)")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        ax_m.grid(True, alpha=0.3)
        
        plot_idx += 3
    
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])
    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    fig.savefig(f"./output_graphs/plot_rolling_3week_predictions_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}_{experiment.scaling_fn}_EnKF.png", dpi=300, bbox_inches="tight")
    print("3-week rolling predictions visualization complete!")
    return predictions


def plot_rolling_3week_predictions_PF(experiment, samples_dict, fitted_jax, 
                                      prediction_horizon=3, num_prediction_samples=100, 
                                      phase_1_assimilation=False, phase_2_assimilation=False,):
    """
    Generates 3-week ahead predictions starting from each observation point for each row.
    Each row gets its own plot with multiple prediction lines starting from different time points.
    
    Parameters:
    - samples_dict: MCMC posterior samples
    - prediction_horizon: Number of weeks to predict ahead (default 3)
    - num_prediction_samples: Number of posterior samples to use for predictions
    """
    
    # Extract posterior parameters
    posterior_r = samples_dict['r']

    num_total_posterior_samples = posterior_r.shape[0]
    
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_prediction_samples, num_total_posterior_samples),
                                    replace=False
                                )

    print(f"Generating 3-week rolling predictions for {experiment.N_rows_actual} rows using {len(pred_indices)} posterior samples...")

    # Setup plotting
    num_cols_plot = min(3, experiment.N_rows_actual)
    num_rows_plot = int(np.ceil(experiment.N_rows_actual / num_cols_plot))
    fig, axes = plt.subplots(num_rows_plot * 3, num_cols_plot, 
                            figsize=(6 * num_cols_plot, 5 * num_rows_plot * 3))
    
    if experiment.N_rows_actual == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
    elif num_rows_plot == 1:
        axes = axes.reshape(3, -1)
    
    axes = axes.flatten()
    
    # Color map for different starting points
    colors = plt.cm.brg(np.linspace(0, 1, 7))  # Support up to 20 starting points
    
    plot_idx = 0
    
    predictions = {}
    for row_idx in range(experiment.N_rows_actual): #[2]: #range(experiment.N_rows_actual): # range(0, 4): #
        print(f"  Processing row {row_idx+1}/{experiment.N_rows_actual} (ID: {experiment.rows_for_model[row_idx]})")
        
        T_obs_this_row = experiment.T_actual_obs_jnp[row_idx]
        
        # Get row-specific data
        current_has_aphidius = experiment.has_aphidius_flags_jnp[row_idx]
        current_has_macro = experiment.has_macro_flags_jnp[row_idx]
        current_release_t = experiment.release_t_padded_jnp[row_idx, :]
        current_release_ac = experiment.release_ac_num_jnp[row_idx]
        current_release_m = experiment.release_m_num_jnp[row_idx]
        
        # Axes for this row
        ax_a = axes[plot_idx]      # Aphids
        ax_p = axes[plot_idx + 1]  # Parasitoids  
        ax_m = axes[plot_idx + 2]  # Predators
        
        # Plot observed data
        time_points_obs = np.arange(T_obs_this_row)
        ax_a.scatter(time_points_obs, experiment.A_obs_padded[row_idx, :T_obs_this_row], 
                    color='blue', marker='o', label='Obs A', s=30, zorder=10)
        ax_p.scatter(time_points_obs, experiment.P_m_obs_padded[row_idx, :T_obs_this_row], 
                    color='green', marker='s', label='Obs P_m', s=30, zorder=10)
        ax_m.scatter(time_points_obs, experiment.M_obs_padded[row_idx, :T_obs_this_row], 
                    color='red', marker='^', label='Obs M', s=30, zorder=10)
        
        # Generate predictions starting from each observation point
        prediction_legend_added = False
        
        for start_t in range(T_obs_this_row):  # Include predictions from all observation points
            print(f"    Generating predictions starting from week {start_t}")
            
            # Initial conditions from observations at start_t
            initial_A_at_t = experiment.A_obs_padded[row_idx, start_t]
            initial_P_m_at_t = experiment.P_m_obs_padded[row_idx, start_t]
            initial_M_at_t = experiment.M_obs_padded[row_idx, start_t]
            
            # Storage for predictions from this starting point
            A_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_preds_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            A_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            M_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))
            P_a_upd_from_t = np.zeros((len(pred_indices), prediction_horizon + 1))

            # Adjust release times to be relative to start_t
            adjusted_release_t = current_release_t - start_t 
            adjusted_release_t = jnp.where(adjusted_release_t < 0, -1, adjusted_release_t)
            adjusted_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            cv_observation = 0.2
            initial_A_sample = np.random.lognormal(
                mean=np.log(initial_A_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            initial_P_m_sample = np.random.lognormal(
                mean=np.log(initial_P_m_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            initial_M_sample = np.random.lognormal(
                mean=np.log(initial_M_at_t + 0.1),  # Small offset for zeros
                sigma=cv_observation
                )
            current_initial_values_tuple = (initial_A_at_t, initial_P_m_at_t, initial_M_at_t)
            current_initial_values_tuple = (initial_A_sample, initial_P_m_sample, initial_M_sample)
            # eps is a no-op here (zeros); size it past the largest absolute time index (start_t + horizon).
            # The PF indexes eps_N by absolute time, and NumPy (unlike JAX) raises on out-of-bounds.
            eps_zeros = jnp.zeros(int(experiment.T_max_actual) + prediction_horizon + 1)
            #eps_zeros = jnp.full(prediction_horizon + 1, 0.5)

            # Generate predictions for each posterior sample
            A_pred, P_m_pred, M_pred, P_a_pred, A_upd, P_m_upd, M_upd, P_a_upd = Auxiliary_PF_model( #PF_model( #
                                                                                            experiment,
                                                                                            row_idx,
                                                                                            start_t,
                                                                                            samples_dict,
                                                                                            current_initial_values_tuple,
                                                                                            prediction_horizon + 1,
                                                                                            current_has_aphidius,
                                                                                            current_has_macro,
                                                                                            release_t_array=adjusted_release_t,
                                                                                            release_ac_val = current_release_ac,
                                                                                            release_m_val = current_release_m,
                                                                                            eps_N=eps_zeros, eps_Pm=eps_zeros, eps_M=eps_zeros,
                                                                                        )
            
            A_preds_from_t = A_pred
            P_preds_from_t = P_m_pred
            M_preds_from_t = M_pred
            P_a_preds_from_t = P_a_pred
            A_upd_from_t = A_upd
            P_upd_from_t = P_m_upd
            M_upd_from_t = M_upd
            P_a_upd_from_t = P_a_upd
            #A_preds_from_t shape: (num_prediction_samples, prediction_horizon + 1)
            #A_preds_from_t, P_preds_from_t, M_preds_from_t, P_a_preds_from_t, A_upd_from_t, P_upd_from_t, M_upd_from_t, P_a_upd_from_t 

            # Calculate mean and confidence intervals
            mean_A_pred = np.mean(A_preds_from_t, axis=0)
            mean_P_pred = np.mean(P_preds_from_t, axis=0)
            mean_M_pred = np.mean(M_preds_from_t, axis=0)
            mean_P_a_pred = np.mean(P_a_preds_from_t, axis=0)
            mean_A_upd = np.mean(A_upd_from_t, axis=0)
            mean_P_upd = np.mean(P_upd_from_t, axis=0) 
            mean_M_upd = np.mean(M_upd_from_t, axis=0)
            mean_P_a_upd = np.mean(P_a_upd_from_t, axis=0)
            
            # OPTION 2: 90% Percentile intervals (more intuitive, includes mean more often)
            percentile_A_pred = np.percentile(A_preds_from_t, [5, 95], axis=0)
            percentile_P_pred = np.percentile(P_preds_from_t, [5, 95], axis=0)
            percentile_M_pred = np.percentile(M_preds_from_t, [5, 95], axis=0)
            percentile_P_a_pred = np.percentile(P_a_preds_from_t, [5, 95], axis=0)
            #percentile_A_upd = np.percentile(A_upd_from_t, [5, 95], axis=0)
            #percentile_P_upd = np.percentile(P_upd_from_t, [5, 95], axis=0)
            #percentile_M_upd = np.percentile(M_upd_from_t, [5, 95], axis=0)
            #percentile_P_a_upd = np.percentile(P_a_upd_from_t, [5, 95], axis=0)

            # Time points for this prediction
            pred_time_points = np.arange(start_t, start_t + prediction_horizon + 1)
            color = colors[start_t % len(colors)]
            
            # Plot predictions
            pred_label = 'Predictions' if not prediction_legend_added else None
            if pred_label:
                prediction_legend_added = True
            _row_id = experiment.rows_for_model[row_idx]
            if _row_id not in predictions:
                _T = int(experiment.T_actual_obs_jnp[row_idx])
                predictions[_row_id] = {
                    'T_obs': _T,
                    'obs': {
                        'A':  np.asarray(experiment.A_obs_padded[row_idx, :_T], dtype=float),
                        'Pm': np.asarray(experiment.P_m_obs_padded[row_idx, :_T], dtype=float),
                        'M':  np.asarray(experiment.M_obs_padded[row_idx, :_T], dtype=float),
                    },
                    'forecasts': {},
                }
            predictions[_row_id]['forecasts'][int(start_t)] = {
                'A': np.asarray(A_preds_from_t), 'Pm': np.asarray(P_preds_from_t), 'M': np.asarray(M_preds_from_t),
            }
            ax_a.plot(pred_time_points, mean_A_pred, color=color, alpha=0.8, linewidth=2, label=pred_label)
            #ax_a.plot(pred_time_points, mean_A_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
            #ax_a.fill_between(pred_time_points, hdi_A_pred[:, 0], hdi_A_pred[:, 1], 
            #                color=color, alpha=0.2)
            ax_a.fill_between(pred_time_points, percentile_A_pred[0, :], percentile_A_pred[1, :], 
                  color=color, alpha=0.2)
            
            if current_has_aphidius:
                ax_p.plot(pred_time_points, mean_P_pred, color=color, alpha=0.8, linewidth=2)
                #ax_p.plot(pred_time_points, mean_P_upd, color=color, alpha=0.4, linewidth=1, label='Updated P_m')
                #ax_p.fill_between(pred_time_points, hdi_P_pred[:, 0], hdi_P_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_p.fill_between(pred_time_points, percentile_P_pred[0, :], percentile_P_pred[1, :], 
                  color=color, alpha=0.2)
                
                ax_p.plot(pred_time_points, mean_P_a_pred, color=color, alpha=0.8, linewidth=2, linestyle=':')
                #ax_p.plot(pred_time_points, mean_P_a_upd, color=color, alpha=0.4, linewidth=1, linestyle=':', label='Updated P_a')
                ax_p.fill_between(pred_time_points, percentile_P_a_pred[0, :], percentile_P_a_pred[1, :], 
                  color=color, alpha=0.2)
                
            if current_has_macro:
                ax_m.plot(pred_time_points, mean_M_pred, color=color, alpha=0.8, linewidth=2)
                #ax_m.plot(pred_time_points, mean_M_upd, color=color, alpha=0.4, linewidth=1, label='Updated')
                #ax_m.fill_between(pred_time_points, hdi_M_pred[:, 0], hdi_M_pred[:, 1], 
                #                color=color, alpha=0.2)
                ax_m.fill_between(pred_time_points, percentile_M_pred[0, :], percentile_M_pred[1, :], 
                  color=color, alpha=0.2)
                d_release_t = jnp.where(adjusted_release_t >= prediction_horizon + 1, -1, adjusted_release_t)
            
        # Formatting
        ax_a.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Aphids (3-week predictions)")
        ax_a.set_ylabel("Aphids/stem")
        ax_a.legend(fontsize='small')
        ax_a.grid(True, alpha=0.3)
        
        ax_p.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Mummies (3-week predictions)")
        ax_p.set_ylabel("Mummies/stem")
        ax_p.legend(fontsize='small')
        ax_p.grid(True, alpha=0.3)
        
        ax_m.set_title(f"Row ID: {experiment.rows_for_model[row_idx]} - Macrolophus (3-week predictions)")
        ax_m.set_ylabel("Macrolophus/stem")
        ax_m.set_xlabel("Week")
        ax_m.legend(fontsize='small')
        ax_m.grid(True, alpha=0.3)
        
        plot_idx += 3
    
    # Remove unused subplots
    for k in range(plot_idx, len(axes)):
        fig.delaxes(axes[k])
    # Force the interactive window to match the pixel dimensions
    try:
        manager = plt.get_current_fig_manager()
        manager.window.resize(
            int(fig.get_figwidth() * fig.dpi),
            int(fig.get_figheight() * fig.dpi)
        )
    except AttributeError:
        pass
    plt.tight_layout()
    #plt.show()
    fig.savefig(f"./output_graphs/plot_rolling_3week_predictions_{experiment.release_ac_num}Ap_model{experiment.model_year}_data{experiment.data_year}_{experiment.download_date}_{experiment.download_id}_{experiment.scaling_fn}_PF.png", dpi=300, bbox_inches="tight")
    print("3-week rolling predictions visualization complete!")
    return predictions

