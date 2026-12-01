import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.handlers
import jax.numpy as jnp
from jax import vmap


# core model to simulate aphid, parasitoid, and predator dynamics based on the HBSSM structure, with parameters that can vary by row and time-varying process noise. This is the function that will be called inside the vectorized model function for training.
def KF_model( # Renamed to indicate it's the raw version
    experiment,
    row_idx,
    start_t,
    bio_params_tuple,
    initial_values_tuple,
    T_max_sim, # Max simulation time = prediction horizon
    has_aphidius_flag,
    has_macro_flag,
    release_t_array,
    release_ac_val,
    release_m_val,
    eps_N, eps_Pm, eps_M,
    phase_1_assimilation=True, # Whether to run the initial assimilation phase
    phase_2_assimilation=True,  # Whether to run assimilation during the main prediction loop,
    scale = 1
    ):

    # Unpack biological parameters (17 parameters)
    r_val, K_val, a1_val, a2_val, b1_val, b2_val, d0_val, d1_m_val, d1_a_val, d2_val, \
    b_alt_val, refuge_a_param, refuge_m_param, K_M_alt_base_val, decay_rate_alt_food_val, Em_val, can_param = bio_params_tuple

    A_start_t, P_m_start_t, M_start_t = initial_values_tuple

    has_aphidius_f = has_aphidius_flag.astype(jnp.float32)
    has_macro_f = has_macro_flag.astype(jnp.float32)

    # Effective parameters based on species presence
    a1_eff = a1_val * has_aphidius_f
    b1_eff = b1_val * has_aphidius_f
    d1_a_eff = d1_a_val * has_aphidius_f
    Em_eff = Em_val * has_aphidius_f
    d1_m_eff = d1_m_val * has_aphidius_f

    a2_eff = a2_val * has_macro_f
    b2_eff = b2_val * has_macro_f
    d2_eff = d2_val * has_macro_f
    b_alt_eff = b_alt_val * has_macro_f
    bio_params_tuple_eff = (r_val, K_val, a1_eff, b1_eff, d1_a_eff, Em_eff,
                             d1_m_eff, a2_eff, b2_eff, d2_eff, b_alt_eff, 
                             refuge_a_param, refuge_m_param, K_M_alt_base_val, decay_rate_alt_food_val, can_param)
    

    parasitism_hist = jnp.zeros(3)
    new_mummies_hist = jnp.zeros(3)
    survivor_hist = jnp.zeros(3).at[0].set(jnp.maximum(0.1,A_start_t))
    Q_A, Q_Pm, Q_M = 0.5, 0.5, 0.5
    R_A, R_Pm, R_M = 0.3, 0.3, 0.5
    var_A, var_Pm, var_M = 0.5, 0.5, 0.5

    if phase_1_assimilation:
        # Dynamic state variables (evolve through the loop)
        assimilation_window = np.min([3, start_t])  # Ensure we have enough history for the initial state sampling
        cv_observation = 0.5  # Coefficient of variation for the lognormal sampling of initial state

        
        assimilation_A0 = np.maximum(0.01, np.random.lognormal(
            mean=np.log(experiment.A_obs_padded[row_idx, start_t - assimilation_window] + 0.1),  # Small offset for zeros
            sigma=cv_observation
        ))
        assimilation_P_m0 = np.maximum(0.01, np.random.lognormal(
            mean=np.log(experiment.P_m_obs_padded[row_idx, start_t - assimilation_window] + 0.1),  # Small offset for zeros
            sigma=cv_observation
        ))
        assimilation_M0 = np.maximum(0.01, np.random.lognormal(
            mean=np.log(experiment.M_obs_padded[row_idx, start_t - assimilation_window] + 0.1),  # Small offset for zeros
            sigma=cv_observation
        ))
        assimilation_P_a0 = np.maximum(0.1, assimilation_P_m0 * 0.1) * has_aphidius_f

        A_curr,   P_a_curr = assimilation_A0, assimilation_P_a0
        P_m_curr, M_curr   = assimilation_P_m0, assimilation_M0

        A_curr *= scale
        P_a_curr *= scale
        P_m_curr *= scale
        M_curr *= scale

        new_mummies_ready_to_emerge_steady_state = (d1_m_eff * P_m_curr) / (1- Em_eff)
        new_mummies_hist = jnp.array([new_mummies_ready_to_emerge_steady_state, 0, 0])
        P_a_curr = Em_eff* new_mummies_ready_to_emerge_steady_state / (d1_a_eff + 1e-6)

        A_assimilation_predicted_steps, P_m_assimilation_predicted_steps, M_assimilation_predicted_steps, P_a_assimilation_predicted_steps = [A_curr], [P_m_curr], [M_curr], [P_a_curr]
        A_assimilation_updated_steps, P_m_assimilation_updated_steps, M_assimilation_updated_steps, P_a_assimilation_updated_steps = [A_curr], [P_m_curr], [M_curr], [P_a_curr]

        for t_idx in range(-assimilation_window, 0):
            if start_t + t_idx < 0:
                continue  # Skip if we don't have enough history for this time step
            bio_carry = (
                A_curr, P_a_curr, P_m_curr, M_curr,
                parasitism_hist, new_mummies_hist, survivor_hist,
                bio_params_tuple_eff,
                has_aphidius_f, has_macro_f,
                release_t_array, release_ac_val, release_m_val,
                eps_N, eps_Pm, eps_M,
            )

            (A_pred, P_a_pred, P_m_pred, M_pred,
            next_parasitism_hist, next_new_mummies_hist, next_survivor_hist
            ) = full_process_model(bio_carry, start_t + t_idx)

            # start_t: the actual week of forecasting, t_idx: the index within the prediction horizon (0, 1, 2 for 3-week forecast)
            has_obs = (start_t+ t_idx + 1) < int(experiment.T_actual_obs_jnp[row_idx])

            obs_A_t  = experiment.A_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0
            obs_Pm_t = experiment.P_m_obs_padded[row_idx, start_t + t_idx + 1] if has_obs else 0.0
            obs_M_t  = experiment.M_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0

            obs_A_t = np.multiply(obs_A_t, scale)
            obs_Pm_t = np.multiply(obs_Pm_t, scale)
            obs_M_t = np.multiply(obs_M_t, scale)


            A_upd,  var_A  = scalar_kf(A_pred,   var_A,  Q_A,  obs_A_t,  R_A,  has_obs)
            P_m_upd, var_Pm = scalar_kf(P_m_pred, var_Pm, Q_Pm, obs_Pm_t, R_Pm, has_obs)
            correction_ratio = (P_m_upd/P_m_pred)
            next_new_mummies_hist *= correction_ratio
            M_upd,  var_M  = scalar_kf(M_pred,   var_M,  Q_M,  obs_M_t,  R_M,  has_obs)
            P_a_upd = P_a_pred * correction_ratio

            A_assimilation_predicted_steps.append(A_pred)
            P_m_assimilation_predicted_steps.append(P_m_pred)
            M_assimilation_predicted_steps.append(M_pred)
            P_a_assimilation_predicted_steps.append(P_a_pred)

            A_assimilation_updated_steps.append(A_upd)
            P_m_assimilation_updated_steps.append(P_m_upd)
            M_assimilation_updated_steps.append(M_upd)
            P_a_assimilation_updated_steps.append(P_a_upd)

            # Advance state for next iteration (P_a is unobserved — pass predicted forward)
            A_curr   = A_upd
            P_a_curr = P_a_upd
            P_m_curr = P_m_upd
            M_curr   = M_upd
            parasitism_hist  = next_parasitism_hist
            new_mummies_hist = next_new_mummies_hist
            survivor_hist    = next_survivor_hist

        # A_curr is the KF-filtered state at end of Phase 1 — use it as Phase 2 starting point
        A_predicted_steps,  P_m_predicted_steps,  M_predicted_steps, P_a_predicted_steps  = [A_curr],   [P_m_curr],   [M_curr], [P_a_curr]
        A_updated_steps,    P_m_updated_steps,    M_updated_steps, P_a_updated_steps    = [A_curr],   [P_m_curr],   [M_curr], [P_a_curr]

    else: 
        # No Phase 1 assimilation, start directly with the raw initial values for the prediction loop
        # Predict from forecast week without warm-up/assimilation, using the provided initial values from start_t
        A0_init  = np.maximum(0.01, A_start_t)  
        P_m0_init = np.maximum(0.01, P_m_start_t) * has_aphidius_f
        M0_init   = np.maximum(0.01, M_start_t)  * has_macro_f
        P_a0_init = jnp.maximum(0.1, P_m_start_t * 0.1) * has_aphidius_f

        A_curr,   P_a_curr = A0_init,  P_a0_init
        P_m_curr, M_curr   = P_m0_init, M0_init
        # setup list and prepend initial state (after assimilation) to the predictions list
        A_predicted_steps, P_m_predicted_steps, M_predicted_steps, P_a_predicted_steps = [A_curr], [P_m_curr], [M_curr], [P_a_curr]
        A_updated_steps, P_m_updated_steps, M_updated_steps, P_a_updated_steps = [A_curr], [P_m_curr], [M_curr], [P_a_curr]

    for t_idx in range(T_max_sim - 1):
        bio_carry = (
            A_curr, P_a_curr, P_m_curr, M_curr,
            parasitism_hist, new_mummies_hist, survivor_hist,
            bio_params_tuple_eff,
            has_aphidius_f, has_macro_f,
            release_t_array, release_ac_val, release_m_val,
            eps_N, eps_Pm, eps_M,
        )

        (A_pred, P_a_pred, P_m_pred, M_pred,
         next_parasitism_hist, next_new_mummies_hist, next_survivor_hist
         ) = full_process_model(bio_carry, start_t + t_idx)

        # start_t: the actual week of forecasting, t_idx: the index within the prediction horizon (0, 1, 2 for 3-week forecast)
        has_obs = (start_t+ t_idx + 1) < int(experiment.T_actual_obs_jnp[row_idx])

        obs_A_t  = experiment.A_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0
        obs_Pm_t = experiment.P_m_obs_padded[row_idx, start_t + t_idx + 1] if has_obs else 0.0
        obs_M_t  = experiment.M_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0

        if phase_2_assimilation and has_obs:
            A_upd,  var_A  = scalar_kf(A_pred,   var_A,  Q_A,  obs_A_t,  R_A,  has_obs)
            P_m_upd, var_Pm = scalar_kf(P_m_pred, var_Pm, Q_Pm, obs_Pm_t, R_Pm, has_obs)
            correction_ratio = (P_m_upd/P_m_pred)
            next_new_mummies_hist = new_mummies_hist * correction_ratio
            P_a_upd = P_a_upd 
            M_upd,  var_M  = scalar_kf(M_pred,   var_M,  Q_M,  obs_M_t,  R_M,  has_obs)
        else:
            A_upd, P_m_upd, M_upd, P_a_upd = A_pred, P_m_pred, M_pred, P_a_pred

        A_predicted_steps.append(A_pred)
        P_m_predicted_steps.append(P_m_pred)
        M_predicted_steps.append(M_pred)
        P_a_predicted_steps.append(P_a_pred)
        A_updated_steps.append(A_upd)
        P_m_updated_steps.append(P_m_upd)
        M_updated_steps.append(M_upd)
        P_a_updated_steps.append(P_a_upd)

        # Advance state for next iteration (P_a is unobserved — pass predicted forward)
        A_curr   = A_upd
        P_a_curr = P_a_upd
        P_m_curr = P_m_upd
        M_curr   = M_upd
        parasitism_hist  = next_parasitism_hist
        new_mummies_hist = next_new_mummies_hist
        survivor_hist    = next_survivor_hist

    # Denormalize back to observation scale (state/obs ran in normalized space when scale != 1)
    A_predicted_steps   = [x / scale for x in A_predicted_steps]
    P_m_predicted_steps = [x / scale for x in P_m_predicted_steps]
    M_predicted_steps   = [x / scale for x in M_predicted_steps]
    P_a_predicted_steps = [x / scale for x in P_a_predicted_steps]
    A_updated_steps   = [x / scale for x in A_updated_steps]
    P_m_updated_steps = [x / scale for x in P_m_updated_steps]
    M_updated_steps   = [x / scale for x in M_updated_steps]
    P_a_updated_steps = [x / scale for x in P_a_updated_steps]

    return A_predicted_steps, P_m_predicted_steps, M_predicted_steps, P_a_predicted_steps, A_updated_steps, P_m_updated_steps, M_updated_steps, P_a_updated_steps

def scalar_kf(x_pred, var_prev, Q, z, R, has_obs):
    """
    Scalar Kalman update for a single species at one time step.

        x_pred    : prior mean from the process model       (predicted state)
        var_prev  : posterior variance from the previous step
        Q         : process noise variance
        z         : observation at this step
        R         : observation noise variance
        has_obs   : if False, skip the update (no measurement available)
    """
    floor = 0.1
    x_pred  = jnp.log(jnp.maximum(x_pred, floor))
    z      = jnp.log(jnp.maximum(z, floor))
    # --- Predict step: inflate variance by process noise ---
    var_pred = var_prev + Q

    # --- No measurement: posterior = prior ---
    if not has_obs:
        return jnp.exp(x_pred), var_pred

    # --- Update step: standard scalar Kalman equations ---
    innovation     = z - x_pred              # measurement residual
    innovation_var = var_pred + R            # S = H P Hᵀ + R, with H = 1
    kalman_gain    = var_pred / innovation_var

    x_upd   = x_pred + kalman_gain * innovation
    var_upd = (1.0 - kalman_gain) * var_pred

    x_upd   = jnp.exp(x_upd)   
    return x_upd, var_upd


def full_process_model(carry_state, t_idx,):
    (A_curr, P_a_curr, P_m_curr, M_curr, \
    parasitism_hist, new_mummies_hist, survivor_hist, bio_params_tuple_eff,\
    has_aphidius_f, has_macro_f, release_t_array, \
    release_ac_val, release_m_val, \
    eps_N, eps_Pm, eps_M)  = carry_state
 
    r_val, K_val, a1_eff, b1_eff, d1_a_eff, Em_eff,\
    d1_m_eff, a2_eff, b2_eff, d2_eff, b_alt_eff, \
    refuge_a_param, refuge_m_param, K_M_alt_base_val, decay_rate_alt_food_val, can_param = bio_params_tuple_eff

    is_release_time = jnp.any(release_t_array == t_idx)
    P_a_after_release = P_a_curr + jnp.where(t_idx<120, release_ac_val, 0.0) * has_aphidius_f
    M_release_for_next_step = jnp.where(is_release_time, release_m_val, 0.0) * has_macro_f
    M_curr = M_curr + M_release_for_next_step

    available_prey = A_curr 

    predation_rate_m = a2_eff * available_prey * 50.0 / (50.0 + available_prey + 1e-6)
    predation = jnp.minimum(available_prey, predation_rate_m * M_curr) * has_macro_f
    predation = jnp.maximum(0.0, predation)
    remaining_available_after_predation = jnp.maximum(0.0, available_prey - predation)

    search_efficiency_p = a1_eff
    mean_encounters = search_efficiency_p * P_a_after_release
    escape_probability = jnp.exp(-mean_encounters)

    newly_parasitized = remaining_available_after_predation * (1.0 - escape_probability) * has_aphidius_f
    parasitism = newly_parasitized

    total_removed_by_enemies = parasitism + predation
    survivors_t = jnp.maximum(0.0, A_curr - total_removed_by_enemies)

    next_survivor_hist = jnp.roll(survivor_hist, 1).at[0].set(survivors_t)
    
    growth_current_A_density = K_val / (survivors_t + 1e-6)
    growth = r_val * survivors_t * jnp.log(growth_current_A_density + 1e-6)
    growth = jnp.maximum(0.0, growth)

    aphid_natural_mortality = 0.1 * survivors_t 
    process_N = (growth - aphid_natural_mortality) * jnp.exp(eps_N[t_idx])
    A_next = jnp.maximum(0.1, survivors_t + process_N)

    current_new_mummies_if_aph = parasitism
    mummies_ready_to_emerge_if_aph = new_mummies_hist[0]

    net_change_P_m_if_aph = current_new_mummies_if_aph - Em_eff * mummies_ready_to_emerge_if_aph - d1_m_eff * P_m_curr
    P_m_next_if_aph = jnp.maximum(0.1, P_m_curr + net_change_P_m_if_aph * jnp.exp(eps_Pm[t_idx]))

    net_change_P_a_if_aph = Em_eff * mummies_ready_to_emerge_if_aph - d1_a_eff * P_a_after_release
    P_a_next_if_aph = jnp.maximum(0.1, P_a_after_release + net_change_P_a_if_aph)
    
    P_m_next = jnp.where(has_aphidius_f > 0.5, P_m_next_if_aph, 0.0)
    P_a_next = jnp.where(has_aphidius_f > 0.5, P_a_next_if_aph, 0.0)

    next_parasitism_hist_aph = jnp.where(has_aphidius_f > 0.5, jnp.roll(parasitism_hist, 1).at[0].set(parasitism), parasitism_hist)
    next_new_mummies_hist_aph = jnp.where(has_aphidius_f > 0.5, jnp.roll(new_mummies_hist, 1).at[0].set(current_new_mummies_if_aph), new_mummies_hist)


    growth_on_prey_if_macro =  b2_eff * predation
    carry_alt = jnp.maximum(-0.5, 1.0 - M_curr / K_M_alt_base_val)

    growth_on_alt_if_macro = b_alt_eff * M_curr* carry_alt
    
    density_loss_denom_if_macro = can_param + survivors_t + 1e-6  
    density_loss_rate_if_macro = jnp.maximum(0.01, 1.0 / density_loss_denom_if_macro)
    density_loss_if_macro = M_curr * density_loss_rate_if_macro
    natural_mortality_m_if_macro = d2_eff * M_curr
    
    net_change_M_if_macro = growth_on_alt_if_macro + growth_on_prey_if_macro  - natural_mortality_m_if_macro - density_loss_if_macro
    net_change_M_if_macro = jnp.maximum(net_change_M_if_macro, -0.7 * M_curr)

    M_next_if_macro = jnp.maximum(0.1, M_curr + net_change_M_if_macro * jnp.exp(eps_M[t_idx]))

    M_next = jnp.where(has_macro_f > 0.5, M_next_if_macro, 0.0)

    return (A_next, P_a_next, P_m_next, M_next, next_parasitism_hist_aph, next_new_mummies_hist_aph, next_survivor_hist)

# Training purposes: we will use the same model structure but with a different simulation function that incorporates observed enemy dynamics, to help the model learn better from the data. The above function is the "raw" version that simulates both aphids and enemies, while the new function will take observed enemy values as input and only simulate aphid dynamics based on those.
def hbssm_model_vectorized_from_lists(
    fitted_jax,
    N_rows_model,
    T_max_model, 
    A_obs_padded_model, P_m_obs_padded_model, M_obs_padded_model,
    T_actual_obs_model,
    initial_A_model, initial_P_m_model, initial_M_model,
    has_aphidius_flags_model, has_macro_flags_model,
    release_t_padded_model,
    release_ac_num_model,
    release_m_num_model,
    is_long_experiment_flags_model,
    model_type = 'Full'
    ):

    prior_defs = { # (Mean, SD, low_bound, high_bound) for TruncatedNormal hyper-means
        'r': (1.3, 0.2, 0.4, 2.5), 'K': (7200, 500, 6000, 9000),  #
        'a1': (1.0, 0.2, 0.5, 1.5), 'a2': (0.10, 0.1, 0.05, 0.4),   
        'b1': (0.80, 0.05, 0.70, 0.90),   'b2': (0.3, 0.1, 0.1, 0.5),  
        'd0': (0.15, 0.05, 0.05, 0.5), 'd1_m': (0.1, 0.05, 0.01, 0.4), 
        'd1_a': (0.2, 0.2, 0.1, 0.5), 
        'd2': (0.35, 0.1, 0.1, 0.7),
        'b_alt': (1.0, 0.3, 0.5, 2.5),
        'refuge_a': (0.3, 0.25, 0.01, 1.0),
        'refuge_m': (0.3, 0.25, 0.01, 1.0),
        'alt_base': (5, 3, 3, 10), 
        'decay_rate_alt': (0.2, 0.1, 0.05, 0.6),
        'Em': (0.87, 0.05, 0.6, 1.0),
        'can_param': (10.0, 1.0, 5, 30.0)
    }
    param_names = list(prior_defs.keys())
    mu_params = {}
    sigma_params = {}
    row_level_params_dict = {}

    # Default sigma prior scale
    default_sigma_scale = 0.1 # General expectation of moderate consistency

    expected_cvs = { # Coefficient of Variation (SD/mean) you expect for inter-row variability
        'r': 0.5, 'K': 0.05, 'a1': 0.3, 'a2': 0.5, 'b1': 0.3, 'b2': 0.3,
        'd0': 0.3, 'd1_m': 0.3, 'd1_a': 0.3, 'd2': 0.3, 'b_alt': 0.5,
        'refuge_a': 0.5, 'refuge_m': 0.5, 'alt_base': 0.5, 'decay_rate_alt': 0.5, 
        'Em': 0.05, 'can_param': 0.5
    }

    param_names_to_sample = param_names 
    if model_type == "Pooling": 
        varying_params = []
    elif model_type == "Full":
        varying_params = param_names_to_sample

    for name in param_names_to_sample: 
        mean, sd, low, high = prior_defs[name]
        sigma_prior_scale = mean * expected_cvs.get(name, 0.3) 
        sigma_prior_scale = max(sigma_prior_scale, 0.01)

        mu_params[name] = numpyro.sample(f"mu_{name}", dist.TruncatedNormal(loc=mean, scale=sd, low=low, high=high))
        if name in varying_params:
            sigma_params[name] = numpyro.sample(f"sigma_{name}", dist.HalfNormal(scale=sigma_prior_scale))
        else:
            sigma_params[name] = numpyro.deterministic(f"sigma_{name}", 0.0)

    with numpyro.plate("rows_plate", N_rows_model):
        for name in param_names_to_sample: 
            mean_val, sd_val, low_b, high_b = prior_defs[name]
            z_param = numpyro.sample(f"z_{name}", dist.Normal(0, 1))
            val = mu_params[name] + z_param * sigma_params[name]

            if low_b is not None and high_b is not None:
                val = jnp.clip(val, low_b * 0.8, high_b * 1.2) 
                val = jnp.clip(val, low_b, high_b)             
            elif low_b is not None:
                val = jnp.maximum(val, low_b * 0.8)
                val = jnp.maximum(val, 1e-5 if low_b == 0 else low_b) 
            row_level_params_dict[name] = numpyro.deterministic(name, val)

        N_0_true = numpyro.sample(
            "N_0_true",
            dist.LogNormal(
                loc=jnp.log(initial_A_model + 1),
                scale=1.0  
            )
        )
        
        P_m_0_true = numpyro.sample(
            "P_m_0_true",
            dist.LogNormal(
                loc=jnp.log(initial_P_m_model + 1),
                scale=1.0
            )
        )
        
        M_0_true = numpyro.sample(
            "M_0_true",
            dist.LogNormal(
                loc=jnp.log(initial_M_model + 1),
                scale=1.0
            )
        )
    initial_values_for_vmap_tuple = (N_0_true, P_m_0_true, M_0_true)

    sigma_proc_N = numpyro.sample("sigma_proc_N", dist.HalfNormal(scale=0.3))
    sigma_proc_Pm = numpyro.sample("sigma_proc_Pm", dist.HalfNormal(scale=0.3))
    sigma_proc_M = numpyro.sample("sigma_proc_M", dist.HalfNormal(scale=0.3))
    
    with numpyro.plate("rows_plate_noise", N_rows_model):
        with numpyro.plate("time_plate", T_max_model):
            # These will have shape [T_max_model, N_rows_model]
            eps_N_transposed = numpyro.sample("eps_N_raw", dist.Normal(0, sigma_proc_N))
            eps_Pm_transposed = numpyro.sample("eps_Pm_raw", dist.Normal(0, sigma_proc_Pm))
            eps_M_transposed = numpyro.sample("eps_M_raw", dist.Normal(0, sigma_proc_M))
    
    eps_N = numpyro.deterministic("eps_N", jnp.transpose(eps_N_transposed))
    eps_Pm = numpyro.deterministic("eps_Pm", jnp.transpose(eps_Pm_transposed))
    eps_M = numpyro.deterministic("eps_M", jnp.transpose(eps_M_transposed))

    bio_params_for_vmap_tuple = tuple(row_level_params_dict[name] for name in param_names)

    vmapped_simulation_fn = vmap(
        fitted_jax,
        in_axes=(
            tuple(0 for _ in param_names), 
            (0, 0, 0),   
            None,  
            0, 0, 0, 0, 0, 
            0, 0, 0, 
        ),
    )

    A_pred_all, P_m_pred_all, M_pred_all = vmapped_simulation_fn(
        bio_params_for_vmap_tuple,
        initial_values_for_vmap_tuple,
        T_max_model, # This is the static T_max_sim
        has_aphidius_flags_model,
        has_macro_flags_model,
        release_t_padded_model,
        release_ac_num_model,
        release_m_num_model,
        eps_N, eps_Pm, eps_M 
    )

    disp_A = numpyro.sample("disp_A", dist.HalfCauchy(scale=5.0))
    disp_P_m = numpyro.sample("disp_P_m", dist.HalfCauchy(scale=5.0))
    disp_M = numpyro.sample("disp_M", dist.HalfCauchy(scale=5.0))

    time_indices = jnp.arange(T_max_model)[None, :]
    valid_time_mask = time_indices < T_actual_obs_model[:, None]

    with numpyro.handlers.mask(mask=valid_time_mask):
        # Add epsilon to mean to prevent division by zero
        rate_A = disp_A / (A_pred_all + 1e-8) 
        numpyro.sample("A_obs",
                       dist.GammaPoisson(concentration=disp_A, rate=rate_A),
                       obs=A_obs_padded_model)

    # 2. PARASITOIDS
    P_m_mask = valid_time_mask & has_aphidius_flags_model[:, None]
    with numpyro.handlers.mask(mask=P_m_mask):
        rate_Pm = disp_P_m / (P_m_pred_all + 1e-8)
        numpyro.sample("P_m_obs",
                       dist.GammaPoisson(concentration=disp_P_m, rate=rate_Pm),
                       obs=P_m_obs_padded_model)

    # 3. PREDATORS
    M_mask = valid_time_mask & has_macro_flags_model[:, None]
    with numpyro.handlers.mask(mask=M_mask):
        rate_M = disp_M / (M_pred_all + 1e-8)
        numpyro.sample("M_obs",
                       dist.GammaPoisson(concentration=disp_M, rate=rate_M),
                       obs=M_obs_padded_model)

        
def simulate_aphids_given_enemies_raw(
    bio_params_tuple,
    initial_A,
    initial_P_m,
    initial_M,
    T_max_sim,
    P_m_observed_array,  # NEW: Pass full time series of observed P_m
    M_observed_array,    # NEW: Pass full time series of observed M
    process_noise_A_array
):
    # Extract only aphid-relevant parameters
    r_val, K_val, a1_val, a2_val, b1_val, _, d0_val, _, _, _, \
    _, refuge_a_param, refuge_m_param, _, _, _, can_param = bio_params_tuple
    
    A_predictions = []
    A_curr = initial_A
    P_m_curr = initial_P_m
    M_curr = initial_M
    
    for t_idx in range(T_max_sim - 1):
        # Use OBSERVED enemy values instead of predicting them
        P_m_curr = P_m_observed_array[t_idx]
        M_curr = M_observed_array[t_idx]
        
        # Assume P_a proportional to P_m (or use observed if available)
        P_a_curr = P_m_curr * 0.05  # Rough approximation
        
        # Refuge calculation
        macro_refuge_term = refuge_m_param * M_curr
        effective_c = 5.0 / (1.0 + refuge_a_param * P_a_curr + macro_refuge_term + 1e-6)
        refuge_proportion = jnp.minimum(1.0, effective_c / (A_curr + 1e-6))
        available_prey = A_curr * (1.0 - refuge_proportion)
        
        # Predation with OBSERVED M
        predation_rate_m = a2_val * available_prey * 50.0 / (50.0 + available_prey + 1e-6)
        predation = jnp.minimum(available_prey, predation_rate_m * M_curr)
        
        # Parasitism with OBSERVED P
        mean_encounters = a1_val * P_a_curr
        escape_probability = jnp.exp(-mean_encounters)
        parasitism = available_prey * (1.0 - escape_probability)
        
        # Update aphids
        survivors = jnp.maximum(0.0, A_curr - parasitism - predation)
        growth = r_val * survivors * jnp.log(K_val / (A_curr + 1e-6) + 1e-6)
        mortality = d0_val * survivors
        
        A_next = jnp.maximum(0.1, survivors + growth - mortality)
        A_next = A_next * process_noise_A_array[t_idx]
        
        A_predictions.append(A_next)
        A_curr = A_next
    
    return jnp.array(A_predictions)