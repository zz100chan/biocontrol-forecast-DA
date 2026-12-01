import numpy as np
import jax.numpy as jnp


def params_draw(samples_dict, num_particle):
    num_total_posterior_samples = samples_dict['mu_r'].shape[0]
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_particle, num_total_posterior_samples),
                                    replace=False
                                )
    param_names = [
        'mu_r', 'mu_K', 'mu_a1',  'mu_b1', 'mu_d1_a', 'mu_Em',
        'mu_d1_m', 'mu_a2', 'mu_b2', 'mu_d2', 'mu_b_alt', 
        'mu_refuge_a', 'mu_refuge_m', 'mu_alt_base', 'mu_decay_rate_alt',  'mu_can_param',    
    ]

    return [{k: samples_dict[k][i] for k in param_names} for i in pred_indices]

def particles_init(num_particle, obs_A, obs_Pm, obs_M, has_aphidius_f, params_list):
    """
    Initialise particle state arrays from obs at the assimilation start week.
    Returns 1-D arrays of length N and (N, 3) history arrays.
    """
    cv = 0.5
    A_particles  = np.maximum(0.1, np.random.lognormal(np.log(obs_A  + 0.01), cv,     num_particle))
    Pm_particles = np.maximum(0.1, np.random.lognormal(np.log(obs_Pm + 0.01), cv,     num_particle))
    M_particles  = np.maximum(0.1, np.random.lognormal(np.log(obs_M  + 0.01), cv,     num_particle))

    par_hist_particles  = np.zeros((num_particle, 3))
    mum_hist_particles  = np.zeros((num_particle, 3))
    surv_hist_particles = np.zeros((num_particle, 3))
    Pa_particles        = np.zeros(num_particle)

    for i in range(num_particle):
        p      = params_list[i]
        Em_eff = p['mu_Em']  * has_aphidius_f
        d1m    = p['mu_d1_m'] * has_aphidius_f
        d1a    = p['mu_d1_a'] * has_aphidius_f
        new_mm_ss        = (d1m * Pm_particles[i]) / max(1 - Em_eff, 1e-6)
        Pa_ss   = Em_eff * new_mm_ss / max(d1a, 1e-6)
        Pa_particles[i] = max(0.1, np.random.lognormal(np.log(Pa_ss + 0.1), 0.5))   # real spread on the unknown
        mum_hist_particles[i, 0] = max(0.0, np.random.lognormal(np.log(new_mm_ss + 0.1), 0.5))

    return A_particles, Pa_particles, Pm_particles, M_particles, par_hist_particles, mum_hist_particles, surv_hist_particles

def compute_weight(out_A, out_Pm, out_M,
                   obs_A, obs_Pm, obs_M,
                   has_aphidius_f, has_macro_f,
                   disp_A=10, disp_Pm=0.2, disp_M=1.0):
    """GammaPoisson (NegBin) log-likelihood summed over observed species."""
    from scipy.stats import nbinom

    def nb_logpmf(obs, mu, disp):
        mu  = max(float(mu), 0.1)
        obs = max(int(round(float(obs))), 0)
        p   = disp / (disp + mu)
        return nbinom.logpmf(obs, disp, p)

    lw, logpmf_A, logpmf_Pm, logpmf_M = 0, 0, 0, 0
    w_A = 1.0
    w_Pm = 1.0
    w_M = 1.0

    logpmf_A = nb_logpmf(obs_A, out_A, disp_A)
    lw += w_A* logpmf_A

    if has_aphidius_f > 0.5:
        logpmf_Pm = nb_logpmf(obs_Pm, out_Pm, disp_Pm)
        lw += w_Pm* logpmf_Pm
    if has_macro_f > 0.5:
        logpmf_M = nb_logpmf(obs_M, out_M, disp_M)
        lw += w_M* logpmf_M

    return float(lw)

def normalize_weight(log_weight):
    # The Log-Sum-Exp Trick (Critical Step)In practice, raw log-likelihood values from a negative binomial distribution are often highly negative numbers (e.g., -300, -500).
    # If you pass these directly into math.exp(), you will get 0.0 due to floating-point underflow, resulting in a ZeroDivisionError.

    max_weight = np.max(log_weight)
    lin_weight = np.exp(log_weight-max_weight)
    sum_weight = np.sum(lin_weight)

    return lin_weight / sum_weight

def PF_model( 
    experiment,
    row_idx,
    start_t,
    samples_dict,
    initial_values_tuple,
    T_max_sim, # Max simulation time = prediction horizon
    has_aphidius_flag,
    has_macro_flag,
    release_t_array,
    release_ac_val,
    release_m_val,
    eps_N, eps_Pm, eps_M,
    ):
    
    has_aphidius_f = has_aphidius_flag.astype(jnp.float32)
    has_macro_f = has_macro_flag.astype(jnp.float32)

    assimilation_window = np.min([3, start_t])        

    t_init = max(0, start_t - assimilation_window)
    obs_start_A  = float(experiment.A_obs_padded [row_idx, t_init])
    obs_start_Pm = float(experiment.P_m_obs_padded[row_idx, t_init])
    obs_start_M  = float(experiment.M_obs_padded  [row_idx, t_init])

    num_particle = 100
    params_list = params_draw(samples_dict, num_particle)
    A_particles, Pa_particles, Pm_particles, M_particles, parasitism_hist_particles, mummies_hist_particles, survivor_hist_particles = particles_init(num_particle, obs_start_A, obs_start_Pm, obs_start_M, has_aphidius_f, params_list)

    # Phase 1
    A_particle_list, Pm_particle_list, M_particle_list, Pa_particle_list = [], [], [], []
    idx = np.arange(num_particle)
    log_weights = np.zeros(num_particle)

    for t_idx in  range(-assimilation_window, 0):
        if start_t + t_idx < 0:
            continue  # Skip if we don't have enough history for this time step

        has_obs = (start_t+ t_idx + 1) < experiment.T_max_actual
        obs_A_t  = experiment.A_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0
        obs_Pm_t = experiment.P_m_obs_padded[row_idx, start_t + t_idx + 1] if has_obs else 0.0
        obs_M_t  = experiment.M_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0

        particle_output_list = []
        
        for particle_idx in range(num_particle):
            eps_N_i  = np.random.normal(0, 0.5, T_max_sim)   # sigma_*_Q tuned, not from posterior
            eps_Pm_i = np.random.normal(0, 0.5, T_max_sim)
            eps_M_i  = np.random.normal(0, 0.5, T_max_sim)
            bio_carry = (
                        A_particles[particle_idx], Pa_particles[particle_idx], Pm_particles[particle_idx], M_particles[particle_idx],
                        parasitism_hist_particles[particle_idx], mummies_hist_particles[particle_idx], survivor_hist_particles[particle_idx],
                        tuple(params_list[particle_idx].values()),
                        has_aphidius_f, has_macro_f,
                        release_t_array, release_ac_val, release_m_val,
                        eps_N_i, eps_Pm_i, eps_M_i,
                        )
            particle_output =  full_process_model(bio_carry, t_idx)
            log_weights[particle_idx] += compute_weight(float(particle_output[0]), float(particle_output[2]), float(particle_output[3]),
                                                                obs_A_t, obs_Pm_t, obs_M_t,
                                                                has_aphidius_f, has_macro_f,)

            particle_output_list.append(particle_output)

        # Normalize weights
        normalized_weights = normalize_weight(log_weights)


        # if only half of the particle is effective, start resampling
        N_eff = 1/np.sum(np.square(normalized_weights))
        if N_eff < num_particle*0.5:
            idx = np.random.choice(num_particle, size=num_particle, p=normalized_weights)
            normalized_weights = np.full(num_particle, 1.0 / num_particle)
            log_weights = np.zeros(num_particle)  # reset weight since it is resample
        else:
            idx = np.arange(num_particle)  # dont reset weight and carry on the divergence until resample

        for i, src in enumerate(idx):
            out = particle_output_list[src]
            A_particles[i]        = out[0]
            Pa_particles[i]       = out[1]
            Pm_particles[i]       = out[2]
            M_particles[i]        = out[3]
            parasitism_hist_particles[i] = out[4]
            mummies_hist_particles[i] = out[5]
            survivor_hist_particles[i]= out[6]

        A_particle_list.append(A_particles)
        Pm_particle_list.append(Pm_particles)
        M_particle_list.append(M_particles)
        Pa_particle_list.append(Pa_particles)
        
    # Phase 2
    A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total = [], [], [], []
    for particle_idx in range(num_particle): 
        A_curr, Pa_curr, Pm_curr, M_curr =  A_particles[particle_idx], Pa_particles[particle_idx], Pm_particles[particle_idx], M_particles[particle_idx]
        parasitism_hist, new_mummies_hist, survivor_hist, bio_params_tuple_eff = parasitism_hist_particles[particle_idx], mummies_hist_particles[particle_idx], survivor_hist_particles[particle_idx], tuple(params_list[particle_idx].values())
        
        A_predicted_steps,  Pm_predicted_steps,  M_predicted_steps, Pa_predicted_steps  = [A_curr],   [Pm_curr],   [M_curr], [Pa_curr]

        for t_idx in range(T_max_sim - 1):
            bio_carry = (
                A_curr, Pa_curr, Pm_curr, M_curr,
                parasitism_hist, new_mummies_hist, survivor_hist,
                bio_params_tuple_eff,
                has_aphidius_f, has_macro_f,
                release_t_array, release_ac_val, release_m_val,
                eps_N, eps_Pm, eps_M,
            )

            (A_pred, Pa_pred, Pm_pred, M_pred,
            next_parasitism_hist, next_new_mummies_hist, next_survivor_hist
            ) = full_process_model(bio_carry, start_t +  t_idx)
            
            A_predicted_steps.append(A_pred)
            Pm_predicted_steps.append(Pm_pred)
            M_predicted_steps.append(M_pred)
            Pa_predicted_steps.append(Pa_pred)

            A_curr   = A_pred
            Pa_curr = Pa_pred
            Pm_curr = Pm_pred
            M_curr   = M_pred
            parasitism_hist  = next_parasitism_hist
            new_mummies_hist = next_new_mummies_hist
            survivor_hist    = next_survivor_hist

        A_predicted_total.append(A_predicted_steps)
        Pm_predicted_total.append(Pm_predicted_steps)
        M_predicted_total.append(M_predicted_steps)
        Pa_predicted_total.append(Pa_predicted_steps)

    return A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total, A_particle_list, Pm_particle_list, M_particle_list, Pa_particle_list

def Auxiliary_PF_model( 
    experiment,
    row_idx,
    start_t,
    samples_dict,
    initial_values_tuple,
    T_max_sim, # Max simulation time = prediction horizon
    has_aphidius_flag,
    has_macro_flag,
    release_t_array,
    release_ac_val,
    release_m_val,
    eps_N, eps_Pm, eps_M,
    ):
    
    has_aphidius_f = has_aphidius_flag.astype(jnp.float32)
    has_macro_f = has_macro_flag.astype(jnp.float32)

    assimilation_window = np.min([3, start_t])        

    t_init = max(0, start_t - assimilation_window)
    obs_start_A  = float(experiment.A_obs_padded [row_idx, t_init])
    obs_start_Pm = float(experiment.P_m_obs_padded[row_idx, t_init])
    obs_start_M  = float(experiment.M_obs_padded  [row_idx, t_init])

    num_particle = 100
    params_list = params_draw(samples_dict, num_particle)
    A_particles, Pa_particles, Pm_particles, M_particles, parasitism_hist_particles, mummies_hist_particles, survivor_hist_particles = particles_init(num_particle, obs_start_A, obs_start_Pm, obs_start_M, has_aphidius_f, params_list)

    # Phase 1
    A_particle_list, Pm_particle_list, M_particle_list, Pa_particle_list = [], [], [], []
    log_weights_p1 = np.zeros(num_particle)
    log_weights_p2 = np.zeros(num_particle)

    for t_idx in  range(-assimilation_window, 0):
        if start_t + t_idx < 0:
            continue  # Skip if we don't have enough history for this time step

        has_obs = (start_t+ t_idx + 1) < int(experiment.T_actual_obs_jnp[row_idx])
        obs_A_t  = experiment.A_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0
        obs_Pm_t = experiment.P_m_obs_padded[row_idx, start_t + t_idx + 1] if has_obs else 0.0
        obs_M_t  = experiment.M_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0

        particle_output_list = []
        
        # Pass 1
        for particle_idx in range(num_particle):
            bio_carry = (
                        A_particles[particle_idx], Pa_particles[particle_idx], Pm_particles[particle_idx], M_particles[particle_idx],
                        parasitism_hist_particles[particle_idx], mummies_hist_particles[particle_idx], survivor_hist_particles[particle_idx],
                        tuple(params_list[particle_idx].values()),
                        has_aphidius_f, has_macro_f,
                        release_t_array, release_ac_val, release_m_val,
                        eps_N, eps_Pm, eps_M,
                        )
            particle_output =  full_process_model(bio_carry, start_t + t_idx)
            log_weights_p1[particle_idx] = compute_weight(float(particle_output[0]), float(particle_output[2]), float(particle_output[3]),
                                                                obs_A_t, obs_Pm_t, obs_M_t,
                                                                has_aphidius_f, has_macro_f,)

            particle_output_list.append(particle_output)

        # Normalize weights
        normalized_weights = normalize_weight(log_weights_p1)
        if has_obs:
            ancestors = np.random.choice(num_particle, num_particle, p=normalized_weights)
        else:
            ancestors = np.arange(num_particle)

        # Pass 2
        out_A    = np.empty(num_particle)
        out_Pa   = np.empty(num_particle)
        out_Pm   = np.empty(num_particle)
        out_M    = np.empty(num_particle)
        out_parasitism_hist = np.empty((num_particle, 3))
        out_mummies_hist = np.empty((num_particle, 3))
        out_survivor_hist = np.empty((num_particle, 3))

        for idx, src in enumerate(ancestors):
            eps_N_i  = np.random.normal(0, 0.1, int(experiment.T_max_actual) + T_max_sim + 1)   # sigma_*_Q tuned, not from posterior
            eps_Pm_i = np.random.normal(0, 0.1, int(experiment.T_max_actual) + T_max_sim + 1)
            eps_M_i  = np.random.normal(0, 0.1, int(experiment.T_max_actual) + T_max_sim + 1)
            bio_carry = (
                        A_particles[src], Pa_particles[src], Pm_particles[src], M_particles[src],
                        parasitism_hist_particles[src], mummies_hist_particles[src], survivor_hist_particles[src],
                        tuple(params_list[src].values()),
                        has_aphidius_f, has_macro_f,
                        release_t_array, release_ac_val, release_m_val,
                        eps_N_i, eps_Pm_i, eps_M_i,
                        )
            particle_output =  full_process_model(bio_carry, start_t + t_idx)
            
            out = particle_output
            out_A[idx]        = out[0]
            out_Pa[idx]       = out[1]
            out_Pm[idx]       = out[2]
            out_M[idx]        = out[3]
            out_parasitism_hist[idx] = out[4]
            out_mummies_hist[idx] = out[5]
            out_survivor_hist[idx]= out[6]

            log_weights_p2[idx] = compute_weight(float(out[0]), float(out[2]), float(out[3]),
                                     obs_A_t, obs_Pm_t, obs_M_t,
                                     has_aphidius_f, has_macro_f) - log_weights_p1[src]

        # --- 2nd resample on second-stage weights (exact APF) ---
        if has_obs:
            nw2  = normalize_weight(log_weights_p2)
            idx2 = np.random.choice(num_particle, num_particle, p=nw2)
        else:
            idx2 = np.arange(num_particle)

        A_particles  = out_A[idx2]
        Pa_particles = out_Pa[idx2]
        Pm_particles = out_Pm[idx2]
        M_particles  = out_M[idx2]
        parasitism_hist_particles = out_parasitism_hist[idx2]
        mummies_hist_particles    = out_mummies_hist[idx2]
        survivor_hist_particles   = out_survivor_hist[idx2]

        # injection-wall diagnostic (now load-bearing, not just analysis)
        N_eff = 1.0 / np.sum(np.square(nw2)) if has_obs else float(num_particle)


    # Phase 2
    A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total = [], [], [], []
    for particle_idx in range(num_particle): 
        A_curr, Pa_curr, Pm_curr, M_curr =  A_particles[particle_idx], Pa_particles[particle_idx], Pm_particles[particle_idx], M_particles[particle_idx]
        parasitism_hist, new_mummies_hist, survivor_hist, bio_params_tuple_eff = parasitism_hist_particles[particle_idx], mummies_hist_particles[particle_idx], survivor_hist_particles[particle_idx], tuple(params_list[particle_idx].values())
        
        A_predicted_steps,  Pm_predicted_steps,  M_predicted_steps, Pa_predicted_steps  = [A_curr],   [Pm_curr],   [M_curr], [Pa_curr]

        for t_idx in range(T_max_sim - 1):
            bio_carry = (
                A_curr, Pa_curr, Pm_curr, M_curr,
                parasitism_hist, new_mummies_hist, survivor_hist,
                bio_params_tuple_eff,
                has_aphidius_f, has_macro_f,
                release_t_array, release_ac_val, release_m_val,
                eps_N, eps_Pm, eps_M,
            )

            (A_pred, Pa_pred, Pm_pred, M_pred,
            next_parasitism_hist, next_new_mummies_hist, next_survivor_hist
            ) = full_process_model(bio_carry, t_idx)
            
            A_predicted_steps.append(A_pred)
            Pm_predicted_steps.append(Pm_pred)
            M_predicted_steps.append(M_pred)
            Pa_predicted_steps.append(Pa_pred)

            A_curr   = A_pred
            Pa_curr = Pa_pred
            Pm_curr = Pm_pred
            M_curr   = M_pred
            parasitism_hist  = next_parasitism_hist
            new_mummies_hist = next_new_mummies_hist
            survivor_hist    = next_survivor_hist
        
        A_predicted_total.append(A_predicted_steps)
        Pm_predicted_total.append(Pm_predicted_steps)
        M_predicted_total.append(M_predicted_steps)
        Pa_predicted_total.append(Pa_predicted_steps)

    return A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total, A_particle_list, Pm_particle_list, M_particle_list, Pa_particle_list



# core model to simulate aphid, parasitoid, and predator dynamics based on the HBSSM structure, with parameters that can vary by row and time-varying process noise. This is the function that will be called inside the vectorized model function for training.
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

