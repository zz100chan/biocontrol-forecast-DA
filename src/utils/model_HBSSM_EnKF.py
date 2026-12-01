import numpy as np
import jax.numpy as jnp
import numpy as np # Still needed for data prep



def params_draw(samples_dict, num_member):
    num_total_posterior_samples = samples_dict['mu_r'].shape[0]
    pred_indices = np.random.choice(
                                    num_total_posterior_samples,
                                    min(num_member, num_total_posterior_samples),
                                    replace=False
                                )
    param_names = [
        'mu_r', 'mu_K', 'mu_a1',  'mu_b1', 'mu_d1_a', 'mu_Em',
        'mu_d1_m', 'mu_a2', 'mu_b2', 'mu_d2', 'mu_b_alt', 
        'mu_refuge_a', 'mu_refuge_m', 'mu_alt_base', 'mu_decay_rate_alt',  'mu_can_param',    
    ]

    return [{k: samples_dict[k][i] for k in param_names} for i in pred_indices]

def members_init(num_member, obs_A, obs_Pm, obs_M, has_aphidius_f, params_list):
    """
    Initialise member state arrays from obs at the assimilation start week.
    Returns 1-D arrays of length N and (N, 3) history arrays.
    """
    cv = 0.5
    A_members  = np.maximum(0.1, np.random.lognormal(np.log(obs_A  + 0.1), cv,     num_member))
    Pm_members = np.maximum(0.1, np.random.lognormal(np.log(obs_Pm + 0.1), cv,     num_member))
    M_members  = np.maximum(0.1, np.random.lognormal(np.log(obs_M  + 0.1), cv,     num_member))

    par_hist_members  = np.zeros((num_member, 3))
    mum_hist_members  = np.zeros((num_member, 3))
    surv_hist_members = np.zeros((num_member, 3))
    Pa_members        = np.zeros(num_member)

    for i in range(num_member):
        p      = params_list[i]
        Em_eff = p['mu_Em']  * has_aphidius_f
        d1m    = p['mu_d1_m'] * has_aphidius_f
        d1a    = p['mu_d1_a'] * has_aphidius_f
        new_mm_ss        = (d1m * Pm_members[i]) / max(1 - Em_eff, 1e-6)
        Pa_ss   = Em_eff * new_mm_ss / max(d1a, 1e-6)
        Pa_members[i] = max(0.1, np.random.lognormal(np.log(Pa_ss + 0.1), 0.5))   # real spread on the unknown
        mum_hist_members[i, 0] = max(0.0, np.random.lognormal(np.log(new_mm_ss + 0.1), 0.5))

    return A_members, Pa_members, Pm_members, M_members, par_hist_members, mum_hist_members, surv_hist_members


def EnKF_update(state_array, state_hist_array, obs_A, obs_Pm, obs_M, Q_array, R_array):
    
    A, Pa, Pm, M = state_array.T
    mum0 = state_hist_array[:, 1, 0] 
    N = len(A)
    # 1. Stack members into an ensemble matrix
    X = np.log1p(np.column_stack([A, Pa, Pm, M, mum0]))      # (N,5) — all log, one place
    X = X + np.random.normal(0, np.sqrt(Q_array), size=(N, 5)) # process noise Q, in log

    # 2. Anomalies = deviation of each member from the ensemble mean.
    Xanom = X - X.mean(axis=0)                          # (N,5)

    # 3. Sample covariance ACROSS members
    cov = (Xanom.T @ Xanom) / (N - 1)                     # (5,5)

    
    # 4. Observation operator: we measure A, Pm, M — not Pa, not mum0.
    obs_idx = [0, 2, 3]
    H = np.zeros((3, 5)); H[[0, 1, 2], obs_idx] = 1     # picks the observed columns
    R = np.diag(R_array)                        # how much we distrust each measurement

    # 5. Innovation covariance 
    S = H @ cov @ H.T + R                                 # (3,3)

    # 6. Kalman gain
    K = cov @ H.T @ np.linalg.inv(S)                      # (5,3)

    # 7. Perturbed-observation update, per member.
    obs = np.log1p(np.array([obs_A, obs_Pm, obs_M]))
    eps = np.random.normal(0, np.sqrt(R_array), size=(N, 3))
    innov = (obs + eps) - X[:, obs_idx]                 # (N,3)
    X_new = X + innov @ K.T                             # (N,5): nudge every member

    # 8. Split back to per-state arrays for the next predict step.
    out = np.expm1(X_new)                                    # back to normal, one place
    out[:, [0,1,2,3]] = np.maximum(0.1, out[:, [0,1,2,3]])   # A,Pa,Pm,M floor like the model
    out[:, 4]         = np.maximum(0.0, out[:, 4])            # mum0 ≥ 0
    return out[:,0], out[:,1], out[:,2], out[:,3], out[:,4]  # A,Pa,Pm,M,mum0 (NORMAL)


def EnKF_model( 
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
    num_member
    ):
    
    has_aphidius_f = has_aphidius_flag.astype(jnp.float32)
    has_macro_f = has_macro_flag.astype(jnp.float32)

    assimilation_window = np.min([3, start_t])        

    t_init = max(0, start_t - assimilation_window)
    obs_start_A  = float(experiment.A_obs_padded [row_idx, t_init])
    obs_start_Pm = float(experiment.P_m_obs_padded[row_idx, t_init])
    obs_start_M  = float(experiment.M_obs_padded  [row_idx, t_init])

    params_list = params_draw(samples_dict, num_member)
    members = members_init(num_member, obs_start_A, obs_start_Pm, obs_start_M, has_aphidius_f, params_list)
    Q_array = np.array([0.05, 0.05, 0.05, 0.05, 0.05])  # Process noise for A, Pa, Pm, M
    R_array = np.array([0.1, 0.1, 0.5])  # Observation noise for A, Pm, M

    A_member_list, Pa_member_list, Pm_member_list, M_member_list = [], [], [], []
    for t_idx in range(-assimilation_window, 0):
        if start_t + t_idx < 0:
            continue  # Skip if we don't have enough history for this time step

        has_obs = (start_t+ t_idx + 1) < int(experiment.T_actual_obs_jnp[row_idx])
        obs_A_t  = experiment.A_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0
        obs_Pm_t = experiment.P_m_obs_padded[row_idx, start_t + t_idx + 1] if has_obs else 0.0
        obs_M_t  = experiment.M_obs_padded[row_idx, start_t + t_idx + 1]   if has_obs else 0.0

        state_array = np.zeros((num_member, 4))  # A, Pa, Pm, M
        state_hist_array = np.zeros((num_member, 3, 3))  # par, mum, surv
        
        for member_idx in range(num_member):
            bio_carry = (
                        members[0][member_idx], members[1][member_idx], members[2][member_idx], members[3][member_idx],
                        members[4][member_idx], members[5][member_idx], members[6][member_idx],
                        tuple(params_list[member_idx].values()),
                        has_aphidius_f, has_macro_f,
                        release_t_array, release_ac_val, release_m_val,
                        eps_N, eps_Pm, eps_M,
                        )
            
            A_i, Pa_i, Pm_i, M_i, par_i, mum_i, surv_i  =  full_process_model(bio_carry, start_t + t_idx)
            state_array[member_idx] = np.array([A_i, Pa_i, Pm_i, M_i])
            state_hist_array[member_idx] = np.array([par_i, mum_i, surv_i])

        if has_obs:
            A_a, Pa_a, Pm_a, M_a, mum0_a = EnKF_update(state_array, state_hist_array, obs_A_t, obs_Pm_t, obs_M_t, Q_array, R_array)
        else:
            A_a, Pa_a, Pm_a, M_a = state_array[:,0], state_array[:,1], state_array[:,2], state_array[:,3]

        hist_new = state_hist_array.copy()   # par & surv carried unchanged
        hist_new[:, 1, 0] = mum0_a           # write the corrected active mummy slot back
        members = [A_a, Pa_a, Pm_a, M_a, hist_new[ :, 0, :], hist_new[:, 1, :], hist_new[:, 2, :]]

        A_member_list.append(A_a)
        Pa_member_list.append(Pa_a)
        Pm_member_list.append(Pm_a)
        M_member_list.append(M_a)

        
    # Phase 2
    A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total = [], [], [], []
    for member_idx in range(num_member): 
        A_curr, Pa_curr, Pm_curr, M_curr =  members[0][member_idx], members[1][member_idx], members[2][member_idx], members[3][member_idx]
        parasitism_hist, new_mummies_hist, survivor_hist, bio_params_tuple_eff = members[4][member_idx], members[5][member_idx], members[6][member_idx], tuple(params_list[member_idx].values())
        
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
            ) = full_process_model(bio_carry, start_t + t_idx)
            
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

    return A_predicted_total, Pm_predicted_total, M_predicted_total, Pa_predicted_total, A_member_list, Pm_member_list, M_member_list, Pa_member_list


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
