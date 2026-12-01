import numpy as np
import pandas as pd
import jax.numpy as jnp
import pickle
from src.utils.containers import GreenhouseExperiment, create_from_your_variables, extract_to_your_variables

def data_preprocess(rel_file_path, experiment_init=None, scaling_fn=None, regime=None):

    with open(rel_file_path, 'rb') as f: # Adjust path as needed
        test_df = pickle.load(f)

    data_df = test_df[(test_df.Beneficials.isin(['Macrolophus and Aphidius colemani']))].copy()

    selected_row_ids = sorted(data_df['Row ID'].unique())
    # selected_row_ids = sorted(data_df['Row ID'].unique())[::2][0:8] # Every 10th ID
    
    selected_row_ids = [item for item in sorted(data_df['Row ID'].unique()) if item not in ['TPCH_2025_Aphid_51_13', 'TPCH_2025_Aphid_52_7']]
    data_df = data_df[data_df['Row ID'].isin(selected_row_ids)].copy()

    # TPCH17 and TPCH18 has diffferent sampling than 2024 greenlab
    # 2024  greenlab counted 14 leaves per stem, while TPCH17 and TPCH18 counted 3 leaves per stem
    scale_cols = ['Aphid_per_stem', 'Aphidius_C_per_stem', 'Macro_per_stem']
    mask_scale = data_df['Trial'].isin(['TPCH_2025_Aphid', 'TPCH_2026_Aphid'])

    if scaling_fn is not None:
        print('working')
        for week, group_idx in data_df.groupby('Week').groups.items():
            print('week: ', week)
            data_df.loc[group_idx, scale_cols] *= scaling_fn(week)
    else:
        data_df.loc[mask_scale, scale_cols] = data_df.loc[mask_scale, scale_cols] 
        print('didnt have scaling func')
    aphid_threshold = 0
    first_appearances = data_df.groupby('Row ID').apply(
    lambda x: x[x['Aphid_per_stem'] >= aphid_threshold]['Week'].min()
    if (x['Aphid_per_stem'] >= aphid_threshold).any() else 0 # Keep all if no aphids or threshold not met from week 0
)

    mask_appear = pd.Series(True, index=data_df.index)
    for row_id_val, first_week_val in first_appearances.items():
        if first_week_val > data_df[data_df['Row ID'] == row_id_val]['Week'].min(): # Only if first_week is not the absolute start
            row_early_weeks = (data_df['Row ID'] == row_id_val) & (data_df['Week'] < first_week_val)
            mask_appear = mask_appear & ~row_early_weeks 
        
    data_df = data_df[mask_appear].copy()

    # Re-filter based on selected_row_ids after first appearance filter might have changed things
    data_df = data_df[data_df['Row ID'].isin(selected_row_ids)].copy()
    #short_rows = ['T01-24_1.1', 'T01-24_1.2', 'T01-24_2.1','T01-24_3.2', 'T01-24_4.1',  'T01-24_5.2', 'T01-24_6.1', 'T01-24_7.1', 'T01-24_7.2']
    long_rows = ['T01-24_2.2','T01-24_3.1', 'T01-24_4.2','T01-24_5.1', 'T01-24_6.2',]
    comp51_rows = ['TPCH_2025_Aphid_51_3', 'TPCH_2025_Aphid_51_5','TPCH_2025_Aphid_51_7', 'TPCH_2025_Aphid_51_13','TPCH_2025_Aphid_51_15', 'TPCH_2025_Aphid_51_27', 'TPCH_2025_Aphid_51_28',]
    comp52_rows = [ 'TPCH_2025_Aphid_52_15','TPCH_2025_Aphid_52_16', 'TPCH_2025_Aphid_52_25','TPCH_2025_Aphid_52_28', 'TPCH_2025_Aphid_52_3','TPCH_2025_Aphid_52_4', 'TPCH_2025_Aphid_52_7','TPCH_2025_Aphid_52_8']

    if regime == 'ditrophic':
        data_df = data_df[data_df['Comp ID'].isin(['TPCH_2026_Aphid_52'])].copy()
    elif regime == 'escape':
        data_df = data_df[data_df['Comp ID'].isin(['TPCH_2026_Aphid_51'])].copy()



    yA_obs_list_prep, yP_obs_list_prep, yM_obs_list_prep  = [], [], []
    T_actual_obs_list_prep = []
    has_macro_flags_list_prep, has_aphidius_flags_list_prep = [], []
    initial_A_list_prep, initial_P_list_prep, initial_M_list_prep = [], [], []
    is_long_flags_list, is_validation_flags_list = [], []
    release_ac_list_prep, release_m_list_prep = [], []
    rows_for_model = []

    print(data_df['Row ID'].unique())
    for row_unique_id in sorted(data_df['Row ID'].unique()):

        release_ac_num = 1/6
        release_m_num = 0
        data_row_df = data_df[data_df['Row ID'] == row_unique_id].copy().reset_index(drop=True)


        if len(data_row_df) >= 2 and data_row_df['Aphid_per_stem'].max() >= 10: # Min length 3, min max aphids 10  #
            rows_for_model.append(row_unique_id)
        
            A_series = data_row_df['Aphid_per_stem'].values.astype(np.float32)
            P_series = data_row_df['Aphidius_C_per_stem'].values.astype(np.float32)
            M_series = data_row_df['Macro_per_stem'].values.astype(np.float32)

            if row_unique_id in long_rows:  # trim long rows to first 5 weeks
                A_series = A_series[:5]
                P_series = P_series[:5]
                M_series = M_series[:5]

            yA_obs_list_prep.append(A_series)
            yP_obs_list_prep.append(P_series)
            yM_obs_list_prep.append(M_series)
            T_actual_obs_list_prep.append(len(A_series))

            initial_A_list_prep.append(A_series[0])
            initial_P_list_prep.append(P_series[0])
            initial_M_list_prep.append(M_series[0])

            if data_row_df['Trial'][0] == 'TPCH_2026_Aphid':
                has_macro_flags_list_prep.append(False)
            else:
                has_macro_flags_list_prep.append(np.any(M_series > 0.01)) # Check if any significant presence

            has_aphidius_flags_list_prep.append(True)#(np.any(P_series > 0.01))

            if 'Comp ID' in data_row_df.columns:
                if data_row_df['Comp ID'].iloc[0] == 'TPCH_2025_Aphid_51' or data_row_df['Comp ID'].iloc[0] == 'TPCH_2026_Aphid_51':
                    release_ac_num = 0.25
                    release_m_num = 1
                if data_row_df['Comp ID'].iloc[0] == 'TPCH_2025_Aphid_52' or data_row_df['Comp ID'].iloc[0] == 'TPCH_2026_Aphid_52':
                    release_ac_num = 0.5
                    release_m_num = 1
                    
            release_ac_list_prep.append(release_ac_num) # Placeholder, adjust as needed
            release_m_list_prep.append(release_m_num) # Placeholder, adjust as needed

            if row_unique_id in long_rows:
                is_long_flags_list.append(1.0)
            elif row_unique_id in comp51_rows:
                is_long_flags_list.append(2.0)
            elif row_unique_id in comp52_rows:
                is_long_flags_list.append(3.0)
            else:
                is_long_flags_list.append(0.0)

            if row_unique_id.split('_')[0] in ['TPCH','TPCH17', 'TPCH18']:
                is_validation_flags_list.append(1.0)
            else:
                is_validation_flags_list.append(0.0)

            
    is_validation_flags_model_jnp = jnp.array(is_validation_flags_list)
    is_long_experiment_flags_jnp = jnp.array(is_long_flags_list)
            
    if not rows_for_model:
        raise ValueError("No rows met the criteria for the model. Check data filters.")

    N_rows_actual = len(rows_for_model)
    T_max_actual = max(T_actual_obs_list_prep) if T_actual_obs_list_prep else 0
    if T_max_actual == 0:
        raise ValueError("T_max is 0, no observation data found.")

    if experiment_init is None:
        experiment = GreenhouseExperiment()
    else:
        experiment = experiment_init
    experiment.data_df = data_df
    experiment.trial = data_df.Trial.unique()[0]
    experiment.yA_obs_list_prep = yA_obs_list_prep
    experiment.yP_obs_list_prep = yP_obs_list_prep
    experiment.yM_obs_list_prep = yM_obs_list_prep
    experiment.T_actual_obs_list_prep = T_actual_obs_list_prep
    experiment.has_macro_flags_list_prep = has_macro_flags_list_prep
    experiment.has_aphidius_flags_list_prep = has_aphidius_flags_list_prep
    experiment.initial_A_list_prep = initial_A_list_prep
    experiment.initial_P_list_prep = initial_P_list_prep
    experiment.initial_M_list_prep = initial_M_list_prep
    experiment.is_long_flags_list = is_long_flags_list
    experiment.is_validation_flags_list = is_validation_flags_list
    experiment.rows_for_model = rows_for_model
    experiment.N_rows_actual = N_rows_actual
    experiment.T_max_actual = T_max_actual
    experiment.is_long_experiment_flags_jnp = is_long_experiment_flags_jnp
    experiment.is_validation_flags_model_jnp = is_validation_flags_model_jnp
    experiment.release_ac_num = release_ac_num
    experiment.release_m_num = release_m_num
    experiment.release_ac_num_jnp = release_ac_list_prep
    experiment.release_m_num_jnp = release_m_list_prep

    return experiment

