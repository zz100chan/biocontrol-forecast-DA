# src/data/containers.py
from dataclasses import dataclass, field
from src.utils.helper import generate_timestamped_filename
from typing import List, Dict, Any, Optional
import numpy as np
import jax.numpy as jnp
import pandas as pd

@dataclass
class GreenhouseExperiment:
    """Container for all greenhouse experiment data using your exact variable names"""

    # === RAW DATA ===
    raw_data: Any = None
    file_path: str = ""
    data_df: pd.DataFrame = None
    trial: str = ""
    year: List = field(default_factory=list)
    location: str = None
    addi_filename: str = None
    download_date: str = None
    download_id: str = None
    model_year: Optional[int] = None
    data_year: Optional[int] = None

    # === PREPROCESSING OUTPUTS (Your exact variable names) ===
    yA_obs_list_prep: List = field(default_factory=list)
    yP_obs_list_prep: List = field(default_factory=list) 
    yM_obs_list_prep: List = field(default_factory=list)
    T_actual_obs_list_prep: List[int] = field(default_factory=list)
    has_macro_flags_list_prep: List[bool] = field(default_factory=list)
    has_aphidius_flags_list_prep: List[bool] = field(default_factory=list)
    initial_A_list_prep: List[float] = field(default_factory=list)
    initial_P_list_prep: List[float] = field(default_factory=list)
    initial_M_list_prep: List[float] = field(default_factory=list)
    is_long_flags_list: List[float] = field(default_factory=list)
    is_validation_flags_list: List[float] = field(default_factory=list)
    rows_for_model: List[str] = field(default_factory=list)
    N_rows_actual: int = 0
    T_max_actual: int = 0
    release_ac_num: float = 0
    release_m_num: float = 0

    # === JAX ARRAYS (Your exact variable names) ===
    is_long_experiment_flags_jnp: jnp.ndarray = None
    is_validation_flags_model_jnp: jnp.ndarray = None
    
    # === PADDED ARRAYS (Computed when needed) ===
    A_obs_padded: jnp.ndarray = None
    P_m_obs_padded: jnp.ndarray = None
    M_obs_padded: jnp.ndarray = None
    T_actual_obs_jnp: jnp.ndarray = None
    initial_A_jnp: jnp.ndarray = None
    initial_P_m_jnp: jnp.ndarray = None
    initial_M_jnp: jnp.ndarray = None
    has_aphidius_flags_jnp: jnp.ndarray = None
    has_macro_flags_jnp: jnp.ndarray = None
    release_t_padded_jnp: jnp.ndarray = None
    release_ac_num_jnp: jnp.ndarray = None
    release_m_num_jnp: jnp.ndarray = None
    
    # === MODEL ARTIFACTS ===
    mcmc_run: Any = None
    samples_dict: Dict = field(default_factory=dict)
    
    # === PREDICTION OUTPUTS (Your exact variable names) ===
    all_row_predictions_A: np.ndarray = None
    all_row_predictions_P: np.ndarray = None
    all_row_predictions_M: np.ndarray = None
    
    fitted_jax: Optional[Any] = None  # Placeholder for JIT-compiled model if needed

    # === CONFIGURATION ===
    config: Dict = field(default_factory=dict)
    scaling_fn: Optional[Any] = None

    def gen_experiment_unique_id(self):
        self.addi_filename, self.download_date, self.download_id = generate_timestamped_filename()
        
    def reset_keep_id(self):
        """Drop all per-condition data; keep only this run's unique id."""
        keep = ('addi_filename', 'download_date', 'download_id')
        preserved = {k: self.__dict__[k] for k in keep if k in self.__dict__}
        self.__dict__.clear()
        self.__dict__.update(preserved)

    def compute_padded_arrays(self):
        """Compute all padded arrays from the prep lists (your exact logic)"""
        if not self.yA_obs_list_prep:
            raise ValueError("No preprocessed data available. Run preprocessing first.")
        
        # Use your exact padding logic
        obs_fill_value = 0.0
        self.A_obs_padded = jnp.array([
            np.pad(s, (0, self.T_max_actual - len(s)), 'constant', constant_values=obs_fill_value) 
            for s in self.yA_obs_list_prep
        ])
        self.P_m_obs_padded = jnp.array([
            np.pad(s, (0, self.T_max_actual - len(s)), 'constant', constant_values=obs_fill_value) 
            for s in self.yP_obs_list_prep
        ])
        self.M_obs_padded = jnp.array([
            np.pad(s, (0, self.T_max_actual - len(s)), 'constant', constant_values=obs_fill_value) 
            for s in self.yM_obs_list_prep
        ])
        
        # Convert lists to JAX arrays
        self.T_actual_obs_jnp = jnp.array(self.T_actual_obs_list_prep, dtype=jnp.int32)
        self.initial_A_jnp = jnp.array(self.initial_A_list_prep, dtype=jnp.float32)
        self.initial_P_m_jnp = jnp.array(self.initial_P_list_prep, dtype=jnp.float32)
        self.initial_M_jnp = jnp.array(self.initial_M_list_prep, dtype=jnp.float32)
        self.has_aphidius_flags_jnp = jnp.array(self.has_aphidius_flags_list_prep, dtype=jnp.bool_)
        self.has_macro_flags_jnp = jnp.array(self.has_macro_flags_list_prep, dtype=jnp.bool_)
        
        # Convert is_long_flags_list to JAX array
        self.is_long_experiment_flags_jnp = jnp.array(self.is_long_flags_list)
        self.is_validation_flags_model_jnp = jnp.array(self.is_validation_flags_list)

        # === ADD THESE TWO LINES TO FIX THE ERROR ===
        self.release_ac_num_jnp = jnp.array(self.release_ac_num_jnp, dtype=jnp.float32)
        self.release_m_num_jnp = jnp.array(self.release_m_num_jnp, dtype=jnp.float32)

        # Compute specific macro release arrays 
        self._compute_release_arrays()

    
    def _compute_release_arrays(self):
        """Compute release arrays for a single Macrolophus release at week 5."""
        temp_release_t_list = []
        release_time = 4  # Trigger at t_idx=4 so surge appears at week 5
        prediction_horizon = 3  
        for r_idx in range(self.N_rows_actual):
            target_len_for_release_array = max(0, self.T_max_actual + prediction_horizon - 1)
            padded_row_release_ts = np.full(target_len_for_release_array, -1, dtype=np.int32)

            if target_len_for_release_array > release_time:
                padded_row_release_ts[0] = release_time  # Store 4, not 5
                
            temp_release_t_list.append(padded_row_release_ts)

        if self.T_max_actual > 1:
            self.release_t_padded_jnp = jnp.array(temp_release_t_list, dtype=jnp.int32)
        else:
            self.release_t_padded_jnp = jnp.empty((self.N_rows_actual, 0), dtype=jnp.int32)
    
    def get_mcmc_args(self):
        """Get all arguments needed for MCMC training (your exact parameter names)"""
        if self.A_obs_padded is None:
            self.compute_padded_arrays()
        
        return {
            'fitted_jax': self.fitted_jax,
            'N_rows_model': self.N_rows_actual,
            'T_max_model': self.T_max_actual,
            'A_obs_padded_model': self.A_obs_padded,
            'P_m_obs_padded_model': self.P_m_obs_padded,
            'M_obs_padded_model': self.M_obs_padded,
            'T_actual_obs_model': self.T_actual_obs_jnp,
            'initial_A_model': self.initial_A_jnp,
            'initial_P_m_model': self.initial_P_m_jnp,
            'initial_M_model': self.initial_M_jnp,
            'has_aphidius_flags_model': self.has_aphidius_flags_jnp,
            'has_macro_flags_model': self.has_macro_flags_jnp,
            'release_t_padded_model': self.release_t_padded_jnp,
            'release_ac_num_model': self.release_ac_num_jnp,
            'release_m_num_model': self.release_m_num_jnp,
            'is_long_experiment_flags_model': self.is_long_experiment_flags_jnp,
            #'is_validation_flags_model': self.is_validation_flags_model_jnp
        }
    
    def store_predictions(self, all_row_predictions_A, all_row_predictions_P, all_row_predictions_M):
        """Store prediction results (your exact variable names)"""
        self.all_row_predictions_A = all_row_predictions_A
        self.all_row_predictions_P = all_row_predictions_P
        self.all_row_predictions_M = all_row_predictions_M
    
    def summary(self):
        """Print a summary of the experiment state"""
        print(f"=== Greenhouse Experiment Summary ===")
        
        print(f"Trial: {self.trial}")
        print(f"File code: {self.download_id}")
        print(f"Download date: {self.download_date}")
        print(f"Rows for model: {self.N_rows_actual}")
        print(f"Rows for model: {self.rows_for_model} ")
        print(f'T_actual_obs_list_prep: {self.T_actual_obs_list_prep}')
        print(f"Max time points: {self.T_max_actual}")
        print(f"Has preprocessed data: {len(self.yA_obs_list_prep) > 0}")
        print(f"Has padded arrays: {self.A_obs_padded is not None}")
        print(f"Has trained model: {self.mcmc_run is not None}")
        print(f"Has predictions: {self.all_row_predictions_A is not None}")
        print(f"release_ac_num: {self.release_ac_num}")
        print(f"release_m_num: {self.release_m_num}")
        print(f"release_t_padded_jnp: {self.release_t_padded_jnp if self.release_t_padded_jnp is not None else None}")
        print(f"release_ac_num_jnp: {self.release_ac_num_jnp if self.release_ac_num_jnp is not None else None}")
        print(f"release_m_num_jnp: {self.release_m_num_jnp if self.release_m_num_jnp is not None else None}")
        print(f"Is long experiment flags: {self.is_long_experiment_flags_jnp if self.is_long_experiment_flags_jnp is not None else None}")
        if self.rows_for_model:
            print(f"Row IDs: {self.rows_for_model}")


# === ADAPTER FUNCTIONS FOR EASY MIGRATION ===

def create_from_your_variables(**your_vars):
    """Create container from your existing variables - copy exact names"""
    experiment = GreenhouseExperiment()
    
    var_mapping = {
        'yA_obs_list_prep': 'yA_obs_list_prep',
        'yP_obs_list_prep': 'yP_obs_list_prep', 
        'yM_obs_list_prep': 'yM_obs_list_prep',
        'T_actual_obs_list_prep': 'T_actual_obs_list_prep',
        'has_macro_flags_list_prep': 'has_macro_flags_list_prep',
        'has_aphidius_flags_list_prep': 'has_aphidius_flags_list_prep',
        'initial_A_list_prep': 'initial_A_list_prep',
        'initial_P_list_prep': 'initial_P_list_prep',
        'initial_M_list_prep': 'initial_M_list_prep',
        'is_long_flags_list': 'is_long_flags_list',
        'is_validation_flags_list': 'is_validation_flags_list',
        'rows_for_model': 'rows_for_model',
        'N_rows_actual': 'N_rows_actual',
        'T_max_actual': 'T_max_actual',
        'is_long_experiment_flags_jnp': 'is_long_experiment_flags_jnp',
        'is_validation_flags_model_jnp': 'is_validation_flags_model_jnp',
        'mcmc_run': 'mcmc_run',
        'samples_dict': 'samples_dict',
        'data_df': 'data_df'
    }
    
    for your_var_name, container_attr in var_mapping.items():
        if your_var_name in your_vars:
            setattr(experiment, container_attr, your_vars[your_var_name])
    
    return experiment

def extract_to_your_variables(experiment):
    """Extract back to your individual variables for compatibility"""
    
    return {
        'yA_obs_list_prep': experiment.yA_obs_list_prep,
        'yP_obs_list_prep': experiment.yP_obs_list_prep,
        'yM_obs_list_prep': experiment.yM_obs_list_prep,
        'T_actual_obs_list_prep': experiment.T_actual_obs_list_prep,
        'has_macro_flags_list_prep': experiment.has_macro_flags_list_prep,
        'has_aphidius_flags_list_prep': experiment.has_aphidius_flags_list_prep,
        'initial_A_list_prep': experiment.initial_A_list_prep,
        'initial_P_list_prep': experiment.initial_P_list_prep,
        'initial_M_list_prep': experiment.initial_M_list_prep,
        'is_long_flags_list': experiment.is_long_flags_list,
        'is_validation_flags_list': experiment.is_validation_flags_list,
        'rows_for_model': experiment.rows_for_model,
        'N_rows_actual': experiment.N_rows_actual,
        'T_max_actual': experiment.T_max_actual,
        'T_actual_obs_list_prep': experiment.T_actual_obs_list_prep,
        'is_long_experiment_flags_jnp': experiment.is_long_experiment_flags_jnp,
        'is_validation_flags_model_jnp': experiment.is_validation_flags_model_jnp,
        'A_obs_padded': experiment.A_obs_padded,
        'P_m_obs_padded': experiment.P_m_obs_padded,
        'M_obs_padded': experiment.M_obs_padded,
        'T_actual_obs_jnp': experiment.T_actual_obs_jnp,
        'initial_A_jnp': experiment.initial_A_jnp,
        'initial_P_m_jnp': experiment.initial_P_m_jnp,
        'initial_M_jnp': experiment.initial_M_jnp,
        'has_aphidius_flags_jnp': experiment.has_aphidius_flags_jnp,
        'has_macro_flags_jnp': experiment.has_macro_flags_jnp,
        'release_ac_num': experiment.release_ac_num,
        'release_m_num': experiment.release_m_num,
        'release_t_padded_jnp': experiment.release_t_padded_jnp,
        'release_ac_num_jnp': experiment.release_ac_num_jnp,
        'release_m_num_jnp': experiment.release_m_num_jnp,
        'mcmc_run': experiment.mcmc_run,
        'samples_dict': experiment.samples_dict,
        'all_row_predictions_A': experiment.all_row_predictions_A,
        'all_row_predictions_P': experiment.all_row_predictions_P,
        'all_row_predictions_M': experiment.all_row_predictions_M
    }
