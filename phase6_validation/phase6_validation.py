import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from lifelines.utils import concordance_index
from sklift.metrics import uplift_auc_score, qini_auc_score

def main():
    print("Starting Phase 6: Validation & Benchmarking")
    data_dir = 'data'
    output_dir = 'phase6_validation'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Data
    X = np.load(os.path.join(data_dir, 'X.npy'), allow_pickle=True).astype(float)
    Y = np.load(os.path.join(data_dir, 'Y.npy'), allow_pickle=True).astype(float)
    E = np.load(os.path.join(data_dir, 'E.npy'), allow_pickle=True).astype(float)
    T = np.load(os.path.join(data_dir, 'T.npy'), allow_pickle=True).astype(float)
    ITEs = np.load(os.path.join(data_dir, 'ITEs.npy'), allow_pickle=True).astype(float)
    
    # Load outcome model for baseline predictions
    outcome_model = joblib.load('models/outcome_model.pkl')
    pred_survival = outcome_model.predict(X)
    
    metrics = {}
    
    # 1. C-Statistic (Concordance Index)
    try:
        c_stat = concordance_index(Y, pred_survival, E)
        metrics['C_Statistic'] = c_stat
        print(f"C-Statistic: {c_stat:.3f}")
    except Exception as e:
        print(f"Error calculating C-Statistic: {e}")
        metrics['C_Statistic'] = np.nan
        
    # 2. AUUC & Qini
    # sklift usually expects binary treatment. We will compare Chemo (T=1) vs Endocrine (T=0)
    # and Combined (T=2) vs Endocrine (T=0) separately.
    
    for t_idx, t_name in zip([1, 2], ['Chemo', 'Combined']):
        mask = (T == 0) | (T == t_idx)
        Y_binary = E[mask]  # For uplift, we typically need a binary outcome, or we can use survival directly
        T_binary = (T[mask] == t_idx).astype(int)
        uplift_preds = ITEs[mask, t_idx - 1]
        
        try:
            # scikit-uplift expects higher predictions to mean higher probability of outcome.
            # If outcome is death (E=1), higher ITE (survival gain) should mean LOWER probability of death.
            # So we invert the uplift predictions for sklift metrics if E is the target.
            # Actually, let's use the standard API:
            auuc = uplift_auc_score(Y_binary, -uplift_preds, T_binary)
            qini = qini_auc_score(Y_binary, -uplift_preds, T_binary)
            
            metrics[f'AUUC_{t_name}_vs_Endocrine'] = auuc
            metrics[f'Qini_{t_name}_vs_Endocrine'] = qini
            
            print(f"AUUC ({t_name} vs Endocrine): {auuc:.3f}")
            print(f"Qini ({t_name} vs Endocrine): {qini:.3f}")
            
        except Exception as e:
            print(f"Error calculating uplift metrics for {t_name}: {e}")
            metrics[f'AUUC_{t_name}_vs_Endocrine'] = np.nan
            metrics[f'Qini_{t_name}_vs_Endocrine'] = np.nan
            
    # Save metrics to CSV
    results_df = pd.DataFrame([metrics])
    results_df.to_csv(os.path.join(output_dir, 'results_summary.csv'), index=False)
    print("Phase 6 complete. Validation metrics saved.")

if __name__ == '__main__':
    main()
