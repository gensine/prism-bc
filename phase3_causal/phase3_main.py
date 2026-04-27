import numpy as np
import pandas as pd
import joblib
import os
from lightgbm import LGBMClassifier, LGBMRegressor
from econml.dml import CausalForestDML

def main():
    print("Starting Phase 3: Causal Inference Engine")
    
    # Load data
    data_dir = 'data'
    X = np.load(os.path.join(data_dir, 'X.npy'))
    T = np.load(os.path.join(data_dir, 'T.npy'))
    Y = np.load(os.path.join(data_dir, 'Y.npy'))
    
    # Impute any missing values in X just in case
    if np.isnan(X).any():
        print("Imputing remaining NaNs in X with column medians...")
        col_medians = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_medians, inds[1])
        
    print(f"Data shapes - X: {X.shape}, T: {T.shape}, Y: {Y.shape}")
    
    # Step 3.2: Propensity Model
    print("Training Propensity Model P(T|X)...")
    propensity_model = LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42)
    propensity_model.fit(X, T)
    
    # Save Propensity model
    os.makedirs('models', exist_ok=True)
    joblib.dump(propensity_model, 'models/propensity_model.pkl')
    
    # Step 3.3: Outcome Model
    print("Training Outcome Model E[Y|X]...")
    outcome_model = LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
    outcome_model.fit(X, Y)
    
    # Save Outcome model
    joblib.dump(outcome_model, 'models/outcome_model.pkl')
    
    # Calculate IPW weights from the propensity model to correct class imbalance
    propensity_scores = propensity_model.predict_proba(X)
    ipw_weights = np.array([
        1.0 / propensity_scores[i, int(T[i])] for i in range(len(T))
    ])
    ipw_weights = np.clip(ipw_weights, a_min=0.1, a_max=10.0)
    
    # Step 3.4 & 3.5: R-Learner / Causal Forest
    print("Training Causal Forest (R-Learner framework) with IPW weights...")
    # T has 3 categories (0, 1, 2)
    # CausalForestDML handles discrete_treatment natively.
    cf = CausalForestDML(
        model_y=LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42),
        model_t=LGBMClassifier(n_estimators=100, learning_rate=0.05, random_state=42),
        discrete_treatment=True,
        n_estimators=500,
        random_state=42
    )
    
    # Fit the causal forest using sample weights
    cf.fit(Y, T, X=X, sample_weight=ipw_weights)
    
    # Predict Individualized Treatment Effects (ITEs)
    # The effect is relative to T=0 (Endocrine)
    print("Predicting ITEs...")
    ite_1 = cf.effect(X, T0=0, T1=1)  # Chemo vs Endocrine
    ite_2 = cf.effect(X, T0=0, T1=2)  # Combined vs Endocrine
    
    ITEs = np.column_stack([ite_1, ite_2])
    np.save(os.path.join(data_dir, 'ITEs.npy'), ITEs)
    
    # Save the causal forest model
    joblib.dump(cf, 'models/causal_forest.pkl')
    
    # Generate treatment rankings
    # Baseline expected survival for T=0 (from outcome model or just relative effects)
    # We rank based on which treatment provides the highest predicted survival
    # Survival(T=0) = base
    # Survival(T=1) = base + ite_1
    # Survival(T=2) = base + ite_2
    
    # To determine best treatment, we just need to compare 0, ite_1, and ite_2
    ITEs_with_baseline = np.column_stack([np.zeros(len(X)), ite_1, ite_2])
    
    best_treatment_idx = np.argmax(ITEs_with_baseline, axis=1)
    
    rankings_df = pd.DataFrame({
        'Patient_ID': range(len(X)),
        'Effect_Chemo_vs_Endocrine': ite_1,
        'Effect_Combined_vs_Endocrine': ite_2,
        'Recommended_Treatment_Code': best_treatment_idx
    })
    
    treatment_map = {0: 'Endocrine', 1: 'Chemo', 2: 'Combined'}
    rankings_df['Recommended_Treatment'] = rankings_df['Recommended_Treatment_Code'].map(treatment_map)
    
    rankings_df.to_csv(os.path.join(data_dir, 'treatment_rankings.csv'), index=False)
    print("Phase 3 complete. ITEs and rankings saved.")

if __name__ == '__main__':
    main()
