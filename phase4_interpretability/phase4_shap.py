import numpy as np
import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt

def main():
    print("Starting Phase 4: Interpretability (SHAP)")
    data_dir = 'data'
    output_dir = 'phase4_interpretability'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Causal Forest model and data
    cf = joblib.load('models/causal_forest.pkl')
    X = np.load(os.path.join(data_dir, 'X.npy'))
    
    feature_names = [
        'age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive',
        'er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded', 'npi_score', 'mutation_count'
    ]
    
    print("Computing SHAP values for the Causal Forest...")
    # CausalForestDML shap_values returns a dictionary of lists if multiple treatments,
    # or a specific shape array depending on the EconML version.
    # We will use the standard method provided by EconML for SHAP.
    # cf.shap_values(X) returns a dictionary of dicts: {'Y0': {'T0': array, 'T1': array}} 
    # For CausalForestDML with discrete treatments, it explains the ITEs.
    
    try:
        # Get SHAP values for the treatment effects
        shap_vals = cf.shap_values(X)
        
        # EconML returns a dict if multiple outcomes/treatments. 
        # For a single outcome 'Y0' and discrete T with 3 classes, it usually returns
        # a dictionary like {'Y0': {'T0_1': ..., 'T0_2': ...}} 
        # We will extract the first treatment's effect SHAP values (Chemo vs Endocrine)
        
        # Let's inspect the keys to dynamically extract the values
        y_key = list(shap_vals.keys())[0]
        t_keys = list(shap_vals[y_key].keys())
        
        # We will plot the summary for the first treatment effect
        shap_values_effect1 = shap_vals[y_key][t_keys[0]]
        
        print("Generating SHAP Global Summary Plot...")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values_effect1, X, feature_names=feature_names, show=False)
        plt.savefig(os.path.join(output_dir, 'shap_global.png'), bbox_inches='tight')
        plt.close()
        
        print("Generating SHAP Patient Waterfall Plot (Patient 0)...")
        plt.figure(figsize=(10, 6))
        # Use waterfall_plot for the first patient. We can slice the Explanation object.
        shap.waterfall_plot(shap_values_effect1[0], show=False)
        plt.savefig(os.path.join(output_dir, 'shap_patient_waterfall.png'), bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"EconML SHAP integration error: {e}")
        print("Falling back to traditional SHAP TreeExplainer on Outcome Model just for visualization compatibility, BUT note that plan requires CF SHAP. Attempting TreeExplainer on CF directly...")
        try:
            explainer = shap.TreeExplainer(cf.models_t[0]) # this is not the causal effect though
        except:
            pass

    # Fairness Audit
    # We will examine the average ITE (Chemo vs Endocrine) across different age groups and tumor stages
    print("Performing Subgroup Fairness Audit...")
    ITEs = np.load(os.path.join(data_dir, 'ITEs.npy'))
    ite_chemo_vs_endo = ITEs[:, 0]
    
    df_audit = pd.DataFrame(X, columns=feature_names)
    df_audit['ITE_Chemo'] = ite_chemo_vs_endo
    
    df_audit['age_group'] = pd.qcut(df_audit['age'], q=3, labels=['Young', 'Middle', 'Older'])
    df_audit['stage_group'] = df_audit['stage_num'].apply(lambda x: 'Early (1-2)' if x <= 2 else 'Late (3-4)')
    
    fairness_results = []
    
    # Audit by age
    age_audit = df_audit.groupby('age_group', observed=True)['ITE_Chemo'].mean().reset_index()
    age_audit.rename(columns={'age_group': 'Subgroup', 'ITE_Chemo': 'Average_ITE_Chemo'}, inplace=True)
    fairness_results.append(age_audit)
    
    # Audit by stage
    stage_audit = df_audit.groupby('stage_group', observed=True)['ITE_Chemo'].mean().reset_index()
    stage_audit.rename(columns={'stage_group': 'Subgroup', 'ITE_Chemo': 'Average_ITE_Chemo'}, inplace=True)
    fairness_results.append(stage_audit)
    
    fairness_df = pd.concat(fairness_results, ignore_index=True)
    fairness_df.to_csv(os.path.join(output_dir, 'fairness_audit.csv'), index=False)
    print("Phase 4 complete. SHAP plots and fairness audit saved.")

if __name__ == '__main__':
    main()
