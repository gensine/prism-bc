import pandas as pd
import numpy as np
import os

def main():
    print("Starting Phase 5: Clinical Output Generation")
    
    data_dir = 'data'
    output_dir = 'phase5_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    rankings_df = pd.read_csv(os.path.join(data_dir, 'treatment_rankings.csv'))
    X = np.load(os.path.join(data_dir, 'X.npy'))
    
    # Add clinical features back to the rankings for context
    feature_names = [
        'age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive',
        'er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded', 'npi_score', 'mutation_count'
    ]
    
    df_features = pd.DataFrame(X, columns=feature_names)
    
    # Combine
    final_df = pd.concat([rankings_df, df_features], axis=1)
    
    # Map PAM50 back to string
    pam50_inverse = {
        0: 'Luminal A',
        1: 'Luminal B',
        2: 'Normal',
        3: 'Basal',
        4: 'Her2',
        5: 'Claudin-low'
    }
    final_df['pam50_str'] = final_df['pam50_encoded'].map(pam50_inverse)
    
    # We will compute the predicted survival gain
    # The absolute best effect compared to Endocrine
    # If the best treatment is Endocrine, the gain relative to Endocrine is 0.
    # Otherwise it is the ITE of the selected treatment.
    conditions = [
        final_df['Recommended_Treatment_Code'] == 0,
        final_df['Recommended_Treatment_Code'] == 1,
        final_df['Recommended_Treatment_Code'] == 2
    ]
    choices = [
        0.0,
        final_df['Effect_Chemo_vs_Endocrine'],
        final_df['Effect_Combined_vs_Endocrine']
    ]
    final_df['Predicted_Survival_Gain'] = np.select(conditions, choices, default=0.0)
    
    # Save the final augmented csv
    final_csv_path = os.path.join(output_dir, 'treatment_rankings_final.csv')
    final_df.to_csv(final_csv_path, index=False)
    print(f"Saved augmented treatment rankings to {final_csv_path}")
    
    # Generate a text report for the first 5 patients
    report_path = os.path.join(output_dir, 'clinical_reports.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        for idx, row in final_df.head(5).iterrows():
            f.write("------------------------------------------------\n")
            f.write(f"PRISM-BC Clinical Decision Report\n")
            f.write(f"Patient ID: PRISM-{idx:04d}\n")
            f.write("------------------------------------------------\n")
            f.write("Patient Profile:\n")
            f.write(f"  Age: {row['age']:.0f} | Stage: {row['stage_num']} | Grade: {row['grade_num']}\n")
            er = '+' if row['er_pos'] == 1 else '-'
            pr = '+' if row['pr_pos'] == 1 else '-'
            her2 = '+' if row['her2_pos'] == 1 else '-'
            f.write(f"  ER{er}, PR{pr}, HER2{her2} | {row['pam50_str']} | NPI: {row['npi_score']:.2f}\n")
            f.write("\n")
            f.write("TREATMENT RECOMMENDATIONS:\n")
            f.write(f"  Rank 1 -> {row['Recommended_Treatment']}\n")
            f.write(f"            Predicted relative survival gain vs Endocrine: +{row['Predicted_Survival_Gain']:.1f} months\n")
            f.write("\n\n")
            
    print(f"Generated text reports for sample patients in {report_path}")
    print("Phase 5 complete.")

if __name__ == '__main__':
    main()
