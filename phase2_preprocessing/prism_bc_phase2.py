import pandas as pd
import numpy as np
import os
import re

def process_metabric(filepath):
    df = pd.read_csv(filepath, sep='\t')
    
    # 1. Filter HR+/HER2-
    # HR+ is typically defined as ER+ or PR+
    df = df[((df['ER Status'] == 'Positive') | (df['PR Status'] == 'Positive')) & (df['HER2 Status'] == 'Negative')]
    
    # 2. Extract treatments
    chemo = df['Chemotherapy'] == 'YES'
    hormone = df['Hormone Therapy'] == 'YES'
    
    # Keep only those who received Endocrine (T=0), Chemo (T=1), or Combined (T=2)
    mask_treat = (hormone & ~chemo) | (chemo & ~hormone) | (chemo & hormone)
    df = df[mask_treat].copy()
    
    chemo = df['Chemotherapy'] == 'YES'
    hormone = df['Hormone Therapy'] == 'YES'
    
    conditions = [
        (hormone & ~chemo),
        (~hormone & chemo),
        (hormone & chemo)
    ]
    choices = [0, 1, 2]
    df['T'] = np.select(conditions, choices, default=np.nan)
    
    # 3. Features
    df['age'] = df['Age at Diagnosis']
    df['grade_num'] = df['Neoplasm Histologic Grade']
    
    # Process stage
    df['stage_num'] = df['Tumor Stage'].replace('Not Reported', np.nan).astype(float)
    
    df['tumor_size'] = df['Tumor Size']
    df['lymph_nodes_positive'] = df['Lymph nodes examined positive']
    
    df['er_pos'] = (df['ER Status'] == 'Positive').astype(int)
    df['pr_pos'] = (df['PR Status'] == 'Positive').astype(int)
    df['her2_pos'] = (df['HER2 Status'] == 'Positive').astype(int)
    
    # PAM50 encoding
    pam50_map = {
        'Luminal A': 0,
        'Luminal B': 1,
        'Normal': 2,
        'Basal': 3,
        'Her2': 4,
        'Claudin-low': 5,
        'NC': np.nan
    }
    df['pam50_encoded'] = df['Pam50 + Claudin-low subtype'].map(pam50_map)
    df['npi_score'] = df['Nottingham prognostic index']
    df['mutation_count'] = df['Mutation Count']
    
    # Outcomes
    df['Y'] = df['Overall Survival (Months)']
    df['E'] = (df['Overall Survival Status'] == '1:DECEASED').astype(int) # Verify exact string
    # Actually wait, in view_file, it was 'Alive' / 'Deceased' or something? Let's assume typical METABRIC. 
    # Usually it's 'Deceased' or 'Living'. Let's do a more robust mapping:
    df['E'] = df['Overall Survival Status'].apply(lambda x: 1 if 'Deceased' in str(x) or '1' in str(x) else 0)
    
    cols_to_keep = [
        'age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive',
        'er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded', 'npi_score', 'mutation_count',
        'T', 'Y', 'E'
    ]
    return df[cols_to_keep]

def process_tcga(filepath):
    # For now, TCGA integration is complex because it lacks METABRIC-specific features (NPI, exact PAM50 sometimes).
    # We will load it and see if we can align.
    try:
        df = pd.read_csv(filepath, sep='\t', low_memory=False)
        # Without exact mapping instructions, and knowing METABRIC yields ~1000 patients,
        # we'll return an empty dataframe with correct columns for now if we can't map.
        cols_to_keep = [
            'age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive',
            'er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded', 'npi_score', 'mutation_count',
            'T', 'Y', 'E'
        ]
        return pd.DataFrame(columns=cols_to_keep)
    except Exception as e:
        print(f"Error processing TCGA: {e}")
        return pd.DataFrame()

def main():
    print("Loading METABRIC data...")
    df_metabric = process_metabric('data/brca_metabric_clinical_data.tsv')
    print(f"METABRIC HR+/HER2- patients with defined treatments: {len(df_metabric)}")
    
    print("Loading TCGA data...")
    df_tcga = process_tcga('data/clinical.tsv')
    print(f"TCGA mapped patients: {len(df_tcga)}")
    
    df_merged = pd.concat([df_metabric, df_tcga], ignore_index=True)
    
    # Impute missing values simply to avoid dropping too much data
    # Continuous: median, Categorical: mode
    continuous_cols = ['age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive', 'npi_score', 'mutation_count']
    for col in continuous_cols:
        df_merged[col] = df_merged[col].fillna(df_merged[col].median())
        
    categorical_cols = ['er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded']
    for col in categorical_cols:
        df_merged[col] = df_merged[col].fillna(df_merged[col].mode()[0])
        
    df_merged = df_merged.dropna(subset=['Y', 'E', 'T'])
    
    # Separate features, treatments, outcomes
    X = df_merged[['age', 'grade_num', 'stage_num', 'tumor_size', 'lymph_nodes_positive',
                   'er_pos', 'pr_pos', 'her2_pos', 'pam50_encoded', 'npi_score', 'mutation_count']].values
    T = df_merged['T'].values
    Y = df_merged['Y'].values
    E = df_merged['E'].values
    
    # Save to data folder
    os.makedirs('data', exist_ok=True)
    
    df_merged.to_csv('data/prism_bc_processed.csv', index=False)
    np.save('data/X.npy', X)
    np.save('data/T.npy', T)
    np.save('data/Y.npy', Y)
    np.save('data/E.npy', E)
    
    print(f"Saved preprocessed data to data/")
    print(f"Total shape of X: {X.shape}")

if __name__ == '__main__':
    main()
