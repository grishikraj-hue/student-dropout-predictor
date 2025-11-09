import pandas as pd
import numpy as np
import joblib

# Define the paths where the trained model and preprocessor were saved
MODEL_PATH = 'models/final_dropout_classifier.joblib'
PREPROCESSOR_PATH = 'models/fitted_preprocessor.joblib'

def assign_risk_tier(score):
    """Assigns a risk tier based on the dropout probability score."""
    # Using the same thresholds defined in model_training.py
    if score >= 0.7:
        return 'High Risk (Immediate Action)'
    elif score >= 0.4:
        return 'Medium Risk (Early Intervention)'
    else:
        return 'Low Risk (Monitor)'

def predict_dropout_risk(new_data_df):
    """
    Loads the trained model AND the fitted preprocessor, transforms new raw data, 
    and predicts dropout risk reliably.
    
    Args:
        new_data_df (pd.DataFrame): A DataFrame containing new, raw student data.
        
    Returns:
        pd.DataFrame: A DataFrame with student ID, predicted class, risk score, and risk tier.
    """
    print("\n--- Phase 3: Starting Prediction/Deployment ---")
    
    # 1. Load the Trained Model and FITTED Preprocessor
    try:
        model = joblib.load(MODEL_PATH)
        # 🔑 CORRECTED: Load the fitted preprocessor saved during Phase 2
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        print("Model and FITTED Preprocessor loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading required file: {e}. Ensure Phase 2 ran correctly and saved both files.")
        return None

    # 2. Prepare new data for transformation
    # Drop the student_id column before transformation, but save it for the final result
    X_new = new_data_df.drop(columns=['student_id'], errors='ignore')
    
    # 3. Transform the new raw data using the loaded, fitted preprocessor
    print("Transforming new data using loaded FITTED preprocessor...")
    # This ensures the new data is processed identically to the training data.
    X_new_processed = preprocessor.transform(X_new)
    
    # 4. Generate Predictions (Actual Predictions)
    predictions = model.predict(X_new_processed)
    # Probability of Class 1 (Dropout) is the risk score
    probabilities = model.predict_proba(X_new_processed)[:, 1] 

    # 5. Compile Results
    results_df = new_data_df[['student_id']].copy()
    results_df['predicted_class'] = predictions
    results_df['risk_score'] = probabilities
    
    # 6. Create Risk Tiers
    results_df['risk_tier'] = results_df['risk_score'].apply(assign_risk_tier)
    
    print(f"✅ Actual predictions generated for {len(results_df)} new students.")
    return results_df[['student_id', 'predicted_class', 'risk_score', 'risk_tier']]


def get_sample_new_data(df):
    """
    Takes a small sample of the original data to simulate new, unseen student data.
    """
    if 'dropout' in df.columns:
        # Drop the target column from the sample to simulate new data
        new_data_sample = df.sample(n=10, random_state=42).drop(columns=['dropout']).reset_index(drop=True)
    else:
        new_data_sample = df.sample(n=10, random_state=42).reset_index(drop=True)
        
    print(f"Created a sample of {len(new_data_sample)} new student records for prediction.")
    return new_data_sample

if __name__ == '__main__':
    print("This script is designed to be called by run.py.")