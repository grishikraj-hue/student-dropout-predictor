# run.py (FINAL CORRECTED VERSION FOR XGBOOST AND PERSISTENCE)

import pandas as pd
import numpy as np
# Import the actual functions from your source files
from src.data_prep import get_prepared_data 
from src.model_training import train_and_score_model 
from src.model_deployment import predict_dropout_risk, get_sample_new_data 

# --- Configuration ---
DATA_PATH = 'data/raw/Dataset.csv'
TARGET_COLUMN = 'dropout' 
RANDOM_STATE = 42
PREDICTION_OUTPUT_PATH = 'data/processed/predictions.csv' 

def load_data(path):
    """Loads the dataset."""
    try:
        # Load the data, assuming it's correctly placed
        df = pd.read_csv(path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset not found at {path}. Please place your file in data/raw/.")
        return None

def main():
    """Executes the full machine learning pipeline."""
    
    # 1. Load Data
    df = load_data(DATA_PATH)
    if df is None:
        return

    # 2. Data Preprocessing and Splitting (Phase 1)
    try:
        # CORRECTED: Capture the new 5th return value: fitted_preprocessor
        X_train_processed, X_test_processed, y_train, y_test, fitted_preprocessor = get_prepared_data(df)
    except ValueError as e:
        print(f"Data Preparation Error: {e}")
        return

    # 3. Model Training and Scoring (Phase 2)
    # CORRECTED: Pass the fitted_preprocessor to the training function so it can be saved
    final_model, risk_scores_df = train_and_score_model(
        X_train_processed, y_train, 
        X_test_processed, y_test,
        fitted_preprocessor # <-- The crucial argument for persistence
    )
    
    # 4. Deployment/Prediction on New Data (Phase 3)
    # This phase now uses the correctly saved preprocessor/model pair
    print("\n--- Starting Phase 3: Deployment/Prediction ---")
    
    # Get a sample of raw data to simulate receiving new students
    raw_new_data_sample = get_sample_new_data(df)
    
    # Predict the risk for the new sample
    predictions_df = predict_dropout_risk(raw_new_data_sample)
    
    if predictions_df is not None:
        # Save the predictions for analysis
        predictions_df.to_csv(PREDICTION_OUTPUT_PATH, index=False)
        print(f"\n✅ Predictions saved to: {PREDICTION_OUTPUT_PATH}")
        
        print("\n--- Sample Prediction Results ---")
        print(predictions_df.to_markdown(index=False))


    print("\n--- Pipeline Complete ---")
    print(f"Final Model Type: {type(final_model).__name__}")
    print("Exiting application.")

if __name__ == "__main__":
    main()