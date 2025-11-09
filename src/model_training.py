import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import recall_score, roc_auc_score, make_scorer, classification_report
from joblib import dump, load
from xgboost import XGBClassifier # Imported XGBoost

# --- Configuration ---
RANDOM_STATE = 42
MODEL_PATH = 'models/final_dropout_classifier.joblib'
PREPROCESSOR_PATH = 'models/fitted_preprocessor.joblib' # Path to save the preprocessor

def train_and_score_model(X_train_processed, y_train, X_test_processed, y_test, fitted_preprocessor):
    """
    Trains an XGBoost classifier with hyperparameter tuning, evaluates it,
    saves the final model and the fitted preprocessor, and generates risk scores.
    
    Args:
        X_train_processed (np.ndarray): Preprocessed training features.
        y_train (pd.Series): Training target variable.
        X_test_processed (np.ndarray): Preprocessed testing features.
        y_test (pd.Series): Testing target variable.
        fitted_preprocessor (ColumnTransformer): The fitted object to be saved.
        
    Returns:
        tuple: (best_model, risk_df) containing the final model and risk scores.
    """
    
    # 1. Initialize Model and Scorer
    print("\n--- Phase 2: Starting Model Training ---")
    
    # Calculate the positive class weight for imbalance handling:
    # (Total Negative Samples) / (Total Positive Samples)
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    
    # Use XGBClassifier (Tree-based, handles imbalance well with scale_pos_weight)
    xgb_model = XGBClassifier(
        random_state=RANDOM_STATE, 
        use_label_encoder=False, 
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight # Applying the calculated weight
    )
    
    # Define the scoring metric: Maximize Recall for the positive class (Dropout = 1)
    recall_scorer = make_scorer(recall_score, pos_label=1)
    
    # 2. Hyperparameter Tuning using Grid Search
    # Defining a new grid optimized for XGBoost
    param_grid = {
        'n_estimators': [100, 200], # Number of boosting rounds
        'max_depth': [3, 6],        # Max depth of the trees (often smaller for boosting)
        'learning_rate': [0.05, 0.1] # Step size shrinkage
    }
    
    # Use Stratified K-Fold Cross-Validation
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    
    grid_search = GridSearchCV(
        estimator=xgb_model, # Use the new XGBoost model
        param_grid=param_grid, 
        scoring=recall_scorer, 
        cv=cv, 
        verbose=2, 
        n_jobs=-1 
    )
    
    print("Starting Grid Search with 3-Fold Stratified Cross-Validation...")
    grid_search.fit(X_train_processed, y_train)
    
    # Select the best model found during the search
    best_model = grid_search.best_estimator_
    print(f"\nBest Score (Max Recall) achieved: {grid_search.best_score_:.4f}")
    print(f"Best Hyperparameters found: {grid_search.best_params_}")
    
    # 3. Prediction and Evaluation
    
    # Predict probabilities (the "Risk Score") on the test set
    risk_scores = best_model.predict_proba(X_test_processed)[:, 1]
    
    # Predict the final class labels
    y_pred = best_model.predict(X_test_processed)
    
    print("\n--- Model Evaluation on Test Set ---")
    
    # ROC AUC Score
    auc = roc_auc_score(y_test, risk_scores)
    print(f"ROC AUC Score: {auc:.4f}")
    
    # Recall
    recall = recall_score(y_test, y_pred, pos_label=1)
    print(f"Recall (Dropout/Intervention Class): {recall:.4f}")
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_pred))
    
    # 4. Model Persistence (Saving both the model and the preprocessor)
    
    # Save the final, optimized model
    dump(best_model, MODEL_PATH)
    print(f"\n✅ Final optimized model saved to: {MODEL_PATH}")
    
    # Save the fitted preprocessor for robust deployment
    dump(fitted_preprocessor, PREPROCESSOR_PATH)
    print(f"✅ Fitted preprocessor saved to: {PREPROCESSOR_PATH}")
    
    # 5. Risk Score Generation for Interventions
    # Create a DataFrame to link actual status with the predicted risk score
    risk_df = pd.DataFrame({
        'Actual_Status': y_test.reset_index(drop=True), # Align indices
        'Engagement_Risk_Score': risk_scores
    })
    
    # Define clear Intervention Tiers based on the risk score
    risk_df['Risk_Tier'] = pd.cut(
        risk_df['Engagement_Risk_Score'],
        bins=[0, 0.4, 0.7, 1.0],  # Using the thresholds from your API and previous steps
        labels=['Low Risk (Monitor)', 'Medium Risk (Early Intervention)', 'High Risk (Immediate Action)'],
        right=True,
        include_lowest=True,
        duplicates='drop'
    )
    
    print("\n--- Risk Score Distribution for Interventions (Test Set) ---")
    print(risk_df['Risk_Tier'].value_counts())
    
    return best_model, risk_df