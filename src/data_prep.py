import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# OrdinalEncoder is not needed since we are using OneHotEncoder for all categories

# --- Configuration (FIXED based on Dataset.csv inspection) ---
RANDOM_STATE = 42
TARGET_COLUMN = 'dropout' # CORRECTED: The target column in the CSV is named 'dropout'

# Define Feature Groups based on inspection
NUMERIC_FEATURES = [
    'age', 'cgpa', 'attendance_rate', 'family_income', 'past_failures', 
    'study_hours_per_week', 'assignments_submitted', 'projects_completed', 
    'total_activities'
]

CATEGORICAL_FEATURES = [
    'gender', 'department', 'scholarship', 'parental_education', 
    'extra_curricular', 'sports_participation'
]
# NOTE: The lists CATEGORICAL_NOMINAL_FEATURES and CATEGORICAL_ORDINAL_FEATURES 
# from the original template are no longer needed as we merged them into CATEGORICAL_FEATURES.

def create_preprocessor():
    """
    Creates and returns a ColumnTransformer for preprocessing the raw data.
    """
    
    print("\n--- Phase 1: Creating Preprocessing Pipeline ---")
    
    # 1. Pipeline for Numeric Features
    numeric_pipeline = Pipeline(steps=[
        # Fill missing values with the mean of the column (NaNs were observed)
        ('imputer', SimpleImputer(strategy='mean')),
        # Scale features to have zero mean and unit variance
        ('scaler', StandardScaler())
    ])
    
    # 2. Pipeline for Categorical Features
    categorical_pipeline = Pipeline(steps=[
        # Fill missing values (including 'nan', 'NA', or actual NaN observed in data inspection) 
        # with a constant 'missing' category
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        # Convert categories into numerical features (one-hot encoding)
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # 3. Combine Pipelines using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipeline, NUMERIC_FEATURES),
            ('cat', categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder='drop', # Drop columns not specified (like 'student_id')
        n_jobs=-1
    )
    
    print("Preprocessing ColumnTransformer created successfully.")
    return preprocessor

def get_prepared_data(df):
    """
    Splits the data, fits the preprocessor, and transforms the data.
    
    Returns:
        tuple: X_train_processed, X_test_processed, y_train, y_test, fitted_preprocessor
    """
    
    # 1. Separate Features (X) and Target (y)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in the DataFrame.")
        
    # Drop the target column and the unique identifier 'student_id' from the features
    X = df.drop(columns=[TARGET_COLUMN, 'student_id'])
    
    # The 'dropout' column is already 0/1 integers
    # .cat.codes is used for robustness but might not be strictly necessary if 'dropout' is already 0/1 integers
    y = df[TARGET_COLUMN].astype('category').cat.codes 
    
    print(f"Target variable encoded: {y.unique()}")
    
    # 2. Split Data (Crucial to fit preprocessor ONLY on training data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=RANDOM_STATE, 
        stratify=y # Ensures the train/test splits have the same proportion of the target class
    )
    print(f"Data split: Train={X_train.shape}, Test={X_test.shape}")
    
    # 3. Create, Fit, and Transform
    preprocessor = create_preprocessor()
    
    # Fit the preprocessor ONLY on the training data
    print("Fitting preprocessor on training data...")
    preprocessor.fit(X_train) # <--- The preprocessor is fitted here!
    
    # Transform both training and testing data
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print(f"Data transformed. Train shape: {X_train_processed.shape}, Test shape: {X_test_processed.shape}")
    
    # CORRECTED: Return the fitted preprocessor object as the 5th item
    return X_train_processed, X_test_processed, y_train, y_test, preprocessor