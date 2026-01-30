import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# Configuration
INPUT_FILE = 'student_lifestyle_100k.csv'
MODEL_FILE = 'depression_model.joblib'
ENCODER_FILE = 'encoders.joblib'

def train_and_save():
    print(f"Loading data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE, encoding='ascii')
    
    # Preprocessing
    print("Preprocessing data...")
    model_df = df.copy().dropna()
    
    # Store encoders for each categorical column
    encoders = {}
    categorical_cols = model_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        model_df[col] = le.fit_transform(model_df[col])
        encoders[col] = le
    
    # Define features and target
    # Exclude Student_ID if present
    drop_cols = ['Depression']
    if 'Student_ID' in model_df.columns:
        drop_cols.append('Student_ID')
        
    X = model_df.drop(drop_cols, axis=1)
    y = model_df['Depression']
    
    print(f"Training on features: {list(X.columns)}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Save model and components
    print(f"Saving model to {MODEL_FILE}...")
    joblib.dump(model, MODEL_FILE)
    print(f"Saving encoders to {ENCODER_FILE}...")
    joblib.dump(encoders, ENCODER_FILE)
    
    # Save the feature names for prediction time
    joblib.dump(list(X.columns), 'feature_names.joblib')
    
    print("Training complete!")

if __name__ == "__main__":
    train_and_save()
