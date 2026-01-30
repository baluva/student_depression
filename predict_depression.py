import joblib
import pandas as pd
import numpy as np

def predict_interactive():
    print("--- 🧠 Student Depression Prediction Tool ---")
    print("Please provide the following details to predict mental health status.\n")

    try:
        # Load assets
        model = joblib.load('depression_model.joblib')
        encoders = joblib.load('encoders.joblib')
        feature_names = joblib.load('feature_names.joblib')
    except Exception as e:
        print(f"Error loading model assets: {e}")
        print("Please run 'python train_model.py' first.")
        return

    user_input = {}
    
    # Collect inputs based on feature names
    for feature in feature_names:
        if feature in encoders:
            # Categorical feature
            valid_options = list(encoders[feature].classes_)
            print(f"Options for {feature}: {', '.join(valid_options)}")
            val = input(f"Enter {feature}: ").strip()
            # Basic validation
            while val not in valid_options:
                print(f"Invalid option. Please choose from: {', '.join(valid_options)}")
                val = input(f"Enter {feature}: ").strip()
            user_input[feature] = encoders[feature].transform([val])[0]
        else:
            # Numeric feature
            try:
                val = float(input(f"Enter {feature}: "))
                user_input[feature] = val
            except ValueError:
                print("Invalid number. Using 0 by default.")
                user_input[feature] = 0.0

    # Prepare for prediction
    input_df = pd.DataFrame([user_input])[feature_names]
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    print("\n" + "="*40)
    print(f"RESULT: {'Depression Detected' if prediction == 1 else 'No Depression Detected'}")
    print(f"Confidence Level: {probability:.2%}" if prediction == 1 else f"Confidence (Negative): {1-probability:.2%}")
    print("="*40)
    print("\nNote: This is a machine learning prediction based on historical data and should not be used as medical advice.")

if __name__ == "__main__":
    predict_interactive()
