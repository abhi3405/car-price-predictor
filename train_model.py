import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def main():
    print("==================================================")
    print(" CAR SELLING PRICE PREDICTION MODEL TRAINING ")
    print("==================================================\n")

    # 1. Load Dataset
    # Download dataset from the Google Drive link and place it in the project root folder.
    try:
        df = pd.read_csv("car data.csv")
    except FileNotFoundError:
        print("Error: 'car data.csv' not found. Please verify the file path.")
        return

    print("--- First 5 Rows ---")
    print(df.head())
    print("\n--- Dataset Summary ---")
    print(df.info())

    # 2. Data Cleaning & Feature Engineering
    # Standardize column names
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()

    # Calculate car age based on manufacturing year
    if 'year' in df.columns:
        current_year = 2026
        df['car_age'] = current_year - df['year']
        df.drop(columns=['year'], inplace=True)

    # Drop non-predictive identifier columns if present
    if 'car_name' in df.columns:
        df.drop(columns=['car_name'], inplace=True)

    # Separate Predictors (X) and Target Variable (y)
    target_col = 'selling_price'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Identify Feature Types
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"\nNumerical Features: {num_cols}")
    print(f"Categorical Features: {cat_cols}")

    # 3. Construct Preprocessing & ML Pipeline
    num_transformer = StandardScaler()
    cat_transformer = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ]
    )

    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ])

    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Hyperparameter Tuning using GridSearch
    param_grid = {
        'regressor__n_estimators': [100, 200],
        'regressor__max_depth': [None, 10, 20],
        'regressor__min_samples_split': [2, 5],
        'regressor__min_samples_leaf': [1, 2]
    }

    print("\nTuning hyperparameters with Grid Search CV...")
    grid_search = GridSearchCV(
        full_pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")

    # 6. Model Evaluation
    y_pred = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n--- Test Set Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")

    # 7. Model Serialization
    joblib.dump(best_model, "car_price_model.pkl")
    print("\nTrained model pipeline successfully saved to 'car_price_model.pkl'.")

if __name__ == "__main__":
    main()