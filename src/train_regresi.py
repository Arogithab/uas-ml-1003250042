import os
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Algoritma yang dibandingkan
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def clean_raw_data(df):
    """Pembersihan dasar tipe data sebelum split."""
    df = df.copy()
    
    # Cleaning Target AskPrice
    df['AskPrice'] = pd.to_numeric(
        df['AskPrice'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False).str.strip(),
        errors='coerce'
    )
    
    # Cleaning Feature kmDriven
    df['kmDriven'] = pd.to_numeric(
        df['kmDriven'].astype(str).str.replace('km', '', regex=False).str.replace(',', '', regex=False).str.strip(),
        errors='coerce'
    )
    
    # Drop Duplikat & Missing Target
    df = df.drop_duplicates()
    df = df.dropna(subset=['AskPrice'])
    
    # Drop Kolom yang Dieliminasi (Sesuai Tahap 2)
    cols_to_drop = ['AdditionInfo', 'PostedDate', 'Year']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
    
    return df

def run_training():
    DATA.mkdir(exist_ok=True)
    df_raw = pd.read_csv(ROOT / "data" / "data_asli.csv")
    data_path = DATA / "data_asli.csv"

    # 1. Load Data & Clean Format
    df = pd.read_csv(data_path)
    df = clean_raw_data(df)

    X = df.drop(columns=['AskPrice'])
    y = df['AskPrice']

    # 2. Split Train/Test SEBELUM Preprocessing Apapun
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Simpan Test Set secara terpisah untuk evaluate.py
    test_data = X_test.copy()
    test_data['AskPrice'] = y_test
    test_data.to_csv("data/test_data_protected.csv", index=False)

    # 3. Definisi ColumnTransformer (Preprocessing Pipeline)
    num_cols = ['Age', 'kmDriven']
    cat_cols = ['Brand', 'model', 'Transmission', 'Owner', 'FuelType']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    # 4. Bandingkan Minimal 3 Algoritma dengan 5-Fold Cross Validation
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    print("=" * 60)
    print(" HASIL 5-FOLD CROSS VALIDATION (TRAIN SET)")
    print("=" * 60)

    best_model_name = None
    best_score = float('inf') # MAE terendah
    best_pipeline = None

    for name, model in models.items():
        # Gabungkan Preprocessing & Model ke dalam Pipeline Utuh
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # Cross Validation menggunakan Neg MAE
        scores = cross_val_score(
            pipeline, X_train, y_train, 
            cv=kf, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        
        mae_scores = -scores
        mean_mae = mae_scores.mean()
        std_mae = mae_scores.std()

        cv_results[name] = {
            'mean_mae': float(mean_mae),
            'std_mae': float(std_mae)
        }

        print(f"{name:20s} | Mean MAE: {mean_mae:12,.2f} | Std MAE: {std_mae:10,.2f}")

        if mean_mae < best_score:
            best_score = mean_mae
            best_model_name = name
            best_pipeline = pipeline

    print("=" * 60)
    print(f"Model Terbaik Terpilih: {best_model_name}")

    # 5. Fit Model Terbaik ke Seluruh Train Set & Simpan Artefak
    best_pipeline.fit(X_train, y_train)

    # Simpan Pipeline Utuh ke .joblib
    joblib.dump(best_pipeline, "models/model.joblib")

    # Simpan Metadata
    metadata = {
        "best_model": best_model_name,
        "primary_metric": "MAE",
        "cv_results": cv_results,
        "features_num": num_cols,
        "features_cat": cat_cols,
        "random_state": 42
    }
    
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("Model utuh disimpan ke 'models/model.joblib'")
    print("Metadata disimpan ke 'models/metadata.json'")

if __name__ == "__main__":
    run_training()