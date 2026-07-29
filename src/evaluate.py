import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Setup Directory Paths
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

def run_evaluation():
    REPORTS.mkdir(exist_ok=True)
    
    # Path File Artefak
    model_path = MODELS_DIR / "model.joblib"
    test_path = DATA_DIR / "test_data_protected.csv"
    metadata_path = MODELS_DIR / "metadata.json"

    # 1. Load Pipeline Utuh & Test Set
    pipeline = joblib.load(model_path)
    test_df = pd.read_csv(test_path)

    # Pisahkan Fitur dan Target
    X_test = test_df.drop(columns=['AskPrice'])
    y_test = test_df['AskPrice']

    # 2. Prediksi (Test Set Disentuh Sekali Ini Saja)
    y_pred = pipeline.predict(X_test)

    # 3. Hitung Metrik Evaluasi
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("=" * 60)
    print("EVALUASI FINAL TERHADAP TEST SET (UNSEEN DATA)")
    print("=" * 60)
    print(f"MAE  (Mean Absolute Error) : {mae:15,.2f} Rupee")
    print(f"RMSE (Root Mean Sq Error)  : {rmse:15,.2f} Rupee")
    print(f"R²   (Coefficient of Det.) : {r2:15.4f}")
    print("=" * 60)

    # Update metadata.json dengan hasil Test Set
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        metadata["test_evaluation"] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2)
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)
        print(f"Metadata berhasil diperbarui di: '{metadata_path}'")

    # 4. Buat Grafik Evaluasi (Actual vs Predicted)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.4, color='#2980b9')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label="Ideal (Perfect Prediction)")
    plt.xlabel("Harga Aktual (Rupee)")
    plt.ylabel("Harga Prediksi (Rupee)")
    plt.title("Grafik Evaluasi Final: Aktual vs Prediksi (Test Set)")
    plt.legend()
    plt.tight_layout()
    
    chart_path = REPORTS / "5_actual_vs_predicted.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"Grafik evaluasi disimpan ke: '{chart_path}'")

if __name__ == "__main__":
    run_evaluation()