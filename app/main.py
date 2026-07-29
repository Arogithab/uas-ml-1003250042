import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Memuat artefak model.joblib dan metadata.json saat server startup
    STATE["model"] = joblib.load(ROOT / "models" / "model.joblib")
    
    metadata_path = ROOT / "models" / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            STATE["metadata"] = json.load(f)
            
    yield
    STATE.clear()


app = FastAPI(
    title="API Machine Learning: Prediksi Harga Mobil Bekas",
    description="REST API untuk estimasi harga jual mobil bekas.",
    version="1.0.0",
    lifespan=lifespan,
)


class DataMobil(BaseModel):
    """Input fitur prediksi harga mobil."""

    Brand: str = Field(..., description="Merek mobil")
    model: str = Field(..., description="Model mobil")
    Age: int = Field(..., ge=0, le=100, description="Usia mobil dalam tahun")
    kmDriven: float = Field(..., ge=0, description="Jarak tempuh dalam km")
    Transmission: str = Field(..., description="Tipe transmisi (Manual/Automatic)")
    Owner: str = Field(..., description="Kepemilikan (first/second/dll)")
    FuelType: str = Field(..., description="Tipe bahan bakar (Petrol/Diesel/dll)")

    # Validator untuk mengembalikan HTTP 422 jika enum tidak valid
    @field_validator('Transmission')
    @classmethod
    def validate_transmission(cls, v: str) -> str:
        valid_trans = ["Manual", "Automatic"]
        if v.strip().title() not in valid_trans:
            raise ValueError(f"Transmisi '{v}' tidak valid. Pilih antara: {valid_trans}")
        return v.strip().title()

    @field_validator('FuelType')
    @classmethod
    def validate_fuel(cls, v: str) -> str:
        valid_fuels = ["Petrol", "Diesel", "Cng", "Lpg", "Electric", "Hybrid"]
        if v.strip().title() not in valid_fuels:
            raise ValueError(f"Bahan bakar '{v}' tidak valid. Pilih antara: {valid_fuels}")
        return v.strip().title()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Brand": "Honda",
                    "model": "City",
                    "Age": 5,
                    "kmDriven": 45000.0,
                    "Transmission": "Manual",
                    "Owner": "first",
                    "FuelType": "Petrol",
                }
            ]
        }
    }


class HasilHarga(BaseModel):
    status: str = "success"
    predicted_price: float
    formatted_price: str


@app.get("/health")
def health():
    """Endpoint untuk pemantauan kesehatan server dan status model."""
    is_ready = "model" in STATE
    return {
        "status": "healthy" if is_ready else "unhealthy",
        "model_loaded": is_ready,
        "model": STATE.get("metadata", {}).get("best_model", "Unknown")
    }


@app.get("/info")
@app.get("/model-info")
def model_info():
    """Metadata model yang sedang dilayani."""
    return STATE.get("metadata", {})


@app.post("/predict", response_model=HasilHarga)
def predict(data: DataMobil):
    """Endpoint utama untuk melakukan estimasi harga mobil bekas."""
    if "model" not in STATE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model ML belum dimuat."
        )

    try:
        # 1. Konversi data input Pydantic ke DataFrame
        df = pd.DataFrame([data.model_dump()])
        
        # 2. Rekayasa Fitur (Feature Engineering)
        df["km_per_year"] = df["kmDriven"] / (df["Age"] + 1)
        
        # 3. Prediksi menggunakan model pipeline dari STATE
        prediction = float(STATE["model"].predict(df)[0])
        predicted_price = max(0.0, prediction)

        return HasilHarga(
            predicted_price=round(predicted_price, 2),
            formatted_price=f"₹ {predicted_price:,.2f}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses prediksi: {str(e)}"
        )


@app.get("/", include_in_schema=False)
def demo():
    """Menyajikan antarmuka halaman web index.html."""
    return FileResponse(ROOT / "app" / "static" / "index.html")