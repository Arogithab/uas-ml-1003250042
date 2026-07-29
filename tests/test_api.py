import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    """Fixture untuk memicu event lifespan/startup FastAPI selama testing."""
    with TestClient(app) as c:
        yield c


def test_health_check_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_predict_valid_input_returns_200_and_correct_schema(client):
    payload = {
        "Brand": "Honda",
        "model": "City",
        "Age": 5,
        "kmDriven": 45000.0,
        "Transmission": "Manual",
        "Owner": "first",
        "FuelType": "Petrol"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "predicted_price" in data


def test_predict_missing_required_field_returns_422(client):
    invalid_payload = {
        "model": "City",
        "Age": 5,
        "kmDriven": 45000.0,
        "Transmission": "Manual",
        "Owner": "first",
        "FuelType": "Petrol"
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_unknown_enum_value_returns_422(client):
    invalid_payload = {
        "Brand": "Honda",
        "model": "City",
        "Age": 5,
        "kmDriven": 45000.0,
        "Transmission": "Flying",  # Enum tidak dikenal
        "Owner": "first",
        "FuelType": "Petrol"
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_behavioral_older_car_is_cheaper(client):
    base_car = {
        "Brand": "Honda",
        "model": "City",
        "kmDriven": 40000.0,
        "Transmission": "Manual",
        "Owner": "first",
        "FuelType": "Petrol"
    }
    res_newer = client.post("/predict", json={**base_car, "Age": 2})
    res_older = client.post("/predict", json={**base_car, "Age": 10})

    assert res_newer.status_code == 200
    assert res_older.status_code == 200
    assert res_older.json()["predicted_price"] < res_newer.json()["predicted_price"]


def test_behavioral_luxury_brand_is_more_expensive(client):
    car_specs = {
        "Age": 5,
        "kmDriven": 40000.0,
        "Transmission": "Automatic",
        "Owner": "first",
        "FuelType": "Petrol"
    }

    res_budget = client.post("/predict", json={**car_specs, "Brand": "Maruti Suzuki", "model": "Swift"})
    res_luxury = client.post("/predict", json={**car_specs, "Brand": "BMW", "model": "3 Series"})

    assert res_budget.status_code == 200
    assert res_luxury.status_code == 200

    price_budget = res_budget.json()["predicted_price"]
    price_luxury = res_luxury.json()["predicted_price"]

    assert price_budget < price_luxury, (
        f"Mobil budget ({price_budget}) tidak boleh lebih mahal dibanding mobil luxury ({price_luxury})"
    )