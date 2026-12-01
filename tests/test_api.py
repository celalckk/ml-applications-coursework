import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_sentiment_analysis(client):
    response = client.post("/predict/sentiment", json={"text": "I love this!"})
    assert response.status_code == 200
    assert response.json()["label"] == "POSITIVE"

def test_content_based_recs(client):
    response = client.post("/recommend/content-based", json={"title": "Toy Story", "top_n": 3})
    assert response.status_code == 200
    assert "recommendations" in response.json()

def test_popular_heuristic(client):
    response = client.post("/recommend/heuristic", json={"strategy": "popular", "top_n": 3})
    assert response.status_code == 200
    assert len(response.json()["results"]) <= 3