"""
End-to-end tests for email classification API
Tests the full API endpoint with real HTTP requests
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """Test client for the FastAPI app"""
    return TestClient(app)


def test_predict_interview_email_yes(client):
    """Test classification of an interview-related email (should return Yes)"""
    # Arrange
    interview_email = {
        "email_body": "Hi John, we would like to schedule an interview with you next week. Are you available on Wednesday at 2 PM for a video call? Please let us know your availability."
    }
    
    # Act
    response = client.post("/v1/email-classification/predict", json=interview_email)
    
    # Assert
    assert response.status_code == 200
    data = response.json()
    assert "is_interview" in data
    assert data["is_interview"] == "Yes"


def test_predict_non_interview_email_no(client):
    """Test classification of a non-interview email (should return No)"""
    # Arrange
    non_interview_email = {
        "email_body": "Please verify your email address by clicking the link below. This is required to complete your account setup. Thank you for your cooperation."
    }
    
    # Act
    response = client.post("/v1/email-classification/predict", json=non_interview_email)
    
    # Assert
    assert response.status_code == 200
    data = response.json()
    assert "is_interview" in data
    assert data["is_interview"] == "No"