"""
Email Classification API Routes
API endpoints for email interview prediction
"""
from typing import List
from fastapi import APIRouter, HTTPException, status, Depends
import logging

from app.api.response import APIResponse
from app.api.dependencies import get_email_service
from app.ai_module.service import EmailClassificationService
from app.internal.dtos.email_classification import (
    EmailClassificationRequest,
    EmailClassificationResponse,
)

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/email-classification", tags=["Email Classification"])


@router.post(
    "/predict",
    response_model=EmailClassificationResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict if an email is interview-related",
    description="Classify a single email to determine if it's interview-related using ML model"
)
async def predict_email_interview(
    request: EmailClassificationRequest,
    email_service: EmailClassificationService = Depends(get_email_service)
):
    """Predict if a single email is interview-related"""
    try:
        result = email_service.predict_single_email(request.email_body)
        
        response_data = EmailClassificationResponse(
            is_interview=result['is_interview']
        )
        
        return response_data
        
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model not available. Please train the model first."
        )
    except Exception as e:
        logger.error(f"Error during email classification: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during classification"
        )


