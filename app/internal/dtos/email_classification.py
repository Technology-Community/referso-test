"""
Email Classification DTOs
Data Transfer Objects for email interview prediction API
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class EmailClassificationRequest(BaseModel):
    """Request model for email classification"""
    email_body: str = Field(
        ...,
        description="The email content to classify",
        min_length=1,
        max_length=10000
    )


class EmailClassificationResponse(BaseModel):
    """Response model for email classification"""
    is_interview: str = Field(description="Whether the email is interview-related (Yes/No)")