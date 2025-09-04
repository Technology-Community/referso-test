"""Exception module for the application."""

from .base import DomainException
from .validation import BusinessRuleViolation, ValidationError

__all__ = [
    # Base exceptions
    "DomainException",
    # Validation exceptions
    "ValidationError",
    "BusinessRuleViolation",
]
