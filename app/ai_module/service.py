"""
Email Interview Prediction Service
Service layer for email classification in the FastAPI application
"""
from typing import Dict, List, Optional
from pathlib import Path
import logging

from app.ai_module.models import InterviewEmailClassifier


logger = logging.getLogger(__name__)


class EmailClassificationService:
    """Service for email interview prediction"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.classifier = None
        self.model_path = model_path or self._get_default_model_path()
        self._load_model()
    
    def _get_default_model_path(self) -> str:
        """Get the default trained model path"""
        models_dir = Path(__file__).parent / "trained_models"
        model_file = models_dir / "interview_classifier.pkl"
        
        if not model_file.exists():
            raise FileNotFoundError(
                f"No trained model found at {model_file}. "
                "Please run train_model.py first to create a trained model."
            )
        
        return str(model_file)
    
    def _load_model(self):
        """Load the trained model"""
        try:
            self.classifier = InterviewEmailClassifier.load_model(self.model_path)
            logger.info(f"Successfully loaded model from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load model from {self.model_path}: {str(e)}")
            raise
    
    def predict_single_email(self, email_body: str) -> Dict[str, any]:
        """
        Predict if a single email is interview-related
        
        Args:
            email_body: The email content to classify
            
        Returns:
            Dictionary with prediction results
        """
        if not self.classifier:
            raise RuntimeError("Model not loaded. Cannot make predictions.")
        
        try:
            result = self.classifier.predict_single(email_body)
            
            # Add additional metadata
            result['model_path'] = self.model_path
            result['model_type'] = self.classifier.model_type
            
            logger.info(f"Classified email as {'interview' if result['is_interview'] == 'Yes' else 'non-interview'} "
                       f"with confidence {result['confidence']:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during email classification: {str(e)}")
            raise
    
    def predict_multiple_emails(self, email_bodies: List[str]) -> List[Dict[str, any]]:
        """
        Predict if multiple emails are interview-related
        
        Args:
            email_bodies: List of email contents to classify
            
        Returns:
            List of dictionaries with prediction results
        """
        if not self.classifier:
            raise RuntimeError("Model not loaded. Cannot make predictions.")
        
        try:
            results = self.classifier.predict(email_bodies)
            
            # Add metadata to each result
            for result in results:
                result['model_path'] = self.model_path
                result['model_type'] = self.classifier.model_type
            
            logger.info(f"Classified {len(email_bodies)} emails")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during batch email classification: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, any]:
        """Get information about the loaded model"""
        if not self.classifier:
            return {"status": "No model loaded"}
        
        return {
            "model_path": self.model_path,
            "model_type": self.classifier.model_type,
            "is_trained": self.classifier.is_trained,
            "status": "Model loaded and ready"
        }
    
    def reload_model(self, new_model_path: Optional[str] = None):
        """Reload the model, optionally from a new path"""
        if new_model_path:
            self.model_path = new_model_path
        
        self._load_model()
        logger.info("Model reloaded successfully")


# Singleton instance for the service
_email_classification_service: Optional[EmailClassificationService] = None


def get_email_classification_service() -> EmailClassificationService:
    """Get the singleton email classification service instance"""
    global _email_classification_service
    
    if _email_classification_service is None:
        _email_classification_service = EmailClassificationService()
    
    return _email_classification_service


def predict_email_interview(email_body: str) -> Dict[str, any]:
    """
    Convenience function to predict if an email is interview-related
    
    Args:
        email_body: The email content to classify
        
    Returns:
        Dictionary with prediction results
    """
    service = get_email_classification_service()
    return service.predict_single_email(email_body)


def predict_emails_interview(email_bodies: List[str]) -> List[Dict[str, any]]:
    """
    Convenience function to predict if multiple emails are interview-related
    
    Args:
        email_bodies: List of email contents to classify
        
    Returns:
        List of dictionaries with prediction results
    """
    service = get_email_classification_service()
    return service.predict_multiple_emails(email_bodies)