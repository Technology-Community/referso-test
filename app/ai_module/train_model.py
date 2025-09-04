#!/usr/bin/env python3
"""
Training script for email interview classification model
"""
import os
import sys
from pathlib import Path

# Add the app directory to Python path for imports
sys.path.append(str(Path(__file__).parent.parent))

from app.ai_module.models import InterviewEmailClassifier, load_training_data
import json


def train_and_evaluate_model():
    """Train and evaluate the interview email classification model"""
    
    # Data path
    data_path = Path(__file__).parent / "data" / "Interview_vs_Non-Interview_Training_Emails__100_rows_.csv"
    
    if not data_path.exists():
        print(f"Error: Training data not found at {data_path}")
        return
    
    print("Loading training data...")
    texts, labels = load_training_data(str(data_path))
    
    print(f"Loaded {len(texts)} email samples")
    print(f"Interview emails: {labels.count('Yes')}")
    print(f"Non-interview emails: {labels.count('No')}")
    
    # Train random forest model
    print("\nTraining Random Forest model...")
    classifier = InterviewEmailClassifier()
    metrics = classifier.train(texts, labels)
    
    print("Random Forest Results:")
    print(f"Train Accuracy: {metrics['train_accuracy']:.3f}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.3f}")
    print("\nClassification Report:")
    print(metrics['classification_report'])
    
    # Save model
    models_dir = Path(__file__).parent / "trained_models"
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "interview_classifier.pkl"
    classifier.save_model(str(model_path))
    print(f"Model saved to: {model_path}")
    
    # Save metrics
    metrics_path = models_dir / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump({
            'model_type': 'random_forest',
            'train_accuracy': metrics['train_accuracy'],
            'test_accuracy': metrics['test_accuracy'],
            'confusion_matrix': metrics['confusion_matrix']
        }, f, indent=2)
    
    print(f"Metrics saved to: {metrics_path}")
    
    # Test with sample predictions
    print("\n" + "="*50)
    print("Testing with sample predictions:")
    
    sample_emails = [
        "We'd like to schedule a 30-minute phone interview with you. Please let me know your availability this week.",
        "Thank you for your application. We have received it and will review your materials shortly.",
        "Can you join us for a video call tomorrow at 2 PM? I'll send you the Zoom link.",
        "Please verify your email address by clicking the link below."
    ]
    
    predictions = classifier.predict(sample_emails)
    
    for i, pred in enumerate(predictions):
        print(f"\nEmail {i+1}: {sample_emails[i][:60]}...")
        print(f"Prediction: {pred['is_interview']}")
        print(f"Confidence: {pred['confidence']:.3f}")
        print(f"Interview Probability: {pred['interview_probability']:.3f}")


if __name__ == "__main__":
    train_and_evaluate_model()