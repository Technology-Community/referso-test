"""
Email Interview Prediction Models
Text classification models to predict if an email is interview-related
"""
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import re
import os
from pathlib import Path


class EmailTextPreprocessor:
    """Preprocesses email text for classification"""
    
    def __init__(self):
        self.interview_keywords = [
            'interview', 'schedule', 'call', 'meet', 'chat', 'screen', 'conversation',
            'zoom', 'teams', 'calendar', 'appointment', 'availability', 'book',
            'slot', 'time', 'phone', 'video', 'panel', 'recruiter', 'hiring'
        ]
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize email text"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', ' ', text)
        
        return text
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract manual features from email text"""
        text_lower = text.lower()
        
        features = {
            'keyword_count': sum(1 for keyword in self.interview_keywords if keyword in text_lower),
            'has_schedule_words': float(any(word in text_lower for word in ['schedule', 'book', 'calendar', 'appointment'])),
            'has_time_words': float(any(word in text_lower for word in ['time', 'slot', 'available', 'window'])),
            'has_meeting_words': float(any(word in text_lower for word in ['zoom', 'teams', 'meet', 'call', 'chat'])),
            'text_length': len(text),
            'sentence_count': len([s for s in text.split('.') if s.strip()])
        }
        
        return features


class InterviewEmailClassifier:
    """Binary classifier to predict if email is interview-related using Random Forest"""
    
    def __init__(self):
        self.model_type = 'random_forest'
        self.preprocessor = EmailTextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
    
    def prepare_features(self, texts: List[str]) -> np.ndarray:
        """Prepare feature matrix from text data"""
        # Clean texts
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # TF-IDF features
        tfidf_features = self.vectorizer.transform(cleaned_texts)
        
        # Manual features
        manual_features = []
        for text in cleaned_texts:
            features = self.preprocessor.extract_features(text)
            manual_features.append(list(features.values()))
        
        manual_features = np.array(manual_features)
        
        # Combine TF-IDF and manual features
        combined_features = np.hstack([tfidf_features.toarray(), manual_features])
        
        return combined_features
    
    def train(self, texts: List[str], labels: List[str], test_size: float = 0.2) -> Dict[str, float]:
        """Train the classifier and return performance metrics"""
        
        # Convert Yes/No labels to binary
        binary_labels = [1 if label.lower() == 'yes' else 0 for label in labels]
        
        # Split data
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            texts, binary_labels, test_size=test_size, random_state=42, stratify=binary_labels
        )
        
        # Fit vectorizer on training data
        cleaned_train_texts = [self.preprocessor.clean_text(text) for text in X_train_text]
        self.vectorizer.fit(cleaned_train_texts)
        
        # Prepare features
        X_train = self.prepare_features(X_train_text)
        X_test = self.prepare_features(X_test_text)
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'test_accuracy': accuracy_score(y_test, test_pred),
            'classification_report': classification_report(y_test, test_pred),
            'confusion_matrix': confusion_matrix(y_test, test_pred).tolist()
        }
        
        return metrics
    
    def predict(self, texts: List[str]) -> List[Dict[str, any]]:
        """Predict if emails are interview-related"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        features = self.prepare_features(texts)
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        results = []
        for i, text in enumerate(texts):
            results.append({
                'email_body': text,
                'is_interview': 'Yes' if predictions[i] == 1 else 'No',
                'confidence': float(max(probabilities[i])),
                'interview_probability': float(probabilities[i][1])
            })
        
        return results
    
    def predict_single(self, email_text: str) -> Dict[str, any]:
        """Predict for a single email"""
        return self.predict([email_text])[0]
    
    def save_model(self, filepath: str):
        """Save trained model to file"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'preprocessor': self.preprocessor,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, filepath: str):
        """Load trained model from file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        classifier = cls()  # No arguments needed now
        classifier.model = model_data['model']
        classifier.vectorizer = model_data['vectorizer']
        classifier.preprocessor = model_data['preprocessor']
        classifier.is_trained = model_data['is_trained']
        
        return classifier


def load_training_data(data_path: str) -> Tuple[List[str], List[str]]:
    """Load training data from CSV file"""
    df = pd.read_csv(data_path)
    
    # Ensure we have the expected columns
    if 'Body' not in df.columns or 'is_interview' not in df.columns:
        raise ValueError("CSV must contain 'Body' and 'is_interview' columns")
    
    # Filter out any empty or null entries
    df = df.dropna(subset=['Body', 'is_interview'])
    
    texts = df['Body'].tolist()
    labels = df['is_interview'].tolist()
    
    return texts, labels