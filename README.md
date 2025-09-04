# Email Interview Classification API

AI-powered REST API that classifies emails as interview-related or not using Random Forest machine learning.

## 🚀 Quick Start

### Prerequisites
- Docker and Docker Compose
- Make

### 1. Install & Run
```bash
# Clone the repository
git clone <repository-url>
cd referso-test

# Build, train model, and start API (one command)
make up
```

**That's it!** The API will be available at:
- **API**: http://localhost:8080
- **API Docs**: http://localhost:8080/docs
- **ReDoc**: http://localhost:8080/redoc

### 2. Test the API
```bash
# Test interview email
curl -X POST "http://localhost:8080/v1/email-classification/predict" \
  -H "Content-Type: application/json" \
  -d '{"email_body": "Can we schedule an interview with you next week?"}'

# Test non-interview email  
curl -X POST "http://localhost:8080/v1/email-classification/predict" \
  -H "Content-Type: application/json" \
  -d '{"email_body": "Please verify your email address."}'
```

**Expected Response:**
```json
{
  "is_interview": "Yes"
}
```

## 📋 Commands

### Development
```bash
make up        # Start API (auto-trains model if needed)
make down      # Stop services
make restart   # Restart services
make logs      # View logs
make shell     # Access container shell
```

### Model Training
```bash
make ai-train  # Manually train model
```

### Testing
```bash
make test      # Run unit tests
make test-cov  # Run unit tests with coverage report
make test-all  # Run comprehensive test suite (unit + e2e)
```

## 🔄 Retrain with Your Own Data

### Step 1: Prepare CSV File
Create a CSV file with this exact format:
```csv
Body,is_interview
"Can we schedule an interview?",Yes
"Please verify your email.",No
"We'd like to interview you next week.",Yes
```

**Requirements:**
- Column names: `Body` and `is_interview`
- Values: `Yes` for interview emails, `No` for non-interview
- Minimum 20-50 samples recommended

### Step 2: Replace Training Data
```bash
# Copy your CSV to the container
docker cp your_data.csv referso-test_python:/app/app/ai_module/data/Interview_vs_Non-Interview_Training_Emails__100_rows_.csv

# Retrain the model
make ai-train

# Restart API to load new model
make restart
```

### Alternative: Custom CSV Path
```bash
# Access container
make shell

# Train with custom CSV path
cd /app
python -c "
from app.ai_module.models import InterviewEmailClassifier, load_training_data
texts, labels = load_training_data('/path/to/your/data.csv')
classifier = InterviewEmailClassifier()
classifier.train(texts, labels)
classifier.save_model('app/ai_module/trained_models/interview_classifier.pkl')
print('Model retrained successfully!')
"

# Exit and restart
exit
make restart
```

## 🛠️ Technology

- **Framework**: FastAPI
- **ML Model**: Random Forest (scikit-learn)
- **Features**: TF-IDF + Manual keyword extraction
- **Deployment**: Docker + Docker Compose
- **Performance**: 100% test accuracy on provided dataset

## 📊 Model Details

**Training Data**: 120 email samples (45 interview, 75 non-interview)
**Features**:
- TF-IDF vectorization (5000 features, 1-2 gram)
- Keyword counting (interview, schedule, call, etc.)
- Text length and structure analysis

**Accuracy**: 100% on test set

## 🔍 API Endpoint

**URL**: `POST /v1/email-classification/predict`

**Request**:
```json
{
  "email_body": "Your email content here"
}
```

**Response**:
```json
{
  "is_interview": "Yes"
}
```

## 🩺 Health Check

```bash
curl http://localhost:8080/health-check
```

## 📝 Logs & Debugging

```bash
# View API logs
make logs

# Access container for debugging
make shell

# Check model files
ls app/ai_module/trained_models/
```

---

**Ready to classify emails with AI! 🤖**