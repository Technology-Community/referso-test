#!/bin/bash

# =============================================================================
# Startup Script for AI Email Classification API
# Automatically trains model and starts the FastAPI server
# =============================================================================

set -e  # Exit on any error

echo "🚀 Starting AI Email Classification API..."

# Change to app directory
cd /app

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p app/ai_module/trained_models
mkdir -p logs

# Check if model already exists
MODEL_FILE="/app/app/ai_module/trained_models/interview_classifier.pkl"

if [ -f "$MODEL_FILE" ]; then
    echo "✅ Model already exists at: $MODEL_FILE"
    echo "🔄 Skipping training (model found)"
else
    echo "🤖 Training AI model (first time setup)..."
    echo "📊 This may take a few minutes..."
    
    # Train the model
    python app/ai_module/train_model.py
    
    if [ $? -eq 0 ]; then
        echo "✅ Model training completed successfully!"
    else
        echo "❌ Model training failed!"
        exit 1
    fi
fi

# Verify model exists
if [ -f "$MODEL_FILE" ]; then
    echo "✅ Model verified and ready for predictions"
else
    echo "❌ Model file not found after training!"
    exit 1
fi

# Test model with a quick prediction
echo "🧪 Testing model with sample prediction..."
python -c "
try:
    from app.ai_module.service import predict_email_interview
    result = predict_email_interview('We would like to schedule an interview with you.')
    print(f'✅ Model test successful - Prediction: {result[\"is_interview\"]} (confidence: {result[\"confidence\"]:.2f})')
except Exception as e:
    print(f'❌ Model test failed: {str(e)}')
    exit(1)
"

if [ $? -eq 0 ]; then
    echo "🎉 AI Email Classification system is ready!"
else
    echo "❌ Model test failed!"
    exit 1
fi

# Start the FastAPI server
echo "🌐 Starting FastAPI server..."
echo "📖 API Documentation will be available at: http://localhost:8080/docs"
echo "🤖 Email Classification API: http://localhost:8080/v1/email-classification/"

exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload