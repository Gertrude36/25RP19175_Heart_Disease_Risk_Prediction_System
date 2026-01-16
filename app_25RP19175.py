from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
import sys
import traceback

# ===============================
# Flask App Initialization
# ===============================
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# ===============================
# Deployment Folder & Files
# ===============================
DEPLOYMENT_DIR = "deployment"

try:
    # Check if deployment folder exists
    if not os.path.exists(DEPLOYMENT_DIR):
        raise FileNotFoundError(f"Deployment directory '{DEPLOYMENT_DIR}' not found!")

    # Get model file (either .pkl or .joblib)
    model_files = [f for f in os.listdir(DEPLOYMENT_DIR) if f.endswith(('.pkl', '.joblib'))]
    if not model_files:
        raise FileNotFoundError("No model file (.pkl or .joblib) found in deployment directory")

    MODEL_PATH = os.path.join(DEPLOYMENT_DIR, model_files[0])
    FEATURES_PATH = os.path.join(DEPLOYMENT_DIR, "feature_columns.txt")
    CLASSES_PATH = os.path.join(DEPLOYMENT_DIR, "class_names.txt")

    # Load model
    print(f"Loading model from: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")

    # Load feature columns
    print(f"Loading feature columns from: {FEATURES_PATH}")
    with open(FEATURES_PATH, "r") as f:
        feature_columns = [line.strip() for line in f.readlines()]
    print(f"Features loaded: {len(feature_columns)} features")

    # Load class names
    print(f"Loading class names from: {CLASSES_PATH}")
    with open(CLASSES_PATH, "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    print(f"Classes loaded: {class_names}")

except Exception as e:
    print(f"\nERROR during deployment setup: {e}")
    traceback.print_exc()
    sys.exit(1)

# ===============================
# Health Check Endpoint
# ===============================
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Heart Disease Prediction API is running!",
        "endpoints": {
            "health": "/",
            "predict": "/api/predict"
        },
        "model_info": {
            "features": len(feature_columns),
            "classes": class_names
        }
    })

# ===============================
# Prediction Endpoint
# ===============================
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                "error": "No data provided",
                "message": "Please send JSON data with patient parameters"
            }), 400
        
        print(f"\n Received prediction request")
        
        # Create DataFrame with the received data
        input_df = pd.DataFrame([data])
        
        # Ensure columns are in the correct order
        input_df = input_df[feature_columns]
        
        print(f" Input DataFrame shape: {input_df.shape}")
        
        # Get probability scores first (this is the most reliable)
        probabilities = model.predict_proba(input_df)[0]
        
        # Get the index of the highest probability - THIS IS THE KEY FIX
        predicted_class_idx = int(np.argmax(probabilities))
        
        # Get the class name using the correct index
        predicted_class_name = class_names[predicted_class_idx]
        
        # Get confidence (the probability of the predicted class)
        confidence = float(probabilities[predicted_class_idx])
        
        # Create class probabilities dictionary in the correct order
        class_probabilities = {}
        for idx, class_name in enumerate(class_names):
            class_probabilities[class_name] = float(probabilities[idx])
        
        # Prepare response
        response = {
            "predicted_class": predicted_class_idx,
            "predicted_class_name": predicted_class_name,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
            "all_classes": class_names,  # Added for frontend reference
            "input_data": data
        }
        
        print(f"Prediction: {predicted_class_name} (Index: {predicted_class_idx})")
        print(f"Confidence: {confidence:.2%}")
        print(f"All Probabilities:")
        for class_name, prob in class_probabilities.items():
            print(f"   - {class_name}: {prob:.2%}")
        
        return jsonify(response), 200
        
    except KeyError as e:
        error_msg = f"Missing required feature: {str(e)}"
        print(f"Error: {error_msg}")
        return jsonify({
            "error": "Missing feature",
            "message": error_msg,
            "required_features": feature_columns
        }), 400
        
    except Exception as e:
        error_msg = str(e)
        print(f"Prediction error: {error_msg}")
        traceback.print_exc()
        return jsonify({
            "error": "Prediction failed",
            "message": error_msg
        }), 500

# ===============================
# Error Handlers
# ===============================
@app.errorhandler(404)
def not_found(e):
    return jsonify({
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist",
        "available_endpoints": ["/", "/api/predict"]
    }), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        "error": "Internal server error",
        "message": str(e)
    }), 500

# ===============================
# Run Server
# ===============================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🫀 HEART DISEASE PREDICTION API")
    print("="*60)
    print(f"Model File:     {os.path.basename(MODEL_PATH)}")
    print(f"Features:       {len(feature_columns)}")
    print(f"Classes:        {class_names}")
    print(f"Server URL:     http://127.0.0.1:5000")
    print(f"Predict API:    http://127.0.0.1:5000/api/predict")
    print("="*60)
    print("\nServer is ready! Open your HTML file in a browser.")
    print("\n")
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)