from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", 
    "Population", "AveOccup", "Latitude", "Longitude"
]

app = Flask(__name__, template_folder="templates")

# Load model safely
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: Model file not found at {MODEL_PATH}")

@app.get("/health")
def health():
    return {"ok": True, "model_loaded": model is not None, "features": FEATURES}

@app.post("/predict")
def predict_api():
    if not model:
        return jsonify(error="Model not loaded"), 500
        
    data = request.get_json(silent=True) or {}
    x = data.get("features")
    
    if not x or len(x) != len(FEATURES):
        return jsonify(error=f"Expected {len(FEATURES)} features: {FEATURES}"), 400
    
    try:
        X = np.array([x], dtype=float)
        yhat = model.predict(X).tolist()[0]
        return jsonify(prediction=yhat)
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/", methods=["GET", "POST"])
def main():
    prediction = None
    error = None
    
    if request.method == "POST":
        if not model:
            error = "Model is not currently loaded."
        else:
            try:
                # Extract features from form in correct order
                vals = [float(request.form.get(f)) for f in FEATURES]
                X = np.array([vals])
                prediction = model.predict(X).tolist()[0]
            except ValueError:
                error = "Invalid input. Please enter numbers for all fields."
            except Exception as e:
                error = f"Prediction error: {str(e)}"

    return render_template("main.html", features=FEATURES, prediction=prediction, error=error)

if __name__ == "__main__":
    # Ensure templates directory exists
    os.makedirs(os.path.join(BASE_DIR, "templates"), exist_ok=True)
    app.run(debug=True, port=5000)