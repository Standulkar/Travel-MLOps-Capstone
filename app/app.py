
import os
import joblib
import pandas as pd

from flask import Flask, request, jsonify, render_template_string

# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "artifacts",
    "flight_price_random_forest.joblib"
)

flight_model = joblib.load(MODEL_PATH)

print("Flight Price Random Forest model loaded successfully!")


# ============================================================
# 2. INITIALIZE FLASK
# ============================================================

app = Flask(__name__)


# ============================================================
# 3. HOMEPAGE - FLIGHT PRICE PREDICTION UI
# ============================================================

@app.route("/", methods=["GET"])
def home():

    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Flight Price Predictor</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">

        <style>
            * { box-sizing: border-box; }

            body {
                font-family: Arial, sans-serif;
                background: #f3f6fa;
                margin: 0;
                padding: 30px 15px;
                color: #263445;
            }

            .container {
                max-width: 700px;
                margin: 30px auto;
                background: white;
                padding: 35px;
                border-radius: 14px;
                box-shadow: 0 5px 20px rgba(0,0,0,0.08);
            }

            h1 {
                text-align: center;
                color: #174b78;
            }

            .subtitle {
                text-align: center;
                color: #6b7280;
                margin-bottom: 30px;
            }

            .grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
            }

            label {
                display: block;
                font-weight: bold;
                font-size: 14px;
                margin-bottom: 8px;
            }

            input {
                width: 100%;
                padding: 12px;
                border: 1px solid #d1d5db;
                border-radius: 7px;
                font-size: 14px;
            }

            button {
                width: 100%;
                padding: 14px;
                margin-top: 28px;
                background: #1769aa;
                color: white;
                border: none;
                border-radius: 7px;
                font-size: 16px;
                font-weight: bold;
                cursor: pointer;
            }

            button:disabled {
                opacity: 0.7;
                cursor: not-allowed;
            }

            .result {
                display: none;
                margin-top: 25px;
                padding: 20px;
                background: #eaf7ef;
                border-radius: 8px;
                text-align: center;
            }

            .price {
                font-size: 28px;
                font-weight: bold;
                color: #176b45;
            }

            .error {
                color: #c62828;
                text-align: center;
                margin-top: 20px;
            }

            .footer {
                text-align: center;
                color: #9ca3af;
                font-size: 12px;
                margin-top: 25px;
            }

            @media(max-width: 550px) {
                .grid { grid-template-columns: 1fr; }
                .container { padding: 22px; }
            }
        </style>
    </head>

    <body>
        <div class="container">

            <h1>Flight Price Predictor</h1>

            <p class="subtitle">
                Enter your flight details to estimate the ticket price.
            </p>

            <form id="predictionForm">

                <div class="grid">

                    <div>
                        <label>Origin</label>
                        <input id="from" placeholder="Florianopolis (SC)" required>
                    </div>

                    <div>
                        <label>Destination</label>
                        <input id="to" placeholder="Salvador (BH)" required>
                    </div>

                    <div>
                        <label>Flight Type</label>
                        <input id="flightType" placeholder="First Class" required>
                    </div>

                    <div>
                        <label>Agency</label>
                        <input id="agency" placeholder="Rainbow" required>
                    </div>

                    <div>
                        <label>Distance</label>
                        <input id="distance" type="number" step="any" min="0" required>
                    </div>

                    <div>
                        <label>Year</label>
                        <input id="year" type="number" required>
                    </div>

                    <div>
                        <label>Month</label>
                        <input id="month" type="number" min="1" max="12" required>
                    </div>

                </div>

                <button type="submit" id="predictButton">
                    Predict Flight Price
                </button>

            </form>

            <div class="result" id="result">
                <h3>Predicted Flight Price</h3>
                <div class="price" id="predictedPrice"></div>
                <p>Random Forest Model | Version 1</p>
            </div>

            <div class="error" id="error"></div>

            <div class="footer">
                Powered by Flask, MLflow and Random Forest Regression
            </div>

        </div>

        <script>
            document.getElementById("predictionForm")
            .addEventListener("submit", async function(event) {

                event.preventDefault();

                const button = document.getElementById("predictButton");
                const resultBox = document.getElementById("result");
                const errorBox = document.getElementById("error");

                resultBox.style.display = "none";
                errorBox.innerText = "";

                button.disabled = true;
                button.innerText = "Predicting...";

                const data = {
                    "from": document.getElementById("from").value.trim(),
                    "to": document.getElementById("to").value.trim(),
                    "flightType": document.getElementById("flightType").value.trim(),
                    "agency": document.getElementById("agency").value.trim(),
                    "distance": Number(document.getElementById("distance").value),
                    "year": Number(document.getElementById("year").value),
                    "month": Number(document.getElementById("month").value)
                };

                try {

                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json"
                        },
                        body: JSON.stringify(data)
                    });

                    const result = await response.json();

                    if (!response.ok) {
                        throw new Error(result.error || "Prediction failed");
                    }

                    document.getElementById("predictedPrice").innerText =
                        result.predicted_flight_price;

                    resultBox.style.display = "block";

                } catch(error) {

                    errorBox.innerText = error.message;

                } finally {

                    button.disabled = false;
                    button.innerText = "Predict Flight Price";

                }
            });
        </script>

    </body>
    </html>
    """

    return render_template_string(html)


# ============================================================
# 4. PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "A valid JSON object is required"}), 400

        required_features = [
            "from", "to", "flightType", "distance",
            "agency", "year", "month"
        ]

        missing_features = [
            feature for feature in required_features
            if feature not in data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing required features",
                "missing_features": missing_features
            }), 400

        input_data = pd.DataFrame([{
            feature: data[feature] for feature in required_features
        }])

        for feature in ["distance", "year", "month"]:
            input_data[feature] = pd.to_numeric(
                input_data[feature], errors="raise"
            )

        if input_data[["distance", "year", "month"]].isna().any().any():
            return jsonify({"error": "Numerical values cannot be empty"}), 400

        if input_data["distance"].iloc[0] <= 0:
            return jsonify({"error": "Distance must be greater than zero"}), 400

        if not 1 <= input_data["month"].iloc[0] <= 12:
            return jsonify({"error": "Month must be between 1 and 12"}), 400

        prediction = flight_model.predict(input_data)

        return jsonify({
            "predicted_flight_price": round(float(prediction[0]), 2),
            "model": "Flight_Price_Random_Forest",
            "version": "1"
        })

    except (TypeError, ValueError) as e:

        return jsonify({"error": str(e)}), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({"error": "Internal prediction error"}), 500


# ============================================================
# 5. START APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
