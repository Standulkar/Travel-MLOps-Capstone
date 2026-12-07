import os
from pathlib import Path

import joblib
from flask import Flask, Response, jsonify, request

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "Classification_model.joblib"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.70"))
MAX_BATCH = 1000

model = joblib.load(MODEL_PATH)

app = Flask(__name__)

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Gender Classifier</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f4f6f8; margin: 0; padding: 40px 16px; }
    .card { max-width: 460px; margin: 0 auto; background: #fff; padding: 28px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,.1); }
    h1 { margin: 0 0 6px; font-size: 22px; }
    p.sub { margin: 0 0 20px; color: #555; font-size: 14px; }
    input { width: 100%; padding: 10px; font-size: 16px; border: 1px solid #bbb; border-radius: 6px; box-sizing: border-box; }
    button { margin-top: 12px; width: 100%; padding: 11px; font-size: 16px; background: #2563eb; color: #fff; border: 0; border-radius: 6px; cursor: pointer; }
    button:disabled { background: #93b4f5; cursor: wait; }
    #result { margin-top: 20px; padding: 14px; border-radius: 6px; display: none; font-size: 16px; }
    .ok { background: #e8f5e9; border: 1px solid #81c784; }
    .warn { background: #fff8e1; border: 1px solid #ffca28; }
    .err { background: #fdecea; border: 1px solid #e57373; }
    .note { margin-top: 20px; font-size: 12px; color: #777; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Gender Classifier</h1>
    <p class="sub">Enter a full name. The model uses the first name only.</p>
    <input id="name" type="text" placeholder="e.g. Anna Rodriguez" maxlength="100" autofocus>
    <button id="btn">Predict</button>
    <div id="result"></div>
    <p class="note">This is a statistical guess from a name, not a fact about a person. Accuracy on unseen names is roughly 75%.</p>
  </div>

  <script>
    const input = document.getElementById("name");
    const btn = document.getElementById("btn");
    const result = document.getElementById("result");

    function show(cls, text) {
      result.className = cls;
      result.textContent = text;
      result.style.display = "block";
    }

    async function predict() {
      const name = input.value.trim();
      if (!name) { show("err", "Please enter a name."); return; }
      btn.disabled = true;
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: name })
        });
        const data = await res.json();
        if (!res.ok) { show("err", data.error || "Something went wrong."); return; }
        const pct = Math.round(data.confidence * 100);
        let text = "Predicted gender: " + data.gender + " (confidence " + pct + "%)";
        if (data.low_confidence) {
          text += " - low confidence, treat this as uncertain.";
          show("warn", text);
        } else {
          show("ok", text);
        }
      } catch (e) {
        show("err", "Could not reach the server.");
      } finally {
        btn.disabled = false;
      }
    }

    btn.addEventListener("click", predict);
    input.addEventListener("keydown", function (e) { if (e.key === "Enter") predict(); });
  </script>
</body>
</html>
"""


def first_name_of(full_name):
    if not isinstance(full_name, str) or not full_name.strip():
        raise ValueError("name must be a non-empty string")
    return full_name.strip().split()[0].lower()


def predict_one(full_name):
    first = first_name_of(full_name)
    proba = model.predict_proba([first])[0]
    idx = int(proba.argmax())
    conf = round(float(proba[idx]), 2)
    return {
        "name": full_name,
        "first_name": first,
        "gender": str(model.classes_[idx]),
        "confidence": conf,
        "low_confidence": conf < CONF_THRESHOLD,
    }


@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "name" not in data:
        return jsonify(error='JSON body with a "name" field is required'), 400
    try:
        return jsonify(predict_one(data["name"]))
    except ValueError as e:
        return jsonify(error=str(e)), 422


@app.post("/predict-batch")
def predict_batch():
    data = request.get_json(silent=True)
    names = data.get("names") if isinstance(data, dict) else None
    if not isinstance(names, list) or not names:
        return jsonify(error='JSON body with a non-empty "names" list is required'), 400
    if len(names) > MAX_BATCH:
        return jsonify(error=f"max {MAX_BATCH} names per request"), 413
    try:
        return jsonify([predict_one(n) for n in names])
    except ValueError as e:
        return jsonify(error=str(e)), 422


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5001")))