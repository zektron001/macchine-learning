import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

model         = bundle["model"]
scaler        = bundle["scaler"]
features      = bundle["features"]
model_name    = bundle["name"]
model_mae     = bundle["mae"]
model_r2      = bundle["r2"]
athletes_max  = bundle["athletes_max"]
prev_max      = bundle["prev_medals_max"]


def make_input(athletes, age, prev_medals):
    athletes_per_event = athletes / athletes_max
    momentum           = prev_medals / (prev_max + 1)
    row = np.array([[athletes, age, prev_medals, athletes_per_event, momentum]])
    if scaler is not None:
        row = scaler.transform(row)
    return row


@app.route("/")
def index():
    return render_template("index.html",
                           model_name=model_name,
                           model_mae=model_mae,
                           model_r2=model_r2)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    try:
        athletes    = float(data["athletes"])
        age         = float(data["age"])
        prev_medals = float(data["prev_medals"])
    except (KeyError, ValueError):
        return jsonify({"error": "Invalid input"}), 400

    X = make_input(athletes, age, prev_medals)
    pred = max(0, round(float(model.predict(X)[0])))
    return jsonify({"prediction": pred})


if __name__ == "__main__":
    app.run(debug=True)
