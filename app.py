import os
import json
import subprocess
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from mlProject.pipeline.prediction import PredictionPipeline


DATASET_PATH = "data/winequality-red.csv"
app = Flask(__name__)


@app.route('/', methods=['GET'])
def homePage():
    return render_template("index.html")


@app.route('/train', methods=['GET'])
def training():
    result = subprocess.run(
        ["python", "main.py"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        return "Training Successful!"
    else:
        return f"Training Failed:\n{result.stderr}", 500


@app.route('/predict', methods=['POST', 'GET'])
def index():
    if request.method == 'POST':
        try:
            data = [float(request.form[field]) for field in [
                'fixed_acidity', 'volatile_acidity', 'citric_acid',
                'residual_sugar', 'chlorides', 'free_sulfur_dioxide',
                'total_sulfur_dioxide', 'density', 'pH', 'sulphates', 'alcohol'
            ]]
            data = np.array(data).reshape(1, 11)

            obj = PredictionPipeline()
            predict = obj.predict(data)
            score = round(float(predict[0]), 1)

            return render_template('results.html', prediction=score)

        except Exception as e:
            print('The Exception message is: ', e)
            return 'something is wrong'

    else:
        return render_template('index.html')


@app.route('/metrics', methods=['GET'])
def metrics():
    metrics_path = "artifacts/model_evaluation/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No metrics found. Train the model first."}), 404


@app.route('/random-sample', methods=['GET'])
def random_sample():
    if not os.path.exists(DATASET_PATH):
        return jsonify({"error": "Dataset not found"}), 404
    df = pd.read_csv(DATASET_PATH)
    row = df.sample(1).iloc[0]
    quality = int(row["quality"])
    row = row.drop("quality")
    # Map column names to form field IDs
    field_map = {
        "fixed acidity": "fixed_acidity", "volatile acidity": "volatile_acidity",
        "citric acid": "citric_acid", "residual sugar": "residual_sugar",
        "chlorides": "chlorides", "free sulfur dioxide": "free_sulfur_dioxide",
        "total sulfur dioxide": "total_sulfur_dioxide", "density": "density",
        "pH": "pH", "sulphates": "sulphates", "alcohol": "alcohol"
    }
    result = {field_map[k]: round(float(v), 4) for k, v in row.items()}
    result["_quality"] = quality
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)