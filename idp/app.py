from flask import Flask, render_template, request
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "heart_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form["age"])
        chol = float(request.form["cholesterol"])
        hr = float(request.form["heartrate"])
        bmi = float(request.form["bmi"])
        stress = float(request.form["stress"])

        data = np.array([[age, chol, hr, bmi, stress]])
        scaled = scaler.transform(data)

        # 🔍 Get prediction + probability
        prediction = model.predict(scaled)[0]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(scaled)[0][1]  # probability of high risk
        else:
            prob = 0.0

        # 🎯 Better result display
        if prob > 0.5:
            result = f"⚠️ High Risk ({prob*100:.2f}%)"
        else:
            result = f"✅ Low Risk ({(1-prob)*100:.2f}%)"

        print("DEBUG -> Prediction:", prediction, "Probability:", prob)

        # 📊 Create graph
        labels = ['Age', 'Chol', 'HR', 'BMI', 'Stress']
        values = [age, chol, hr, bmi, stress]

        plt.figure()
        plt.bar(labels, values)
        plt.title("Patient Data")

        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        plt.close()

        graph_url = base64.b64encode(img.getvalue()).decode()

        return render_template(
            "result.html",
            result=result,
            graph=graph_url
        )

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)