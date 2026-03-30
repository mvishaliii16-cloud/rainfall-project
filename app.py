from flask import Flask, request, render_template, jsonify, send_file
import pickle
import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score
from datetime import datetime

app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open('model.pkl', 'rb'))

# =========================
# LOAD DATASET
# =========================
data = pd.read_csv("dataset.csv")

X = data[['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']]
y = data['rain_tomorrow']

# =========================
# ACCURACY FIX
# =========================
y_pred = model.predict(X)
try:
    y_pred = (y_pred > 0.5).astype(int)
except:
    pass

accuracy = round(accuracy_score(y, y_pred) * 100, 2)

# =========================
# HISTORY
# =========================
history = []

# =========================
# HOME
# =========================
@app.route('/')
def home():
    return render_template('home.html', history=history)


# =========================
# PREDICT
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    temp = float(request.form.get('temp'))
    humidity = float(request.form.get('humidity'))
    wind = float(request.form.get('wind'))

    pred = model.predict(np.array([[temp, humidity, wind]]))[0]

    try:
        pred = int(pred > 0.5)
    except:
        pred = int(pred)

    result = "Rain" if pred == 1 else "No Rain"

    # 📅 DATE + TIME
    now = datetime.now()

    history.append({
        "temp": temp,
        "humidity": humidity,
        "wind": wind,
        "rain": result,
        "date": now.strftime("%d-%m-%Y"),
        "time": now.strftime("%H:%M:%S")
    })

    if len(history) > 10:
        history.pop(0)

    return render_template('home.html',
                           prediction=result,
                           temp=temp,
                           humidity=humidity,
                           wind=wind,
                           accuracy=accuracy,
                           history=history)


# =========================
# GRAPH PAGE
# =========================
@app.route('/graph')
def graph():
    return render_template('graph.html', history=history)


# =========================
# DOWNLOAD REPORT
# =========================
@app.route('/download')
def download():
    df = pd.DataFrame(history)
    file_path = "report.csv"
    df.to_csv(file_path, index=False)
    return send_file(file_path, as_attachment=True)


# =========================
# CHATBOT
# =========================
@app.route('/chat', methods=['POST'])
def chat():
    msg = request.json['message'].lower()

    if "rain" in msg:
        reply = "🌧 Rain depends on humidity!"
    elif "weather" in msg:
        reply = "🌤 Weather changes frequently!"
    else:
        reply = "😊 Ask about weather!"

    return jsonify({"reply": reply})


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)