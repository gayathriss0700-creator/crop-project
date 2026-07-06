from flask import Flask, render_template, request, redirect, url_for
import matplotlib.pyplot as plt
import os
from model import predict_all

app = Flask(__name__)

# ---------------- LOGIN ----------------
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        if request.form['user'] == "admin" and request.form['pass'] == "1234":
            return redirect(url_for('index'))
        else:
            return "Invalid Login"
    return render_template('login.html')

@app.route('/index')
def index():
    return render_template('index.html')

# ---------------- HOME ----------------
@app.route('/')
def home():
    return render_template('login.html')

# ---------------- PREDICT ----------------
@app.route('/predict', methods=['POST'])
def predict():

    N = float(request.form['N'])
    P = float(request.form['P'])
    K = float(request.form['K'])
    temp = float(request.form['temperature'])
    hum = float(request.form['humidity'])
    ph = float(request.form['ph'])
    rain = float(request.form['rainfall'])

    # Call model
    crop, predicted_yield, soil, fert, profit, features, importance, accuracy, suitability = predict_all(
        N, P, K, temp, hum, ph, rain
    )

    # Graph
    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure()
    plt.bar(features, importance)
    plt.title("Feature Importance")
    plt.savefig("static/graph.png")
    plt.close()

    return render_template('index.html',
                           crop=crop,
                           yield_val=predicted_yield,
                           soil=soil,
                           fert=fert,
                           profit=profit,
                           accuracy=accuracy,
                           suitability=suitability)

if __name__ == "__main__":
    app.run(debug=True)