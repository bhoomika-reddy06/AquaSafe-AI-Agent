from flask import Flask, render_template, request
import numpy as np
import pickle
import os
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

app = Flask(__name__)

# Database config
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///water_data.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# Load model
model = pickle.load(open("water_model.pkl", "rb"))

# Database table
class WaterData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    ph = db.Column(db.Float)
    turbidity = db.Column(db.Float)
    conductivity = db.Column(db.Float)
    result = db.Column(db.String(50))
    time = db.Column(db.DateTime, default=datetime.utcnow)

# Create DB
with app.app_context():
    db.create_all()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    prediction_class = ""

    if request.method == "POST":
        ph = float(request.form["ph"])
        turbidity = float(request.form["turbidity"])
        conductivity = float(request.form["conductivity"])

        features = np.array([[ph, turbidity, conductivity]])
        result = model.predict(features)[0]

        if result == 0:
            prediction = "SAFE"
            prediction_class = "safe"
        elif result == 1:
            prediction = "MODERATELY UNSAFE"
            prediction_class = "moderate"
        else:
            prediction = "UNSAFE"
            prediction_class = "unsafe"

        # Save to database
        record = WaterData(
            ph=ph,
            turbidity=turbidity,
            conductivity=conductivity,
            result=prediction
        )
        db.session.add(record)
        db.session.commit()

    return render_template(
        "index.html",
        prediction=prediction,
        prediction_class=prediction_class
    )

@app.route("/history")
def history():
    data = WaterData.query.order_by(WaterData.time.desc()).all()
    return render_template("history.html", data=data)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005, debug=True)
