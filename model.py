import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("Crop_recommendation.csv")

# Add yield column (demo)
data["yield"] = np.random.uniform(2, 5, len(data))

# Features & target
X = data.drop(["label", "yield"], axis=1)
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train crop model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)

# Train yield model
yield_model = RandomForestRegressor()
yield_model.fit(X, data["yield"])


# 🔥 MAIN FUNCTION
def predict_all(N, P, K, temp, hum, ph, rain):

    sample = pd.DataFrame([[N,P,K,temp,hum,ph,rain]],
    columns=['N','P','K','temperature','humidity','ph','rainfall'])

    # Crop prediction
    crop = model.predict(sample)[0]

    # Yield prediction
    predicted_yield = round(yield_model.predict(sample)[0], 2)

    # Soil health
    soil = []
    soil.append("Low N" if N < 50 else "Good N")
    soil.append("Low P" if P < 50 else "Good P")
    soil.append("Low K" if K < 50 else "Good K")

    # Fertilizer
    fert_map = {
        "rice":"Urea, DAP",
        "wheat":"DAP, Potash",
        "maize":"NPK",
        "cotton":"Potash",
        "banana":"Organic + Potash"
    }
    fert = fert_map.get(crop.lower(),"NPK")

    # Profit
    price = {"rice":20000,"wheat":18000,"maize":15000}
    profit = round(predicted_yield * price.get(crop.lower(),15000) - 5000,2)

    # Feature importance
    importance = model.feature_importances_
    features = ['N','P','K','temperature','humidity','ph','rainfall']

    # Suitability %
    probs = model.predict_proba(sample)[0]
    crops = model.classes_

    suitability = []
    for c, p in zip(crops, probs):
        suitability.append((c, round(p*100, 2)))

    return crop, predicted_yield, soil, fert, profit, features, importance, accuracy, suitability