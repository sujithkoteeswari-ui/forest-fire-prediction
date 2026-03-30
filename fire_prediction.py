# Forest Fire Risk Prediction using NASA MODIS CSV Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ===============================
# 1. Load MODIS Dataset
# ===============================
data = pd.read_csv("modis_2024_India.csv")

print("Dataset Preview:")
print(data.head())

# ===============================
# 2. Select Required Columns
# ===============================
# brightness = temperature indicator
# confidence = fire probability
data = data[['brightness', 'confidence']]

# Rename for clarity
data.rename(columns={
    'brightness': 'Temperature',
    'confidence': 'Confidence'
}, inplace=True)

# ===============================
# 3. Feature Engineering
# ===============================
# Simulated Humidity (lower humidity → higher fire risk)
data['Humidity'] = 100 - (data['Temperature'] - data['Temperature'].min()) * 0.5

# NDVI approximation from confidence
data['NDVI'] = data['Confidence'] / 100

# ===============================
# 4. Create Fire Risk Labels
# ===============================
def classify_fire_risk(temp):
    if temp >= 350:
        return "High"
    elif temp >= 320:
        return "Medium"
    else:
        return "Low"

data['FireRisk'] = data['Temperature'].apply(classify_fire_risk)

print("\nProcessed Dataset:")
print(data.head())

# ===============================
# 5. Prepare Data for ML
# ===============================
X = data[['Temperature', 'Humidity', 'NDVI']]
y = data['FireRisk']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ===============================
# 6. Train Model
# ===============================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ===============================
# 7. Evaluate Model
# ===============================
y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ===============================
# 8. Predict New Area Fire Risk
# ===============================
new_area = pd.DataFrame({
    'Temperature': [360],
    'Humidity': [30],
    'NDVI': [0.85]
})

prediction = model.predict(new_area)
print("Predicted Fire Risk Zone:", prediction[0])

# ===============================
# 9. Feature Importance
# ===============================
plt.bar(X.columns, model.feature_importances_)
plt.title("Feature Importance - Forest Fire Prediction")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()