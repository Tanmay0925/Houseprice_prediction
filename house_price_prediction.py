# house_price_prediction.py
# Author: Tanmay0925 (GitHub)
# Description: Predicting house prices using Linear Regression on real estate data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib

data = pd.read_csv(r'E:\project\house_price_prediction\data\house_prices.csv')
print("Preview:\n", data.head())

data = data.ffill()

# Convert Carpet Area
def convert_area(value):
    if isinstance(value, str):
        value = value.lower().replace(' ', '')
        if 'sqft' in value:
            return float(value.replace('sqft', ''))
        elif 'sqm' in value:
            return float(value.replace('sqm', '')) * 10.764
    return np.nan

data['Carpet Area'] = data['Carpet Area'].apply(convert_area)

# Convert Amount(in rupees)
def convert_amount(value):
    value = str(value).replace(' ', '')
    if 'Cr' in value or 'cr' in value:
        return float(value.replace('Cr', '').replace('cr', '')) * 10000000
    elif 'Lac' in value or 'lac' in value:
        return float(value.replace('Lac', '').replace('lac', '')) * 100000
    else:
        return np.nan

data['Amount(in rupees)'] = data['Amount(in rupees)'].apply(convert_amount)

# Clean Bathroom column
def clean_bathroom(value):
    if isinstance(value, str):
        value = value.replace('+', '').replace('>', '').strip()
    try:
        return float(value)
    except:
        return np.nan

data['Bathroom'] = data['Bathroom'].apply(clean_bathroom)

# Drop rows with missing key values
data = data.dropna(subset=['Amount(in rupees)', 'Carpet Area', 'Bathroom'])

X = data[['Carpet Area', 'Bathroom']]
y = data['Amount(in rupees)']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nR2 Score:", round(r2_score(y_test, y_pred), 3))
print("MSE:", round(mean_squared_error(y_test, y_pred), 2))

results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\nSample Predictions:\n", results.head())

plt.scatter(y_test, y_pred, alpha=0.7, color='royalblue')
plt.xlabel('Actual Price (₹)')
plt.ylabel('Predicted Price (₹)')
plt.title('Actual vs Predicted House Prices')
plt.show()

joblib.dump(model, 'house_price_model.pkl')
print("\nModel saved as house_price_model.pkl")
