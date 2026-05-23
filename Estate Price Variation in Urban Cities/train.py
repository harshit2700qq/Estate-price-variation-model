import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


df = pd.read_csv("train.csv")

print("Dataset Loaded Successfully")
print(df.head())


# Drop rows where target is missing
df = df.dropna(subset=["SalePrice"])

# Fill missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(df[col].median())

# Convert categorical to numbers (One-Hot Encoding)
df = pd.get_dummies(df)


X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))


joblib.dump(model, "model.pkl")
joblib.dump(X.columns, "columns.pkl")

print("\nModel and columns saved successfully ")