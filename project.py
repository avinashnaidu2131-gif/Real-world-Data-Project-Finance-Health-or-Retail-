# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# CREATE OUTPUT FOLDER
# -----------------------------
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('data/stock_data.csv')

print("\nFirst 5 rows:\n", df.head())

# -----------------------------
# DATA CLEANING
# -----------------------------
df = df.dropna()

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# -----------------------------
# EDA VISUALIZATION
# -----------------------------

# Stock price trend
plt.figure()
plt.plot(df['Date'], df['Close'])
plt.title("Stock Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.savefig("outputs/price_trend.png")
plt.close()

# -----------------------------
# CORRELATION FIX (IMPORTANT)
# -----------------------------
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure()
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation.png")
plt.close()

# -----------------------------
# MACHINE LEARNING (CLASSIFICATION)
# -----------------------------

# Features & Target
X = numeric_df.drop('Target', axis=1)
y = numeric_df['Target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# -----------------------------
# EVALUATION
# -----------------------------
accuracy = accuracy_score(y_test, pred)
report = classification_report(y_test, pred)

print("\nAccuracy:", accuracy)
print("\nClassification Report:\n", report)

# Save results
with open("results.txt", "w") as f:
    f.write("Accuracy:\n")
    f.write(str(accuracy) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# -----------------------------
# CONFUSION MATRIX (SAVE IMAGE)
# -----------------------------
cm = confusion_matrix(y_test, pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# -----------------------------
# SAVE MODEL
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved as model.pkl")
print("✅ Outputs saved in 'outputs/' folder")
print("✅ Results saved in results.txt")