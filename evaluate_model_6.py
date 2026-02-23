# evaluate_model.py

import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
import sys
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from model_lstm import SalesLSTM


# -----------------------------
# STEP 0: Save printed output
# -----------------------------
output_file = open("evaluation_output.txt", "w")
sys.stdout = output_file

print("Starting Model Evaluation...\n")

# -----------------------------
# STEP 1: Load Data
# -----------------------------
print("Loading data...")
X = np.load("X.npy")
y = np.load("y.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)


# -----------------------------
# STEP 2: Load Scaler
# -----------------------------
print("\nLoading scaler...")
scaler = joblib.load("scaler.pkl")


# -----------------------------
# STEP 3: Load Model
# -----------------------------
print("Loading trained model...")

input_size = X.shape[2]
hidden_size = 64
num_layers = 2

model = SalesLSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,
    dropout=0.2
)

model.load_state_dict(torch.load("sales_lstm.pth"))
model.eval()

print("Model loaded successfully.")


# -----------------------------
# STEP 4: Predictions
# -----------------------------
print("\nGenerating predictions...")
with torch.no_grad():
    y_pred = model(X_tensor).squeeze().numpy()


# -----------------------------
# STEP 5: Inverse Scaling
# -----------------------------
print("Applying inverse scaling...")

y_true, y_pred_inv = [], []

for i in range(len(y)):
    dummy_true = np.zeros((1, len(scaler.feature_names_in_)))
    dummy_pred = np.zeros((1, len(scaler.feature_names_in_)))

    dummy_true[0, 0] = y[i]
    dummy_pred[0, 0] = y_pred[i]

    y_true.append(scaler.inverse_transform(dummy_true)[0, 0])
    y_pred_inv.append(scaler.inverse_transform(dummy_pred)[0, 0])

y_true = np.array(y_true)
y_pred_inv = np.array(y_pred_inv)


# -----------------------------
# STEP 6: Metrics
# -----------------------------
mse = mean_squared_error(y_true, y_pred_inv)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred_inv)
r2 = r2_score(y_true, y_pred_inv)

print("\n📊 Model Evaluation Metrics:")
print(f"RMSE: {rmse:.2f}")
print(f"MAE : {mae:.2f}")
print(f"R²  : {r2:.4f}")

print("\n🔎 Example Predictions:")
for i in range(5):
    print(f"True: {y_true[i]:.2f} | Predicted: {y_pred_inv[i]:.2f}")


# -----------------------------
# STEP 7: Save Plot
# -----------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_true[:200], label="Actual Sales", linewidth=2)
plt.plot(y_pred_inv[:200], label="Predicted Sales", linestyle="--", linewidth=2)
plt.title("Sales Forecasting: Actual vs Predicted")
plt.xlabel("Time (Weeks)")
plt.ylabel("Weekly Sales")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

print("\nSaved: actual_vs_predicted.png")
print("\nModel evaluation completed successfully!")

# -----------------------------
# Close output file
# -----------------------------
output_file.close()