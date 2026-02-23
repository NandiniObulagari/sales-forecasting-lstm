import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

# -------------------------
# STEP 1: Load engineered dataset
# -------------------------
print("Loading engineered dataset...")
df = pd.read_csv("train_engineered.csv")
df["Date"] = pd.to_datetime(df["Date"])

# -------------------------
# STEP 2: Select features for modeling
# -------------------------
target_col = "Weekly_Sales"

# All features to use
feature_cols = [
    "Weekly_Sales", "Fuel_Price", "CPI", "Unemployment", "IsHoliday",
    "Year", "Month", "Week", "DayOfYear",
] + [col for col in df.columns if "MarkDown" in col] \
  + [col for col in df.columns if "StoreType" in col] \
  + ["Size"]

print(f"✅ Using {len(feature_cols)} features: {feature_cols}")

# -------------------------
# STEP 3: Scaling
# -------------------------
print("Scaling features...")
scaler = MinMaxScaler()
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Save scaler for later use
joblib.dump(scaler, "scaler.pkl")

# -------------------------
# STEP 4: Sequence Creation
# -------------------------
SEQ_LEN = 8   # Number of past weeks to use

def create_sequences(data, seq_length=SEQ_LEN):
    """Convert time-series data into sequences."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, 0])  # col 0 = Weekly_Sales
    return np.array(X), np.array(y)

all_X, all_y = [], []

# Group by Store+Dept to keep time-series independent
print("Creating sequences...")
for (store, dept), group in df.groupby(["Store", "Dept"]):
    group = group.sort_values("Date")
    values = group[feature_cols].values
    X, y = create_sequences(values, seq_length=SEQ_LEN)
    if len(X) > 0:
        all_X.append(X)
        all_y.append(y)

# Combine into final arrays
X = np.concatenate(all_X, axis=0)
y = np.concatenate(all_y, axis=0)

# -------------------------
# STEP 5: Save Results
# -------------------------
np.save("X.npy", X)
np.save("y.npy", y)

print("✅ Sequence preparation complete!")
print("Final X shape:", X.shape)  # (samples, timesteps, features)
print("Final y shape:", y.shape)  # (samples,)
print("Example sequence shape (one sample):", X[0].shape)
print("Example target value:", y[0])
