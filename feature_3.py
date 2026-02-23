import pandas as pd

# -------------------------
# STEP 1: Load Data
# -------------------------
train = pd.read_csv("train.csv")
features = pd.read_csv("features.csv")
stores = pd.read_csv("stores.csv")

train["Date"] = pd.to_datetime(train["Date"])
features["Date"] = pd.to_datetime(features["Date"])

# -------------------------
# STEP 2: Merge datasets
# -------------------------
df = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
df = df.merge(stores, on="Store", how="left")

# -------------------------
# STEP 3: Feature Engineering
# -------------------------
# Time-based features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
df["DayOfYear"] = df["Date"].dt.dayofyear

# Handle MarkDowns (fill missing with 0)
markdown_cols = [col for col in df.columns if "MarkDown" in col]
for col in markdown_cols:
    df[col] = df[col].fillna(0)

# One-hot encode Store Type
df = pd.get_dummies(df, columns=["Type"], prefix="StoreType")

# -------------------------
# STEP 4: Save engineered dataset
# -------------------------
df.to_csv("train_engineered.csv", index=False)

print("Feature engineering complete! Shape:", df.shape)
print("Columns now include:", df.columns.tolist()[:20], "...")
