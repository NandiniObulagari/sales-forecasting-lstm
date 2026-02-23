import pandas as pd
import matplotlib.pyplot as plt
import sys

# -----------------------------
# STEP 0: Save printed output to file
# -----------------------------
output_file = open("eda_output.txt", "w")
sys.stdout = output_file

print("Starting Exploratory Data Analysis...\n")

# -----------------------------
# STEP 1: Load processed data
# -----------------------------
train = pd.read_csv("train_processed.csv")

# Convert Date back to datetime
train["Date"] = pd.to_datetime(train["Date"])

# -----------------------------
# STEP 2: Basic overview
# -----------------------------
print("Train dataset shape:", train.shape)
print("\nColumns:")
print(train.columns.tolist())

print("\nSummary of Weekly Sales:")
print(train["Weekly_Sales"].describe())

# -----------------------------
# STEP 3: Aggregate trends
# -----------------------------
weekly_sales = train.groupby("Date")["Weekly_Sales"].sum()

plt.figure(figsize=(12, 6))
plt.plot(weekly_sales.index, weekly_sales.values)
plt.title("Total Weekly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)
plt.tight_layout()
plt.savefig("total_weekly_sales_trend.png")
plt.close()

print("\nSaved: total_weekly_sales_trend.png")

# -----------------------------
# STEP 4: Store-level insights
# -----------------------------
store_sales = train.groupby("Store")["Weekly_Sales"].mean()

plt.figure(figsize=(12, 6))
store_sales.plot(kind="bar")
plt.title("Average Weekly Sales per Store")
plt.xlabel("Store")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig("avg_sales_per_store.png")
plt.close()

print("Saved: avg_sales_per_store.png")

# -----------------------------
# STEP 5: Holiday impact
# -----------------------------
holiday_sales = train.groupby("IsHoliday")["Weekly_Sales"].mean()

plt.figure(figsize=(6, 4))
holiday_sales.plot(kind="bar")
plt.title("Average Sales: Holiday vs Non-Holiday")
plt.xlabel("IsHoliday")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig("holiday_vs_nonholiday_sales.png")
plt.close()

print("Saved: holiday_vs_nonholiday_sales.png")

# -----------------------------
# STEP 6: Department-level trends
# -----------------------------
dept_sales = (
    train.groupby("Dept")["Weekly_Sales"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))
dept_sales.head(20).plot(kind="bar")
plt.title("Top 20 Departments by Average Weekly Sales")
plt.xlabel("Department")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig("top20_departments_sales.png")
plt.close()

print("Saved: top20_departments_sales.png")

print("\nEDA completed successfully!")

# -----------------------------
# Close output file
# -----------------------------
output_file.close()