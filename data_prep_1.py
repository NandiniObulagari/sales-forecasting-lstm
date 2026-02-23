import pandas as pd

def main():

    # STEP 1: Load all datasets
    print("Loading datasets...")

    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    features = pd.read_csv("features.csv")
    stores = pd.read_csv("stores.csv")

    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("Features shape:", features.shape)
    print("Stores shape:", stores.shape)

    # STEP 2: Merge datasets

    # Merge features with stores
    features_merged = features.merge(stores, on="Store", how="left")

    # Merge train with features
    train_merged = train.merge(
        features_merged, 
        on=["Store", "Date", "IsHoliday"], 
        how="left"
    )

    # Merge test with features
    test_merged = test.merge(
        features_merged, 
        on=["Store", "Date", "IsHoliday"], 
        how="left"
    )

    print("Train merged shape:", train_merged.shape)
    print("Test merged shape:", test_merged.shape)

    # STEP 3: Clean data
    train_merged["Date"] = pd.to_datetime(train_merged["Date"])
    test_merged["Date"] = pd.to_datetime(test_merged["Date"])

    train_merged = train_merged.sort_values(["Store", "Date"])
    test_merged = test_merged.sort_values(["Store", "Date"])

    # Fill MarkDown NA values
    markdown_cols = [col for col in train_merged.columns if "MarkDown" in col]

    for col in markdown_cols:
        train_merged[col] = train_merged[col].fillna(0)
        test_merged[col] = test_merged[col].fillna(0)

    # STEP 4: Save processed data
    train_merged.to_csv("train_processed.csv", index=False)
    test_merged.to_csv("test_processed.csv", index=False)

    print("✅ Data preparation completed successfully.")


if __name__ == "__main__":
    main()