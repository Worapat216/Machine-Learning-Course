def preprocess_data(data):
    # Remove RECORD because it is an identifier
    data = data.drop(columns=["RECORD"])

    # Check duplicate records
    duplicate_count = data.duplicated().sum()
    print("\nDuplicate records:", duplicate_count)

    # Separate input features and target
    X = data.drop(columns=["ECG_signal"]).copy()
    y = data["ECG_signal"].copy()

    # Display missing values
    missing_count = X.isnull().sum().sum()
    print("Missing values in features:", missing_count)

    print("\nPreprocessing completed!")
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y