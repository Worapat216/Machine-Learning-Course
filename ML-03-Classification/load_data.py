import pandas as pd


def load_data():
    # Load ECG dataset
    file_path = "data/ECGCvdata.csv"
    data = pd.read_csv(file_path)

    # Display dataset information
    print("Dataset loaded successfully!")
    print("Dataset shape:", data.shape)

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nMissing values:")
    print(data.isnull().sum())

    return data


if __name__ == "__main__":
    data = load_data()

    print("\nECG Signal Distribution:")
    print(data["ECG_signal"].value_counts())

    print("\nECG Signal Percentage:")
    print(data["ECG_signal"].value_counts(normalize=True) * 100)

