import pandas as pd

# กำหนดตำแหน่งไฟล์ Dataset
file_path = "dataset/household_power_consumption.txt"

# สร้างฟังก์ชันสำหรับโหลดข้อมูล
def load_data():
    df = pd.read_csv(
        file_path,
        sep=";",
        na_values=["?"],
        low_memory=False
    )

    print("===== Dataset Preview =====")
    print(df.head())

    print("\n===== Dataset Shape =====")
    print(df.shape)

    return df
