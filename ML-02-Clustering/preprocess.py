import pandas as pd
from sklearn.preprocessing import StandardScaler


# ฟังก์ชันทำความสะอาดและเตรียมข้อมูล
def preprocess_data(df):

    # แปลงเครื่องหมาย ? ให้เป็นค่าว่าง
    df = df.replace("?", pd.NA)

    # แปลงข้อมูลให้เป็นตัวเลข
    features = [
        "Global_active_power",
        "Global_intensity",
        "Voltage"
    ]

    for feature in features:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    # ลบข้อมูลที่มีค่าว่าง
    df = df.dropna(subset=features).copy()

    # เลือกคุณลักษณะสำหรับ Clustering
    X = df[features]

    # ปรับมาตรฐานข้อมูล
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("\n===== Preprocessing Completed =====")
    print("Remaining rows:", len(df))

    return df, X_scaled, features
