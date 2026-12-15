from sklearn.preprocessing import StandardScaler

# กำหนดคุณลักษณะที่ใช้ในการจัดกลุ่ม
FEATURES = [
    "Global_active_power",
    "Global_intensity",
    "Voltage"
]

# สร้างฟังก์ชันสำหรับทำความสะอาดและเตรียมข้อมูล
def preprocess_data(df):

    # ตรวจสอบข้อมูลที่หายไป
    print("\n===== Missing Values =====")
    print(df.isnull().sum())

    # ลบแถวที่มีข้อมูลหายไป
    df = df.dropna()

    # จัดเรียงหมายเลขแถวใหม่
    df = df.reset_index(drop=True)

    # เลือกคุณลักษณะที่ใช้ในการจัดกลุ่ม
    X = df[FEATURES]

    # ปรับมาตราส่วนข้อมูล
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # แสดงขนาดข้อมูลหลังเตรียมข้อมูล
    print("\n===== After Data Cleaning =====")
    print("Dataset Shape:", df.shape)

    print("\n===== Scaled Features Shape =====")
    print(X_scaled.shape)

    return df, X_scaled, FEATURES