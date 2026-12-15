import numpy as np
from sklearn.metrics import silhouette_score


# สร้างฟังก์ชันวิเคราะห์ผลลัพธ์ของแต่ละกลุ่ม
def evaluate_clusters(df, features, X_scaled):

    # นับจำนวนข้อมูลในแต่ละกลุ่ม
    print("\n===== Cluster Counts =====")
    print(df["Cluster"].value_counts().sort_index())

    # คำนวณค่าเฉลี่ยของแต่ละกลุ่ม
    cluster_analysis = df.groupby("Cluster")[features].mean()

    # แสดงผลการวิเคราะห์
    print("\n===== Cluster Analysis =====")
    print(cluster_analysis.round(2))

    # สุ่มข้อมูล 5,000 แถว เพื่อประเมินคุณภาพการจัดกลุ่ม
    rng = np.random.RandomState(42)

    sample_indices = rng.choice(
        len(X_scaled),
        size=5000,
        replace=False
    )

    # เลือกข้อมูลที่ปรับมาตราส่วนแล้ว
    sample_scaled = X_scaled[sample_indices]

    # เลือกป้ายกำกับกลุ่มให้ตรงกับข้อมูลตัวอย่าง
    sample_labels = df.iloc[sample_indices]["Cluster"]

    # คำนวณ Silhouette Score
    score = silhouette_score(
        sample_scaled,
        sample_labels
    )

    # แสดงคะแนนประเมินโมเดล
    print("\n===== Silhouette Score =====")
    print(round(score, 4))

    return cluster_analysis