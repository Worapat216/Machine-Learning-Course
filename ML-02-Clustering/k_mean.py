from sklearn.cluster import KMeans
import numpy as np


# สร้างฟังก์ชันสำหรับจัดกลุ่มข้อมูลด้วย K-Means
def run_kmeans(df, X_scaled):

    # สุ่มเลือกข้อมูล 100,000 แถว เพื่อฝึกโมเดล
    rng = np.random.RandomState(42)

    sample_indices = rng.choice(
        len(X_scaled),
        size=100000,
        replace=False
    )

    X_sample = X_scaled[sample_indices]

    # สร้างโมเดล K-Means ด้วยค่าจาก Fine-Tuning
    kmeans = KMeans(
        n_clusters=3,
        init="random",
        n_init=20,
        max_iter=300,
        random_state=42
    )

    # ฝึกโมเดลด้วยข้อมูลตัวอย่าง
    kmeans.fit(X_sample)

    # จัดกลุ่มข้อมูลทั้งหมด
    df = df.copy()
    df["Cluster"] = kmeans.predict(X_scaled)

    # แสดงจำนวนข้อมูลในแต่ละกลุ่ม
    print("\n===== K-Means Clustering Results =====")
    print(df["Cluster"].value_counts().sort_index())

    # แสดงค่าพารามิเตอร์ของโมเดล
    print("\n===== Selected K-Means Parameters =====")
    print("Number of Clusters:", kmeans.n_clusters)
    print("Initialization:", kmeans.init)
    print("N Init:", kmeans.n_init)
    print("Max Iterations:", kmeans.max_iter)

    return df, kmeans
