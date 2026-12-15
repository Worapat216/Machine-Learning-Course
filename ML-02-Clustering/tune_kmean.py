import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# สร้างฟังก์ชันทดลองจำนวนกลุ่มและปรับพารามิเตอร์
def tune_kmeans(X_scaled):

    # สุ่มข้อมูล 5,000 แถว เพื่อใช้ทดลอง
    X_sample = X_scaled[:5000]

    # เก็บค่า Inertia ของแต่ละจำนวนกลุ่ม
    inertia_values = []

    # ทดลองจำนวนกลุ่มตั้งแต่ 2 ถึง 6
    for k in range(2, 7):

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        kmeans.fit(X_sample)

        inertia_values.append(kmeans.inertia_)

        print(f"K = {k}, Inertia = {kmeans.inertia_:.2f}")

    # สร้างกราฟ Elbow Method
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 7), inertia_values, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(range(2, 7))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("figures/elbow_method.png")
    plt.show()

    # ทดลองปรับพารามิเตอร์ K-Means
    tuning_results = []

    for k in [2, 3, 4, 5, 6]:
        for n_init in [1, 10, 20]:
            for init_method in ["k-means++", "random"]:
                for max_iter in [100, 300]:

                    model = KMeans(
                        n_clusters=k,
                        init=init_method,
                        n_init=n_init,
                        max_iter=max_iter,
                        random_state=42
                    )

                    # ฝึกโมเดล
                    labels = model.fit_predict(X_sample)

                    # ประเมินคุณภาพจากข้อมูลตัวอย่าง 500 แถว
                    score = silhouette_score(
                        X_sample,
                        labels,
                        sample_size=500,
                        random_state=42
                    )

                    # เก็บผลการทดลอง
                    tuning_results.append({
                        "n_clusters": k,
                        "n_init": n_init,
                        "init": init_method,
                        "max_iter": max_iter,
                        "inertia": model.inertia_,
                        "silhouette_score": score
                    })

                    # แสดงความคืบหน้า
                    print(
                        f"Tested: K={k}, n_init={n_init}, "
                        f"init={init_method}, max_iter={max_iter}",
                        flush=True
                    )

    # แปลงผลลัพธ์เป็นตาราง
    results_df = pd.DataFrame(tuning_results)

    # เรียงผลตาม Silhouette Score
    results_df = results_df.sort_values(
        by="silhouette_score",
        ascending=False
    )

    # บันทึกผลการทดลอง
    results_df.to_csv(
        "results/tuning_results.csv",
        index=False
    )

    # แสดงผลการทดลอง 10 อันดับแรก
    print("\n===== Fine-Tuning Results =====")
    print(results_df.head(10).to_string(index=False))

    # แสดงพารามิเตอร์ที่ได้คะแนนสูงสุด
    print("\n===== Best Parameters =====")
    print(results_df.iloc[0])