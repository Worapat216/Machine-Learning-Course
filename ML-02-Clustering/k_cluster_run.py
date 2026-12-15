
import os

# นำเข้าฟังก์ชันจากไฟล์ต่าง ๆ
from load_data import load_data
from preprocess import preprocess_data
from k_mean import run_kmeans
from evaluation import evaluate_clusters
from tune_kmean import tune_kmeans
from plot_result import plot_results, plot_elbow


# ฟังก์ชันหลักสำหรับทำงานทั้งหมด
def main():

    # สร้างโฟลเดอร์สำหรับเก็บผลลัพธ์
    os.makedirs("results", exist_ok=True)

    # 1. โหลดข้อมูล
    df = load_data()

    # 2. ทำความสะอาดและเตรียมข้อมูล
    df, X_scaled, features = preprocess_data(df)

    # 3. ทดลองจำนวนกลุ่มและ Fine-Tuning Parameters
    tune_kmeans(X_scaled)

    # 4. จัดกลุ่มข้อมูลด้วย K-Means
    df, kmeans = run_kmeans(df, X_scaled)

    # 5. วิเคราะห์ผลลัพธ์
    evaluate_clusters(df, features, X_scaled)

    # 6. แสดงกราฟผลลัพธ์
    plot_results(df)
    plot_elbow(X_scaled)

    # 7. บันทึกผลลัพธ์เต็มลงเครื่อง
    df.to_csv(
        "results/clustering_results.csv",
        index=False
    )

    # 8. บันทึกข้อมูลตัวอย่าง 10,000 แถว สำหรับ GitHub
    df.head(10000).to_csv(
        "results/clustering_results_sample.csv",
        index=False
    )

    print("\n===== Process Completed =====")
    print("Full results saved successfully!")
    print("Sample results saved successfully!")


# เริ่มต้นโปรแกรม
if __name__ == "__main__":
    main()