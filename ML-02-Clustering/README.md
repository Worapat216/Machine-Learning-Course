# ML-02: Clustering
# การจัดกลุ่มข้อมูลด้วย K-Means

## 1. Project Overview | ภาพรวมโครงงาน

**English**

This project applies the K-Means Clustering algorithm to household electricity consumption data. The objective is to group electricity consumption patterns into different clusters based on selected features.

**ภาษาไทย**

โครงงานนี้เป็นการประยุกต์ใช้อัลกอริทึม K-Means Clustering กับชุดข้อมูลการใช้พลังงานไฟฟ้าภายในครัวเรือน โดยมีวัตถุประสงค์เพื่อจัดกลุ่มรูปแบบการใช้ไฟฟ้าตามคุณลักษณะที่เลือกไว้

## 2. Dataset and Experiment Setup

### Dataset

This project uses the **Household Electric Power Consumption** dataset.

- **Dataset Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- **Dataset File:** `household_power_consumption.txt`
- **Original Records:** 2,075,259 rows
- **Records After Cleaning:** 2,049,280 rows

The original dataset is not included in this repository because of its large file size.

To run this project, download the dataset from Kaggle and place the file in:

`ML-02-Clustering/dataset/household_power_consumption.txt`

### Selected Features

Three features are selected for K-Means clustering:

- `Global_active_power` (Active Power)
- `Global_intensity` (Current Intensity)
- `Voltage` (Voltage)

### ภาษาไทย

โครงงานนี้ใช้ชุดข้อมูล **Household Electric Power Consumption** ซึ่งเป็นข้อมูลการใช้พลังงานไฟฟ้าของครัวเรือน

- **แหล่งข้อมูล:** Kaggle
- **ชื่อไฟล์:** `household_power_consumption.txt`
- **จำนวนข้อมูลเริ่มต้น:** 2,075,259 แถว
- **จำนวนข้อมูลหลังทำความสะอาด:** 2,049,280 แถว

เนื่องจากไฟล์ Dataset มีขนาดใหญ่ จึงไม่ได้รวมไฟล์ต้นฉบับไว้ใน Repository ผู้ใช้งานสามารถดาวน์โหลดจาก Kaggle และนำไฟล์ไปวางไว้ในโฟลเดอร์ `ML-02-Clustering/dataset/`

### คุณลักษณะที่ใช้ในการจัดกลุ่ม

เลือกใช้คุณลักษณะทั้งหมด 3 รายการ ได้แก่

- `Global_active_power` (กำลังไฟฟ้าจริง)
- `Global_intensity` (ความเข้มกระแสไฟฟ้า)
- `Voltage` (แรงดันไฟฟ้า)

## 3. Project Structure | โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── dataset/
├── figures/
├── results/
├── load_data.py
├── preprocess.py
├── k_mean.py
├── evaluation.py
├── tune_kmean.py
├── plot_result.py
├── k_cluster_run.py
├── requirements.txt
└── README.md
```

## 4. Data Preprocessing | การเตรียมข้อมูล

**English**

The dataset was prepared using the following steps:

1. Load the dataset using Pandas.
2. Remove rows containing missing values.
3. Select three features for clustering.
4. Apply StandardScaler to standardize the features.

**ภาษาไทย**

ขั้นตอนการเตรียมข้อมูลมีดังนี้

1. โหลดชุดข้อมูลด้วยไลบรารี Pandas
2. ลบแถวที่มีข้อมูลสูญหาย
3. เลือกคุณลักษณะ 3 รายการสำหรับการจัดกลุ่ม
4. ใช้ StandardScaler เพื่อปรับมาตราส่วนของข้อมูลให้อยู่ในระดับที่เหมาะสม

## 5. K-Means Clustering Results | ผลการจัดกลุ่มข้อมูล

**English**

The K-Means algorithm was used to divide the data into 3 clusters.

| Cluster | Number of Data | Consumption Level |
|---|---:|---|
| 0 | 177,143 | High |
| 1 | 1,138,872 | Low |
| 2 | 733,265 | Medium |

**ภาษาไทย**

อัลกอริทึม K-Means ถูกนำมาใช้แบ่งข้อมูลออกเป็น 3 กลุ่ม โดยสามารถอธิบายระดับการใช้ไฟฟ้าได้ดังนี้

| กลุ่ม | จำนวนข้อมูล | ระดับการใช้ไฟฟ้า |
|---|---:|---|
| 0 | 177,143 | สูง |
| 1 | 1,138,872 | ต่ำ |
| 2 | 733,265 | ปานกลาง |

## 6. Clustering Evaluation | การประเมินผลการจัดกลุ่ม

**English**

The model was evaluated using the Silhouette Score.

- Silhouette Score: **0.4321**

**ภาษาไทย**

ประเมินคุณภาพของการจัดกลุ่มด้วย Silhouette Score ซึ่งได้คะแนนเท่ากับ **0.4321** โดยเป็นคะแนนที่คำนวณจากข้อมูลตัวอย่าง 5,000 แถวที่ผ่านการปรับมาตราส่วนแล้ว

## 7. Fine-Tuning K-Means Parameters | การปรับแต่งพารามิเตอร์ K-Means

**English**

The K-Means parameters were tested to find a suitable configuration. A total of 60 parameter combinations were tested.

### Parameters Tested

| Parameter | Values |
|---|---|
| n_clusters | 2, 3, 4, 5, 6 |
| n_init | 1, 10, 20 |
| init | k-means++, random |
| max_iter | 100, 300 |

### Best Parameter Configuration

| Parameter | Value |
|---|---|
| n_clusters | 3 |
| n_init | 20 |
| init | random |
| max_iter | 300 |
| Inertia | 4974.983079 |
| Silhouette Score | 0.510026 |

**ภาษาไทย**

ได้ทำการทดลองปรับแต่งพารามิเตอร์ของ K-Means ทั้งหมด 60 รูปแบบ เพื่อค้นหาค่าที่เหมาะสมสำหรับการจัดกลุ่มข้อมูล

ผลการทดลองพบว่าหนึ่งในชุดพารามิเตอร์ที่ได้คะแนน Silhouette Score สูงสุด มีค่าดังนี้

- จำนวนกลุ่ม (n_clusters): 3
- จำนวนครั้งในการเริ่มต้นโมเดล (n_init): 20
- วิธีการกำหนดจุดเริ่มต้น (init): random
- จำนวนรอบการทำงานสูงสุด (max_iter): 300
- ค่า Inertia: 4974.983079
- ค่า Silhouette Score: 0.510026

หมายเหตุ: คะแนน Fine-Tuning ใช้ข้อมูลตัวอย่างและวิธีการประเมินที่แตกต่างจากคะแนนประเมินโมเดลสุดท้าย จึงไม่ควรนำมาเปรียบเทียบโดยตรง

## 8. Visualization | การแสดงผลด้วยกราฟ

**English**

The project generates four visualizations:

1. Elbow Method
2. Cluster Counts
3. Clustering Scatter Plot
4. Cluster Profile

All generated figures are saved in the `figures/` directory.

**ภาษาไทย**

โครงงานนี้สร้างกราฟเพื่อแสดงผลการทดลองทั้งหมด 4 รูป ได้แก่

1. Elbow Method แสดงความสัมพันธ์ระหว่างจำนวนกลุ่มกับค่า Inertia
2. Cluster Counts แสดงจำนวนข้อมูลในแต่ละกลุ่ม
3. Clustering Scatter Plot แสดงการกระจายตัวของข้อมูลแต่ละกลุ่ม
4. Cluster Profile แสดงค่าเฉลี่ยของคุณลักษณะในแต่ละกลุ่ม

รูปภาพกราฟทั้งหมดถูกบันทึกไว้ในโฟลเดอร์ `figures/`

## 9. Installation and Usage | การติดตั้งและการใช้งาน

**Requirements | ไลบรารีที่จำเป็น**

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

**Install Libraries | ติดตั้งไลบรารี**

```bash
pip install -r requirements.txt
```

**Run the Project | เริ่มต้นใช้งาน**

```bash
python k_cluster_run.py
```

## 10. Summary | สรุปผลการทดลอง

**English**

This project demonstrates how K-Means Clustering can be used to analyze household electricity consumption patterns. The data was divided into three clusters representing low, medium, and high electricity consumption. Fine-tuning was performed to identify suitable K-Means parameters, and the final model was evaluated using the Silhouette Score.

**ภาษาไทย**

โครงงานนี้แสดงให้เห็นถึงการนำ K-Means Clustering มาใช้วิเคราะห์รูปแบบการใช้พลังงานไฟฟ้าภายในครัวเรือน โดยสามารถแบ่งข้อมูลออกเป็น 3 กลุ่ม ได้แก่ การใช้ไฟฟ้าระดับต่ำ ปานกลาง และสูง รวมถึงมีการทดลองปรับแต่งพารามิเตอร์เพื่อหาค่าที่เหมาะสม และประเมินคุณภาพของโมเดลด้วย Silhouette Score

## 11. Visualization Results

The following graphs show the results of K-Means clustering on the Household Electric Power Consumption dataset.

### 1. Elbow Method
![Elbow Method](figures/elbow_method.png)

### 2. Cluster Counts
![Cluster Counts](figures/cluster_counts.png)

### 3. Clustering Scatter Plot
![Clustering Scatter Plot](figures/clustering_scatter.png)

### 4. Cluster Profile
![Cluster Profile](figures/cluster_profile.png)
