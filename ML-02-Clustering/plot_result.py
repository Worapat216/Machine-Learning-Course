import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# สร้างโฟลเดอร์สำหรับเก็บกราฟ
os.makedirs("figures", exist_ok=True)


# ฟังก์ชันแสดงกราฟผลลัพธ์
def plot_results(df):

    # สุ่มข้อมูล 10,000 แถว
    plot_data = df.sample(
        n=min(10000, len(df)),
        random_state=42
    )

    # กราฟที่ 1: จำนวนข้อมูลในแต่ละกลุ่ม
    plt.figure(figsize=(8, 5))

    df["Cluster"].value_counts().sort_index().plot(
        kind="bar"
    )

    plt.title("Electricity Consumption Clustering")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Data")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig("figures/cluster_counts.png")
    plt.show()
    plt.close()

    # กราฟที่ 2: Scatter Plot
    plt.figure(figsize=(8, 5))

    plt.scatter(
        plot_data["Global_active_power"],
        plot_data["Global_intensity"],
        c=plot_data["Cluster"],
        cmap="viridis",
        alpha=0.5
    )

    plt.title("K-Means Clustering Visualization")
    plt.xlabel("Global Active Power")
    plt.ylabel("Global Intensity")
    plt.colorbar(label="Cluster")
    plt.tight_layout()

    plt.savefig("figures/clustering_scatter.png")
    plt.show()
    plt.close()

    # กราฟที่ 3: Cluster Profile
    cluster_profile = df.groupby("Cluster")[
        [
            "Global_active_power",
            "Global_intensity",
            "Voltage"
        ]
    ].mean()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    features = [
        "Global_active_power",
        "Global_intensity",
        "Voltage"
    ]

    titles = [
        "Average Active Power",
        "Average Global Intensity",
        "Average Voltage"
    ]

    for i, feature in enumerate(features):

        cluster_profile[feature].plot(
            kind="bar",
            ax=axes[i]
        )

        axes[i].set_title(titles[i])
        axes[i].set_xlabel("Cluster")
        axes[i].set_ylabel("Average Value")
        axes[i].tick_params(
            axis="x",
            rotation=0
        )

    plt.suptitle("Cluster Profile", fontsize=14)
    fig.subplots_adjust(wspace=0.4)
    plt.tight_layout()

    plt.savefig("figures/cluster_profile.png")
    plt.show()
    plt.close()


# กราฟที่ 4: Elbow Method
def plot_elbow(X_scaled):

    X_sample = X_scaled[:10000]

    inertia_values = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            init="random",
            n_init=10,
            max_iter=300,
            random_state=42
        )

        model.fit(X_sample)
        inertia_values.append(model.inertia_)

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(2, 7),
        inertia_values,
        marker="o"
    )

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(range(2, 7))
    plt.tight_layout()

    plt.savefig("figures/elbow_method.png")
    plt.show()
    plt.close()

    print("All graphs saved in figures folder!")
