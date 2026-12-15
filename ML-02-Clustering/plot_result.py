import matplotlib.pyplot as plt

# สร้างฟังก์ชันแสดงกราฟผลลัพธ์
def plot_results(df):

    # สุ่มข้อมูล 10,000 แถว เพื่อแสดงบนกราฟ
    plot_data = df.sample(n=10000, random_state=42)

    # กราฟที่ 1: แสดงจำนวนข้อมูลในแต่ละกลุ่ม
    plt.figure(figsize=(8, 5))
    df["Cluster"].value_counts().sort_index().plot(kind="bar")

    plt.title("Electricity Consumption Clustering")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Data")
    plt.xticks(rotation=0)
    plt.tight_layout()

    # บันทึกกราฟที่ 1
    plt.savefig("figures/cluster_counts.png")
    plt.show()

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

    # บันทึกกราฟที่ 2
    plt.savefig("figures/clustering_scatter.png")
    plt.show()

    # กราฟที่ 3: Cluster Profile
    cluster_profile = df.groupby("Cluster")[
        ["Global_active_power", "Global_intensity", "Voltage"]
    ].mean()

    # สร้างกราฟย่อย 3 กราฟ
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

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

    # วาดกราฟแยกตามคุณลักษณะ
    for i, feature in enumerate(features):

        cluster_profile[feature].plot(
            kind="bar",
            ax=axes[i]
        )

        axes[i].set_title(titles[i])
        axes[i].set_xlabel("Cluster")
        axes[i].set_ylabel("Average Value")
        axes[i].tick_params(axis="x", rotation=0)

    plt.suptitle("Cluster Profile", fontsize=14)
    fig.subplots_adjust(wspace=0.4)
    plt.tight_layout()

    # บันทึกกราฟที่ 3
    plt.savefig("figures/cluster_profile.png")
    plt.show()
