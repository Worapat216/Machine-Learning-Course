import os
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree


def plot_class_distribution(data):
    # Count the number of samples in each class
    class_counts = data["ECG_signal"].value_counts().sort_index()

    # Create result_plot folder
    os.makedirs("result_plot", exist_ok=True)

    # Create bar chart
    plt.figure(figsize=(8, 5))

    class_counts.plot(
        kind="bar",
        color="skyblue",
        edgecolor="black"
    )

    plt.title("ECG Signal Class Distribution")
    plt.xlabel("ECG Signal")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=0)

    # Show values on top of bars
    for i, value in enumerate(class_counts):
        plt.text(i, value + 5, str(value), ha="center")

    plt.tight_layout()

    # Save graph
    plt.savefig("result_plot/class_distribution.png", dpi=300)
    plt.close()

    print("Class distribution graph saved successfully!")


def plot_decision_tree(model, feature_names, class_names):
    os.makedirs("result_plot", exist_ok=True)

    # Get Decision Tree classifier from pipeline
    tree_model = model.named_steps["classifier"]

    plt.figure(figsize=(24, 12))

    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=7
    )

    plt.title("Decision Tree Visualization")
    plt.tight_layout()

    plt.savefig("result_plot/decision_tree.png", dpi=300)
    plt.close()

    print("Decision Tree graph saved successfully!")


def plot_feature_importance(model, feature_names):
    os.makedirs("result_plot", exist_ok=True)

    # Get Decision Tree classifier from pipeline
    tree_model = model.named_steps["classifier"]

    # Get feature importance values
    importance = tree_model.feature_importances_

    # Sort features by importance
    sorted_indices = importance.argsort()[-15:]

    plt.figure(figsize=(10, 7))

    plt.barh(
        [feature_names[i] for i in sorted_indices],
        importance[sorted_indices],
        color="cornflowerblue",
        edgecolor="black"
    )

    plt.title("Top 15 Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("ECG Features")
    plt.tight_layout()

    # Save graph
    plt.savefig("result_plot/feature_importance.png", dpi=300)
    plt.close()

    # Display feature importance in Terminal
    print("\nTop 15 Feature Importance:")
    for i in sorted_indices[::-1]:
        print(f"{feature_names[i]}: {importance[i]:.4f}")

    print("Feature importance graph saved successfully!")