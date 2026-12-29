import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def evaluate_model(model, X_test, y_test):
    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Evaluation")
    print("-------------------------")
    print(f"Accuracy: {accuracy:.4f}")

    # Generate classification report
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Generate confusion matrix
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\nConfusion Matrix:")
    print(cm)

    # Save classification report to CSV
    os.makedirs("result_csv", exist_ok=True)

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        "result_csv/classification_report.csv",
        index=True
    )

    # Save confusion matrix to CSV
    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_df.to_csv("result_csv/confusion_matrix.csv")

    # Create confusion matrix plot
    os.makedirs("result_plot", exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Decision Tree - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "result_plot/confusion_matrix.png",
        dpi=300
    )
    plt.close()

    print("\nResults saved successfully!")

    return y_pred
