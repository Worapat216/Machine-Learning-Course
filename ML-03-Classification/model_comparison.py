import pandas as pd
import os

from sklearn.metrics import accuracy_score


def compare_models(
    normal_model,
    fine_tuned_model,
    X_test,
    y_test
):

    # Predict using both models
    normal_pred = normal_model.predict(X_test)
    tuned_pred = fine_tuned_model.predict(X_test)

    # Calculate accuracy
    normal_acc = accuracy_score(y_test, normal_pred)
    tuned_acc = accuracy_score(y_test, tuned_pred)

    # Create comparison table
    results = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Fine-tuned Decision Tree"
        ],
        "Accuracy": [
            normal_acc,
            tuned_acc
        ]
    })

    print("\nModel Comparison")
    print("-------------------------")
    print(results.to_string(index=False))

    # Save results
    os.makedirs("result_csv", exist_ok=True)

    results.to_csv(
        "result_csv/model_comparison.csv",
        index=False
    )

    print("\nModel comparison saved successfully!")

    return results