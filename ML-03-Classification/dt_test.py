import os
import pandas as pd


def test_model(model, X_test, y_test):
    # Predict test data
    y_pred = model.predict(X_test)

    # Create prediction result
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    # Create result_csv folder
    os.makedirs("result_csv", exist_ok=True)

    # Save prediction results
    results.to_csv(
        "result_csv/prediction_result.csv",
        index=False
    )

    print("Model testing completed!")
    print("Prediction results saved successfully!")

    return y_pred
