from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import os
import joblib

def train_model(X_train, y_train):
    # Create Decision Tree pipeline
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            random_state=42
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    print("Decision Tree model trained successfully!")

    # Save trained model
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/decision_tree.pkl")

    print("Model saved successfully!")

    return model
