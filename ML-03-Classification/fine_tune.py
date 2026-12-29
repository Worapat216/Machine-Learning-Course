import os
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV


def fine_tune_model(X_train, y_train):

    # Create Decision Tree pipeline
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])

    # Set parameters for tuning
    param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5, 7, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4]
    }

    # Search for the best parameters
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    # Train and tune the model
    grid_search.fit(X_train, y_train)

    print("\nFine-tuning completed!")
    print("Best Parameters:", grid_search.best_params_)
    print("Best Cross-validation Accuracy:",
          round(grid_search.best_score_, 4))

    # Save the best model
    os.makedirs("model", exist_ok=True)

    joblib.dump(
        grid_search.best_estimator_,
        "model/fine_tuned_decision_tree.pkl"
    )

    print("Fine-tuned model saved successfully!")

    return grid_search.best_estimator_
