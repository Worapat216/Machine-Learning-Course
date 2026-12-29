from sklearn.model_selection import train_test_split

from evaluation import evaluate_model
from load_data import load_data
from preprocess import preprocess_data
from decision_tree import train_model
from plot_data import (
    plot_class_distribution,
    plot_decision_tree,
    plot_feature_importance
)
from dt_test import test_model
from fine_tune import fine_tune_model
from model_comparison import compare_models


def main():
    # Load dataset
    data = load_data()

    # Plot class distribution
    plot_class_distribution(data)

    # Preprocess dataset
    X, y = preprocess_data(data)

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Train Decision Tree model
    model = train_model(X_train, y_train)

    # Plot Feature Importance
    plot_feature_importance(model, X_train.columns)

    # Plot Decision Tree
    plot_decision_tree(model, X_train.columns, sorted(y_train.unique()))

    # Test Decision Tree model
    test_model(model, X_test, y_test)

    # Evaluate Decision Tree model
    evaluate_model(model, X_test, y_test)

    # Fine-tune Decision Tree model
    fine_tuned_model = fine_tune_model(X_train, y_train)

    # Compare both models
    compare_models(model, fine_tuned_model, X_test, y_test)

    # Evaluate Fine-tuned Decision Tree model
    print("\nFine-tuned Model Evaluation")
    print("----------------------------")
    evaluate_model(fine_tuned_model, X_test, y_test)


if __name__ == "__main__":
    main()