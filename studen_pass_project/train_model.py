import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from data import get_student_data


def train_and_save_pipeline():
    X, y = get_student_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression())
    ])

    pipeline.fit(X_train, y_train)

    test_predictions = pipeline.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)
    matrix = confusion_matrix(y_test, test_predictions)
    report = classification_report(y_test, test_predictions)

    print("Test accuracy:")
    print(test_accuracy)

    print("Confusion matrix:")
    print(matrix)

    print("Classification report:")
    print(report)

    joblib.dump(pipeline, "student_pass_pipeline.joblib")

    print("Pipeline saved as student_pass_pipeline.joblib")


if __name__ == "__main__":
    train_and_save_pipeline()