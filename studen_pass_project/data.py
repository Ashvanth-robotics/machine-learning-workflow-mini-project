import pandas as pd


def get_student_data():
    data = pd.read_csv("students.csv")

    print("Missing values before cleaning:")
    print(data.isnull().sum())

    data = data.dropna()

    print("\nMissing values after cleaning:")
    print(data.isnull().sum())

    X = data[["study_hours", "attendance", "study_score"]]
    y = data["passed"]

    return X, y