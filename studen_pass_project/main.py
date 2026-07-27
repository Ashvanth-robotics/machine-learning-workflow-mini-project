import numpy as np
import pandas as pd
import joblib


def main():
    pipeline = joblib.load("student_pass_pipeline.joblib")

    try:
        study_hours = float(input("Enter study hours: "))
        attendance = float(input("Enter attendance percentage: "))
    except ValueError:
        print("Please enter numbers only.")
        return
    
    study_score = study_hours * attendance

    new_student = pd.DataFrame(
    [[study_hours, attendance, study_score]],
    columns=["study_hours", "attendance", "study_score"]
)

    new_prediction = pipeline.predict(new_student)
    new_probability = pipeline.predict_proba(new_student)

    fail_probability = new_probability[0][0]
    pass_probability = new_probability[0][1]

    if new_prediction[0] == 1:
        print("Result: Pass")
    else:
        print("Result: Fail")

    print(f"Fail probability: {fail_probability}")
    print(f"Pass probability: {pass_probability}")


if __name__ == "__main__":
    main()