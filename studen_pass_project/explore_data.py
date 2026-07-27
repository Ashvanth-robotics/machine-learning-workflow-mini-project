import pandas as pd

data = pd.read_csv("students.csv")

print("Full dataset:")
print(data)

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nDataset info:")
print(data.info())

print("\nBasic statistics:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

print("\nPass/fail counts:")
print(data["passed"].value_counts())