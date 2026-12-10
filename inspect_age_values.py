
import pandas as pd

df = pd.read_csv("NIH_Clinical_Metadata_2862_Local.csv")

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

print("Total records:", len(df))

print("\nRecords with Age above 100:")
print(
    df.loc[df["Age"] > 100, ["Image_Name", "Patient_ID", "Age", "Label"]]
)

print("\nNumber of records above 100:", (df["Age"] > 100).sum())

print("\nRecords with Age below or equal to 0:")
print(df.loc[df["Age"] <= 0, ["Image_Name", "Age"]])

print("\nAge summary:")
print(df["Age"].describe())
