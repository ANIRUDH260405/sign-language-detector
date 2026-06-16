import pandas as pd

df = pd.read_csv("data/data.csv", header=None)
print("Shape:", df.shape)
print(df[0].value_counts())