import pandas as pd

df = pd.read_csv("data/data.csv", header=None)

valid_gestures = ["hello", "yes", "no", "okay", "thanks"]
df_clean = df[df[0].isin(valid_gestures)]

df_clean.to_csv("data/data_clean.csv", header=False, index=False)
print("New shape:", df_clean.shape)
print(df_clean[0].value_counts())
