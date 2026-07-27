import pandas as pd

df = pd.read_pickle("../fitness-tracker/data/interim/02_outliers_removed_chauvenet.pkl")
df = df.drop(["participant", "label", "category", "set"], axis =1)
df = df[:20]

df.to_csv('../fitness-tracker/tests/test1_bench.csv', index=False)