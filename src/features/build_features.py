import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation
from sklearn.cluster import KMeans

# Load data
df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenet.pkl")

predictor_colums = list(df.columns[:6])

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20,5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2


# Dealing with missing values (imputation)
for col in predictor_colums:
    df[col]=df[col].interpolate()


# Calculating set duration (periodic time of each set)
df[df["set"] == 25]["acc_y"].plot()
duration = df[df["set"] == 25].index[-1] - df[df["set"] == 25].index[0]
duration.seconds

#loop over all unique sets in the data to get the average duration
for i in df["set"].unique():
    start = df[df["set"] == i].index[0] 
    stop = df[df["set"] == i].index[-1] 
    duration = stop - start
    df.loc[df["set"] == i, "duration"] = duration.seconds
    
duration_df = df.groupby(["category"])["duration"].mean()
#number of reps of heavy sets = 5 and we want the average duration of 1 heavy rep
duration_df.iloc[0] / 5

#number of reps of meduim sets = 10 and we want the average duration of 1 medium rep
duration_df.iloc[1] / 10


# Butterworth lowpass filter

df_lowpass = df.copy()
LowPass = LowPassFilter()

#differneces between the records(rows) is 200 ms
#fs 5 instances per second
fs = 1000 / 200
fc = 1.3

for col in predictor_colums:
    df_lowpass = LowPass.low_pass_filter(df_lowpass, col , fs,fc)
    df_lowpass[col] = df_lowpass[col + "_lowpass"]
    del df_lowpass[col + "_lowpass"]



# Principal component analysis PCA
df_pca = df_lowpass.copy()
PCA = PrincipalComponentAnalysis()
pc_values = PCA.determine_pc_explained_variance(df_pca, predictor_colums)

df_pca = PCA.apply_pca(df_pca, predictor_colums, 3)


# Sum of squares attributes
df_squared = df_pca.copy()
acc_r = (df_squared["acc_x"] ** 2) + (df_squared["acc_y"] ** 2) + (df_squared["acc_z"] ** 2)
gyr_r = (df_squared["gyr_x"] ** 2) + (df_squared["gyr_y"] ** 2) + (df_squared["gyr_z"] ** 2)

df_squared["acc_r"] = np.sqrt(acc_r)
df_squared["gyr_r"] = np.sqrt(gyr_r)


# Temporal abstraction
df_temporal = df_squared.copy()
num_abs = NumericalAbstraction()

predictor_colums = predictor_colums + ["acc_r", "gyr_r"]
ws = int(1000 / 200)

df_temporal_list =[]

for i in df_temporal["set"].unique():
    subset = df_temporal[df_temporal["set"] == i].copy()
    for col in predictor_colums:
        subset = num_abs.abstract_numerical(subset, [col], window_size=ws, aggregation_function = "mean")
        subset = num_abs.abstract_numerical(subset, [col], window_size=ws, aggregation_function = "std")
    df_temporal_list.append(subset)

df_temporal = pd.concat(df_temporal_list)
df_temporal.info()


# Frequency features
df_freq = df_temporal.copy().reset_index()
ft = FourierTransformation()

fs = int(1000 / 200)
ws = int(2800 / 200)

df_freq_list = []
for i in df_freq["set"].unique():
    print(f"applying fourir transform on set {i}")
    subset = df_freq[df_freq["set"] == i].reset_index(drop=True).copy()  
    subset = ft.abstract_frequency(subset , predictor_colums, ws, fs)
    df_freq_list.append(subset)

df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)


# Dealing with overlapping windows
df_freq = df_freq.dropna()
df_freq = df_freq.iloc[::2]


# Clustering
df_cluster = df_freq.copy()
cluster_columns = ["acc_x", "acc_y", "acc_z"]
k_values = range(2, 10)
inertias = []
for k in k_values:
    subset = df_cluster[cluster_columns]
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=0)
    cluster_labels = kmeans.fit_predict(subset)
    inertias.append(kmeans.inertia_)

plt.plot(k_values, inertias)

subset = df_cluster[cluster_columns]
kmeans = KMeans(n_clusters=5, n_init=20, random_state=0)
df_cluster["cluster"] = kmeans.fit_predict(subset)

#plot clusters
fig = plt.figure(figsize=(15,15))
ax= fig.add_subplot(projection="3d")
for c in df_cluster["cluster"].unique():
    subset = df_cluster[df_cluster["cluster"] == c]
    ax.scatter(subset["acc_x"], subset["acc_y"], subset["acc_z"], label = c)
ax.set_xlabel("X-axis")
ax.set_ylabel("y-axis")
ax.set_zlabel("z-axis")
plt.legend()
plt.show()


#plot by labels
fig = plt.figure(figsize=(15,15))
ax= fig.add_subplot(projection="3d")
for l in df_cluster["label"].unique():
    subset = df_cluster[df_cluster["label"] == l]
    ax.scatter(subset["acc_x"], subset["acc_y"], subset["acc_z"], label = l)
ax.set_xlabel("X-axis")
ax.set_ylabel("y-axis")
ax.set_zlabel("z-axis")
plt.legend()
plt.show()


# Export dataset

df_cluster.to_pickle("../../data/interim/03_data_features.pkl")