import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from IPython.display import display


# Load data
df = pd.read_pickle("../../data/interim/processed_data_01.pkl")


# Plot single columns
set_df = df[df["set"] == 90]
plt.plot(set_df["acc_y"].reset_index(drop=True))


# Plot all exercises
labels = df["label"].unique()

for label in labels:
    subset_label = df[df["label"] == label]
    #display(subset_label.head(2))
    fig, ax = plt.subplots()
    plt.plot(subset_label["acc_y"][:100].reset_index(drop=True) , label = label)
    plt.legend()
    plt.show()


# Adjust plot settings
mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

# Compare medium vs. heavy sets
query_set = df.query("participant == 'A'").query("label == 'squat'").reset_index(drop=True)
fig, ax = plt.subplots()
query_set.groupby(["category"])["acc_y"].plot()
ax.set_xlabel("y_acc")
ax.set_ylabel("samples")
plt.legend()
plt.show()


# Compare participants

particpant_query = df.query("label == 'squat'").sort_values("participant").reset_index()
fig, ax = plt.subplots()
particpant_query.groupby(["participant"])["acc_y"].plot()
ax.set_xlabel("y_acc")
ax.set_ylabel("samples")
plt.legend()
plt.show()


# Plot multiple axis
label = "squat"
participant = "A"

query = df.query(f"label == '{label}'").query(f"participant == '{participant}'").reset_index()

fig, ax = plt.subplots()
query[["acc_x", "acc_y", "acc_z"]].plot(ax=ax)
ax.set_xlabel("y_acc")
ax.set_ylabel("samples")
plt.legend()
plt.show()


# Create a loop to plot all combinations per sensor
labels = df["label"].unique()
participants = df["participant"].unique()

for label in labels:
    for participant in participants:
    
        query = (df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
                )
        if len(query) > 0:
            
            fig, ax = plt.subplots()
            query[["acc_x", "acc_y", "acc_z"]].plot(ax=ax)
            ax.set_xlabel("y_acc")
            ax.set_ylabel("samples")
            plt.title(f"{participant}: {label}")
            plt.legend()
            plt.show()
            
            
for label in labels:
    for participant in participants:
    
        query = (df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
                )
        if len(query) > 0:
            
            fig, ax = plt.subplots()
            query[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax)
            ax.set_xlabel("y_gyr")
            ax.set_ylabel("samples")
            plt.title(f"{participant}: {label}")
            plt.legend()
            plt.show()
        


# Combine plots in one figure
label = "squat"
participant = "A"

query = df.query(f"label == '{label}'").query(f"participant == '{participant}'").reset_index()

fig, ax = plt.subplots(nrows=2, sharex=True, figsize = (20,10))

query[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
query[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])



# Loop over all combinations and export for both sensors
labels = df["label"].unique()
participants = df["participant"].unique()

for label in labels:
    for participant in participants:
    
        query = (df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
                )
        
        if len(query) > 0:
            fig, ax = plt.subplots(nrows=2, sharex=True, figsize = (20,10))
            query[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
            query[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])
            
            

            
          