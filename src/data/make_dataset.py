import pandas as pd
from glob import glob

all_files = glob("../../data/raw/MetaMotion/*.csv")

def get_data_from_files(all_files):
    acc_df = pd.DataFrame()
    gyr_df = pd.DataFrame()

    acc_set = 1
    gyr_set = 1

    for file in all_files:
        df = pd.read_csv(file)
        splited_file = file.split("-")
        
        participant = splited_file[0][-1]
        df["participant"] = participant
        
        label = splited_file[1]
        df["label"] = label
        
        category_with_numbers = splited_file[2].replace('_', " ").strip("123").split()[0]
        category = ''.join([char for char in category_with_numbers if not char.isdigit()])
        df["category"] = category

        if "Gyroscope" in file:
            df["set"] = gyr_set
            gyr_set+=1
            gyr_df = pd.concat([gyr_df , df])
            
        if "Accelerometer" in file:
            df["set"] = acc_set
            acc_set+=1
            acc_df = pd.concat([acc_df , df])
        

    acc_df.index = pd.to_datetime(acc_df["epoch (ms)"], unit = "ms")
    del acc_df["epoch (ms)"]
    del acc_df["time (01:00)"]
    del acc_df["elapsed (s)"]

    gyr_df.index = pd.to_datetime(gyr_df["epoch (ms)"], unit = "ms")
    del gyr_df["epoch (ms)"]
    del gyr_df["time (01:00)"]
    del gyr_df["elapsed (s)"]
    
    return acc_df, gyr_df
    
acc_df , gyr_df = get_data_from_files(all_files)

# Merging datasets

gyr_df.info()
concat_data = pd.concat([acc_df.iloc[:,:3] , gyr_df], axis=1)
concat_data.columns=[
    "acc_x" , "acc_y", "acc_z",
    "gyr_x" , "gyr_y", "gyr_z", 
    "participant", "label", "category", "set"
]


# Resample data (frequency conversion)
# Accelerometer:    12.500HZ
# Gyroscope:        25.000Hz
sampling={
    "acc_x" :"mean" ,
    "acc_y" :"mean",
    "acc_z" :"mean",
    "gyr_x" :"mean" ,
    "gyr_y" :"mean",
    "gyr_z" :"mean", 
    "participant": "last",
    "label": "last",
    "category": "last",
    "set": "last"
    
}

#resampled_data = concat_data.resample(rule="200ms").apply(sampling)

#take care that this will make the dataframe with recods of distance 200ms interval 
# but the dataset was recorded over 1 week so there will be empty entries 
# so we will need to split the dataset to days

grouped_data = concat_data.groupby(pd.Grouper(freq="D"))
days = [g for n,g in grouped_data]

resampled_data = pd.concat([df.resample(rule="200ms").apply(sampling).dropna() for df in days])

resampled_data["set"] = resampled_data["set"].astype("int")
resampled_data.info()


# Export dataset

resampled_data.to_pickle("../../data/interim/processed_data_01.pkl")