import pandas as pd

fake = pd.read_csv("Data/Fake.csv")
true = pd.read_csv("Data/True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake,true],ignore_index=True)

df = df.sample(frac=1 , random_state=42).reset_index(drop=True)

print("Combined Shape : ",df.shape)

subject_label_distribution = pd.crosstab(df["subject"],df["label"])

print("--------------------Subject Label Distribution-----------------------\n",subject_label_distribution)

subject_percentage = subject_label_distribution.div(
    subject_label_distribution.sum(axis=1), axis=0
)*100

print("----------Percentage Leak------------\n",subject_percentage)