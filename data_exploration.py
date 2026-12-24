import pandas as pd

df_test = pd.read_csv('dataset/test.csv')
df_train = pd.read_csv('dataset/train.csv')

#checking the shape of the datasets
print("Shape of test dataset:", df_test.shape)
print("Shape of train dataset:", df_train.shape)

#checking the columns of the datasets
print("Columns in test dataset:", df_test.columns)
print("Columns in train dataset:", df_train.columns)

#checking for missing values in the datasets
print("Missing values in test dataset:\n", df_test.isnull().sum())
print("Missing values in train dataset:\n", df_train.isnull().sum())

#checking the data types of the columns in the datasets
print("Data types in test dataset:\n", df_test.dtypes)
print("Data types in train dataset:\n", df_train.dtypes)

#checking for duplicate rows in the datasets
print("Duplicate rows in test dataset:", df_test.duplicated().sum())
print("Duplicate rows in train dataset:", df_train.duplicated().sum())

#checking for values in the target column of the train dataset
print("Value counts in target column of train dataset:\n", df_train['Transported'].value_counts())

#checking the first few rows of the datasets
print("First few rows of test dataset:\n", df_test.head())
print("First few rows of train dataset:\n", df_train.head())

categorical_columns = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP"
]

for column in categorical_columns:
    print(f"\n{column}")
    print(df_train[column].value_counts(dropna=False))

numerical_columns = [
    "Age",
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck"
]

print(df_train[numerical_columns].describe())

print(pd.crosstab(
    df_train["CryoSleep"],
    df_train["Transported"],
    normalize="index"
))

print(pd.crosstab(
    df_train["HomePlanet"],
    df_train["Transported"],
    normalize="index"
))


print(pd.crosstab(
    df_train["Destination"],
    df_train["Transported"],
    normalize="index"
))

df_train["RoomServiceSpent"] = df_train["RoomService"] > 0

print(pd.crosstab(
    df_train["RoomServiceSpent"],
    df_train["Transported"],
    normalize="index"
))

print(pd.crosstab(
    df_train["CryoSleep"],
    df_train["RoomServiceSpent"],
    normalize="index"
))

spending_columns = [
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck"
]

for column in spending_columns:
    spent = df_train[column] > 0

    print(f"\n{column}")
    print(pd.crosstab(
        df_train["CryoSleep"],
        spent,
        normalize="index"
    ))

df_train["TotalSpent"] = df_train[spending_columns].sum(axis=1)
print(df_train.groupby("Transported")["TotalSpent"].describe())

df_train["Group"] = df_train["PassengerId"].str.split("_").str[0]

print("Unique groups:", df_train["Group"].nunique())
print("\nPassengers per group:")
print(df_train["Group"].value_counts().value_counts().sort_index())

df_train["GroupSize"] = df_train.groupby("Group")["Group"].transform("count")
print(df_train.groupby("GroupSize")["Transported"].mean())

print(df_train["Cabin"].head(10))
print("\nUnique decks:")
print(df_train["Cabin"].str.split("/").str[0].value_counts(dropna=False))

print("\nCabin sides:")
print(df_train["Cabin"].str.split("/").str[2].value_counts(dropna=False))

df_train["Deck"] = df_train["Cabin"].str.split("/").str[0]

print(df_train.groupby("Deck")["Transported"].agg(["mean", "count"]))

df_train["Side"] = df_train["Cabin"].str.split("/").str[2]

print(df_train.groupby("Side")["Transported"].agg(["mean", "count"]))

