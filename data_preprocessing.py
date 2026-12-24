import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
# Load datasets
df_train = pd.read_csv("dataset/train.csv")
df_test = pd.read_csv("dataset/test.csv")

#print("Training shape:", df_train.shape)
#print("Testing shape:", df_test.shape)

#drop the target column from the training dataset
X = df_train.drop(columns=["Transported"])
y = df_train["Transported"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#feature engineering

#combining numerical columns to create a new feature "TotalSpending"
spending_columns = [
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck"
]

X_train["TotalSpending"] = X_train[spending_columns].sum(axis=1,min_count=5)
X_test["TotalSpending"] = X_test[spending_columns].sum(axis=1,min_count=5)

#print(X_train[["RoomService", "FoodCourt", "ShoppingMall",
                #"Spa", "VRDeck", "TotalSpending"]].head(10))


#creating a new feature "GroupSize"
# by extracting the group identifier from the "PassengerId" column
X_train["Group"] = X_train["PassengerId"].str.split("_").str[0]
X_test["Group"] = X_test["PassengerId"].str.split("_").str[0]
df_test["Group"] = df_test["PassengerId"].str.split("_").str[0]

all_passengers = pd.concat(
    [X_train[["Group"]], X_test[["Group"]], df_test[["Group"]]],
    ignore_index=True
)

group_sizes = all_passengers.groupby("Group")["Group"].transform("count")

train_end = len(X_train)
validation_end = train_end + len(X_test)

X_train["GroupSize"] = group_sizes.iloc[:train_end].to_numpy()
X_test["GroupSize"] = group_sizes.iloc[train_end:validation_end].to_numpy()
df_test["GroupSize"] = group_sizes.iloc[validation_end:].to_numpy()

#print(X_train[["PassengerId", "Group", "GroupSize"]].head(10))

#seperating the "Cabin" column into two new features: "Deck",and "Side"
# Extract Deck
X_train["Deck"] = X_train["Cabin"].str.split("/").str[0]
X_test["Deck"] = X_test["Cabin"].str.split("/").str[0]

# Extract Side
X_train["Side"] = X_train["Cabin"].str.split("/").str[2]
X_test["Side"] = X_test["Cabin"].str.split("/").str[2]

#print(X_train[["Cabin", "Deck", "Side"]].head(10))

#creating a new feature "no spending" to indicate whether a passenger has spent any money on the ship

X_train["NoSpending"] = X_train["TotalSpending"].eq(0).astype(object)
X_test["NoSpending"] = X_test["TotalSpending"].eq(0).astype(object)

#print(X_train[["TotalSpending", "NoSpending"]].head(15))
#print("\nMissing NoSpending values:", X_train["NoSpending"].isna().sum())

X_train.loc[X_train["TotalSpending"].isna(), "NoSpending"] = np.nan
X_test.loc[X_test["TotalSpending"].isna(), "NoSpending"] = np.nan

#print(X_train[["TotalSpending", "NoSpending"]].head(10))

#double checking the new features
#print(X_train[[
    #"PassengerId",
    #"Group",
    #"GroupSize",
    #"Deck",
    #"Side",
    #"TotalSpending",
    #"NoSpending"
#]].head(10))

#print(X_train.isnull().sum())

#missing value imputation
#print("Age median:", X_train["Age"].median())
#print("Age mean:", X_train["Age"].mean())



numerical_features = [
    "Age",
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
    "GroupSize",
    "TotalSpending"
]

categorical_features = [
    "HomePlanet",
    "CryoSleep",
    "VIP",
    "Deck",
    "Side",
    "Destination",
    "NoSpending"
]


categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

#print("\nProcessed training shape:", X_train_processed.shape)
#print("Processed testing shape:", X_test_processed.shape)

#print("\nProcessed training data:")
#print(X_train_processed[:5])

#print("\nFeature names:")
#print(preprocessor.get_feature_names_out())