import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"  # defining the model file
PIPLINE_FILE = "pipline.pkl" # # defining the Pipline file

def build_Pipline(num_attribute,cate_attribute):
    #numeric pipline
    Num_Pipline = Pipeline([
        ("imputer",SimpleImputer(missing_values=np.nan,strategy="median")),
        ("standardise",StandardScaler())
    ])
    #cateogic pipline
    Cate_Pipline= Pipeline([
        ("encoder",OneHotEncoder(handle_unknown="ignore"))
    ])
    # full pipline ( numeric + categoric)
    full_Pipline = ColumnTransformer([
        ("Num",Num_Pipline,num_attribute),
        ("Cate",Cate_Pipline,cate_attribute)
    ])
    return full_Pipline

if not os.path.exists(MODEL_FILE):
    df = pd.read_csv("housing.csv") # reading the data
    df["income_cat"] = pd.cut(df["median_income"],bins=[0,1.5,3,4.5,6,np.inf],labels = [1,2,3,4,5])
    spliting = StratifiedShuffleSplit(n_splits=1,random_state=42,test_size=0.3)
    for train_index,test_index in spliting.split(df,df["income_cat"]):
        train_set = df.loc[train_index].drop("income_cat",axis=1)
        test_Set = df.loc[test_index].drop("income_cat",axis=1)
        test_Set.to_csv("test_set.csv",index=False)

    df_feature = train_set.drop("median_house_value",axis=1)
    df_label = train_set["median_house_value"].copy()
    
    num_attribute = df_feature.select_dtypes(include="number").columns.to_list()
    cate_attribute = ["ocean_proximity"]
    full_pipline = build_Pipline(num_attribute,cate_attribute)
    prepared_data = full_pipline.fit_transform(df_feature)
    model = RandomForestRegressor(random_state=42)
    model.fit(prepared_data,df_label)
    joblib.dump(model,"model.pkl")
    joblib.dump(full_pipline,"pipline.pkl")
    
else:
    pipline = joblib.load(PIPLINE_FILE) # loading pipline
    model = joblib.load(MODEL_FILE) # loading model
    test_Set = pd.read_csv("test_set.csv")
    train_test_set = pipline.transform(test_Set)
    predictions = model.predict(train_test_set)
    test_Set["median_house_value"] = predictions
    test_Set.to_csv("output.csv",index=False)