#1. gather the data and load it.
#2. pre-process the data, remove empty data, anc convert into intiger or float.
#3. analysis the data
#4. define the input and output
#5. preform train-test split. 75-80  ,  20-25
#5. select the algorithim best suited for the traning of the model
#6. preform predictions

#--

import numpy as np
import pandas as pd

data = pd.read_csv("Data.csv")

print(data.info())

x = data.iloc[:,:-1].values  #all exept last colume
y = data.iloc[:,-1].values      # last colume only

print("Features :\n",x)
print("Target :\n",y)

# data pre-prossesing

#replace missing value with the mean of the column

from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')

x[:,1:3] = imputer.fit_transform(x[:,1:3])
print(x)

# data into numerical data

from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
y = encoder.fit_transform(y)

print(y)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

ct = ColumnTransformer(transformers=[('encoder',OneHotEncoder(),[0])],remainder='passthrough')
x = pd.DataFrame(ct.fit_transform(x))

print(x)

from sklearn.model_selection import train_test_split 
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size= 0.2, random_state= 1)

print("Xtrain : \n",x_train)
print("X_test :\n ",x_test)
print()
print("ytrain \n :",y_train)
print("y_test : \n",y_test)

