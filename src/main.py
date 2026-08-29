import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from modelhub import Boosting, BaseModel, LightModel
from sklearn.model_selection import train_test_split
from src import generation_events
import category_encoders

#generation_events.run_collect(mode='w', batch='logs', collect_hours=24)

# d = pd.read_csv('../data/data0.csv')
# d.fillna(5000, inplace=True)
# X, y = d.drop(columns=['demand', 'weather']), d['demand']
#
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# model = LightModel(type_model='Regression', mode='create').fit(X_train, y_train)
# model.fit(X_train, y_train)
#
# y_score = model.predict(X_test)
#
# print(y_test)
# print(y_score)

d1 = pd.DataFrame({'a':[1, 3, 5], 'b':['a', 'b', 'c'], 'c':[2, 4, 8], 'd':['x', 'y', 'x']})

c = category_encoders.TargetEncoder(cols=['b', 'c'])
print(c.fit_transform(d1, [1, 10, 15]))


