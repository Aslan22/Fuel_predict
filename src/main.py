import pandas as pd
from modelhub import Boosting, BaseModel, LightModel
from sklearn.model_selection import train_test_split
from src import generation_events

generation_events.run_collect(mode='w', batch='logs', collect_hours=24)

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

