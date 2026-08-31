import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from modelhub import Boosting, BaseModel, LightModel
from sklearn.model_selection import train_test_split
from src import generation_events
import category_encoders
import preprocessor
import modelhub
from sklearn.metrics import mean_squared_error as MSE
from sklearn.metrics import mean_absolute_percentage_error as MAPE
from sklearn.metrics import mean_absolute_error as MAE
from sklearn.metrics import r2_score as R2

from src.converter import Converter

#generation_events.run_collect(mode='w', batch='logs', collect_hours=240)

# data = pd.read_csv('../data/data1.csv')
#
# prep = preprocessor.Preprocessor(strategy_nan='mean', strategy_cat='ohe', cols_cat=['weather'])
# X_train, X_test, y_train, y_test = prep.pipeline(data=data)
# with open('../models/hparams/hparams_catboost.json', 'r') as file:
#     hparams = json.load(file)
#
# print(hparams)
#
# model = modelhub.Boosting(type_model='CatBoost', hp_find=False, mode='create', **hparams).fit(X_train, y_train)

# print(X_train)
# #model = modelhub.BaseModel(strategy='mean_per_period', column='remainder__period').fit(X_train, y_train)
# model = joblib.load('../models/BaseModelMeanPP.joblib')
# y_score = model.predict(X_test)
# model.save_model()
#
# print(list(y_test)[:10])
# print(y_score[:10])
#
#
# metrics = {
#     'MAE': MAE(y_true=y_test, y_pred=y_score),
#     'MAPE': MAPE(y_true=y_test, y_pred=y_score),
#     'MSE': MSE(y_true=y_test, y_pred=y_score),
#     'R2': R2(y_true=y_test, y_pred=y_score)
# }
# print(metrics)
# with open('../models/metrics_reports/best_basemodel.json', 'w') as file:
#     json.dump(metrics, file)






while True:
    generation_events.run_collect(mode='w', batch='logs', collect_hours=2)
    events = pd.DataFrame(generation_events.events)

    model = modelhub.Boosting(type_model='CatBoost', mode='load', hp_find=False).fit()
    data_last = Converter(
        traffic=generation_events.get_traffic_per_interval(generation_events.gas_stations.iloc[1]['traffic'])
    ).to_convert(events=events.loc[events['id_gs'] == 1])

    X_test, _, y_test, _ = preprocessor.Preprocessor(strategy_nan='mean', strategy_cat='ohe',
                                                     cols_cat=['weather'],

                                                     test_size=0, shuffle=False).pipeline(data_last)
    y_score = model.predict(X_test)
    metrics = {
            'MAE': MAE(y_true=y_test, y_pred=y_score),
            'MAPE': MAPE(y_true=y_test, y_pred=y_score),
            'MSE': MSE(y_true=y_test, y_pred=y_score),
            'R2': R2(y_true=y_test, y_pred=y_score)
        }
    print('Report:')
    print(f'Time interval: {events[0]['datetime']} - {events[-1]['datetime']}')
    print('Metrics: ', metrics)
