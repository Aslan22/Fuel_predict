import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

class BaseModel:
    def __init__(self, strategy='mean'):
        self.strategy = strategy
        self.target = None

    def fit(self, x: pd.DataFrame, y: np.ndarray):
        if self.strategy == 'mean':
            self.target = np.mean(y)
        elif self.strategy == 'analyse':
            self.target = [np.mean(y[x['interval'] == i]) for i in range(4)]

        return self

    def predict(self, x: pd.DataFrame=None, y: np.ndarray=None) -> np.ndarray:
        if self.strategy == 'mean':
            return np.array([self.target] * len(x))
        elif self.strategy == 'analyse':
            y = np.zeros(len(x))
            for i in range(4):
                y[x['interval'] == i] = self.target[i]

            return y
        else:
            return np.zeros(len(x))

    def fit_predict(self, x: pd.DataFrame, y: np.ndarray=None):
        self.fit(x, y)
        return self.predict(x)



class LightModel:
    def __init__(self, type_model: str = 'Regression', mode: str='create', **kwargs):
        self.type_model = type_model
        self.mode = mode
        self.model = None
        self.params = kwargs

    def fit(self, x: pd.DataFrame=None, y: np.ndarray=None):
        if self.mode == 'load':
            if self.type_model == 'Regression':
                self.model = joblib.load('../models/LightModelRegression.joblib')
            else:
                self.model = joblib.load('../models/LightModelTree.joblib')
        else:
            if self.type_model == 'Regression':
                self.model = LinearRegression(**self.params).fit(x, y)
            else:
                self.model = DecisionTreeRegressor(**self.params).fit(x, y)

        return self

    def predict(self, x: pd.DataFrame):
        return self.model.predict(x)

    def fit_predict(self, x: pd.DataFrame, y: np.ndarray=None):
        self.fit(x, y)
        return self.predict(x)

    def save_model(self):
        if self.type_model == 'Regression':
            joblib.dump(self.model, '../models/LightModelRegression.joblib')
        else:
            joblib.dump(self.model, '../models/LightModelTree.joblib')


class Boosting:
    def __init__(self, type_model: str = 'CatBoost', mode: str='create', **kwargs):
        self.type_model = type_model
        self.mode = mode
        self.model = None
        self.params = kwargs

    def fit(self, x: pd.DataFrame=None, y: np.ndarray=None):
        if self.mode == 'load':
            if self.type_model == 'CatBoost':
                self.model = joblib.load('../models/CatBoost.joblib')
            elif self.type_model == 'XGBoost':
                self.model = joblib.load('../models/XGBoost.joblib')
            elif self.type_model == 'LightGBM':
                self.model = joblib.load('../models/LightGBM.joblib')
        else:
            if self.type_model == 'CatBoost':
                self.model = CatBoostRegressor(**self.params).fit(x, y)
            elif self.type_model == 'XGBoost':
                self.model = XGBRegressor(**self.params).fit(x, y)
            elif self.mode == 'LightGBM':
                self.model = LGBMRegressor(**self.params).fit(x, y)

        return self

    def predict(self, x: pd.DataFrame):
        return self.model.predict(x)

    def fit_predict(self, x: pd.DataFrame, y: np.ndarray=None):
        self.fit(x, y)
        return self.predict(x)







