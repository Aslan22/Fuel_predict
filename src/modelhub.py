import catboost
import lightgbm
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import optuna
import preprocessor
import json

class BaseModel:
    def __init__(self, strategy='mean', column='period'):
        self.strategy = strategy
        self.model = None
        self.column = column

    def fit(self, x: pd.DataFrame, y: np.ndarray, column='period'):
        if self.strategy == 'mean':
            self.model = np.mean(y)
        elif self.strategy == 'mean_per_period':
            self.model = [np.mean(y[x[self.column] == i]) for i in range(4)]

        return self

    def predict(self, x: pd.DataFrame=None, y: np.ndarray=None) -> np.ndarray:
        if self.strategy == 'mean':
            return np.array([self.model] * len(x))
        elif self.strategy == 'mean_per_period':
            y = np.zeros(len(x))
            for i in range(4):
                y[x[self.column] == i] = self.model[i]

            return y
        else:
            return np.zeros(len(x))

    def fit_predict(self, x: pd.DataFrame, y: np.ndarray=None):
        self.fit(x, y)
        return self.predict(x)

    def save_model(self):
        if self.strategy == 'mean':
            joblib.dump(self, '../models/BaseModelMean.joblib')
        else:
            joblib.dump(self, '../models/station_1/BaseModelMeanPP.joblib')


class LightModel:
    def __init__(self, type_model: str = 'Regression', mode: str='create', hp_find: bool=False, **kwargs):
        self.type_model = type_model
        self.mode = mode
        self.model = None
        self.hparams = kwargs
        self.hp_find = hp_find

    def fit(self, x: pd.DataFrame=None, y: np.ndarray=None, x_val: pd.DataFrame=None, y_val: np.ndarray=None):
        if self.mode == 'load':
            if self.type_model == 'Regression':
                self.model = joblib.load('../models/LightModelRegression.joblib')
            else:
                self.model = joblib.load('../models/LightModelTree.joblib')
        else:


            if self.type_model == 'Regression':
                self.model = LinearRegression(**self.hparams).fit(x, y)
            else:
                self.model = DecisionTreeRegressor(**self.hparams).fit(x, y)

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
    def __init__(self, type_model: str = 'CatBoost', mode: str='create', hp_find: bool=False, **kwargs):
        self.type_model = type_model
        self.mode = mode
        self.model = None
        self.params = kwargs
        self.hp_find = hp_find

    def fit(self, x: pd.DataFrame=None, y: np.ndarray=None):
        if self.mode == 'load':
            if self.type_model == 'CatBoost':
                self.model = joblib.load('../models/station_1/CatBoost.joblib')
            elif self.type_model == 'XGBoost':
                self.model = joblib.load('../models/XGBoost.joblib')
            elif self.type_model == 'LightGBM':
                self.model = joblib.load('../models/LightGBM.joblib')
        else:
            if self.hp_find == True:
                self.params = Hyperparams(self.type_model).get_hyperparams(x, y)

            if self.type_model == 'CatBoost':
                self.model = CatBoostRegressor(**self.params).fit(x, y)
            elif self.type_model == 'XGBoost':
                self.model = XGBRegressor(**self.params).fit(x, y)
            elif self.type_model == 'LightGBM':
                self.model = LGBMRegressor(**self.params).fit(x, y)

        return self

    def predict(self, x: pd.DataFrame):
        return self.model.predict(x)

    def fit_predict(self, x: pd.DataFrame, y: np.ndarray=None):
        self.fit(x, y)
        return self.predict(x)

    def save_model(self, file_name: str='CatBoost.joblib'):
        joblib.dump(self, f'../models/{file_name}')




class Hyperparams:
    def __init__(self, model: str='CatBoost'):
        self.model = model
        self.hyperparams = dict()

    def get_hyperparams(self, x: pd.DataFrame, y: np.ndarray):
        if self.model == 'CatBoost':
            return self.hp_catboost(x, y)
        elif self.model == 'XGBoost':
            return self.hp_xgboost(x, y)
        elif self.model == 'LightGBM':
            return self.hp_lightgbm(x, y)
        else:
            return 0


    def hp_catboost(self, x: pd.DataFrame, y: np.ndarray):
        def objective(trial: optuna.trial.Trial):
            iterations = trial.suggest_int(low=1, high=1000, name='iterations')
            max_depth = trial.suggest_int(low=2, high=15, name='max_depth')
            learning_rate = trial.suggest_float(low=0.001, high=1, name='learning_rate')
            loss_function = trial.suggest_categorical('loss_function', ['Poisson', 'RMSE'])

            model = catboost.CatBoostRegressor(
                iterations=iterations,
                loss_function=loss_function,
                max_depth=max_depth,
                learning_rate=learning_rate,
                verbose=False
            )
            cvs = cross_val_score(estimator=model,
                                  X=x, y=y, scoring='neg_mean_squared_error', cv=5)

            return cvs.mean()

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)

        self.hyperparams = study.best_params
        return self.hyperparams


    def hp_xgboost(self, x: pd.DataFrame, y: np.ndarray):
        def objective(trial: optuna.trial.Trial):
            n_estimators = trial.suggest_int(low=1, high=1000, name='n_estimators')
            max_depth = trial.suggest_int(low=2, high=15, name='max_depth')
            learning_rate = trial.suggest_float(low=0.001, high=1, name='learning_rate')
            subsample = trial.suggest_float('subsample', 0, 1)
            model = XGBRegressor(n_estimators=n_estimators,
                                 max_depth=max_depth,
                                 learning_rate=learning_rate,
                                 subsample=subsample)

            cvs = cross_val_score(estimator=model,
                                  X=x, y=y, scoring='neg_mean_squared_error', cv=5)

            return cvs.mean()

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)

        self.hyperparams = study.best_params
        return self.hyperparams

    def hp_lightgbm(self, x: pd.DataFrame, y: np.ndarray):
        def objective(trial: optuna.trial.Trial):
            n_estimators = trial.suggest_int(low=1, high=1000, name='n_estimators')
            num_leaves = trial.suggest_int(low=2, high=150, name='num_leaves')
            learning_rate = trial.suggest_float(low=0.001, high=1, name='learning_rate')
            model = lightgbm.LGBMRegressor(n_estimators=n_estimators,
                                           learning_rate=learning_rate,
                                           num_leaves=num_leaves
                                           )

            cvs = cross_val_score(estimator=model,
                                  X=x, y=y, scoring='neg_mean_squared_error', cv=5)

            return cvs.mean()

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=50)

        self.hyperparams = study.best_params
        return self.hyperparams





def retrainer(id_gs: list[int], hp_find: list[bool], test_size: float=1):
    for ind in range(len(id_gs)):
        i = id_gs[ind]
        data = pd.read_csv(f'../data/data{i}.csv')

        prep = preprocessor.Preprocessor(strategy_nan='mean', strategy_cat='ohe', cols_cat=['weather'], test_size=test_size, shuffle=False)
        X_train, X_test, y_train, y_test = prep.pipeline(data=data)

        model = Boosting(type_model='CatBoost', hp_find=hp_find[ind], mode='create').fit(X_train, y_train)

        model.save_model(file_name=f'station_{i}/CatBoost.joblib')
        prep.save_pipline(file_name=f'station_{i}/pipeline.joblib')
