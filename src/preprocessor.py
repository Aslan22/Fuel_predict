import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import category_encoders as CE
import joblib

class Preprocessor:
    def __init__(self, strategy_nan: str='mean', const_nan: float=5000, strategy_cat: str='ohe', cols_cat=None, test_size: float=0.2, shuffle: bool=False, file_name: str='cat'):
        self.trans_ohe = None
        self.TE = None
        self.strategy_nan = strategy_nan
        self.strategy_cat = strategy_cat
        self.const_nan = const_nan
        self.test_size = test_size
        self.shuffle = shuffle


        if cols_cat is None:
            self.cols_cat = []
        else:
            self.cols_cat = cols_cat

    @staticmethod
    def nan_preprocessor(x: pd.DataFrame, y: np.ndarray=None, strategy: str='mean', const_nan: float=5000):
        if strategy == 'drop':
            return x.dropna(axis=1)
        elif strategy == 'mean':

            return x.fillna(x.select_dtypes(np.number).mean()).drop(columns=['lag30', 'lag365'])
        elif strategy == 'constant':
            return x.fillna(const_nan)
        else:
            return x, y

    def cat_preprocessor(self, x: pd.DataFrame, y: np.ndarray=None, strategy: str='ohe', phase: str='fit_transform', columns: list[str] = None):
        if columns is None:
            columns = []

        if strategy == 'ohe':

            if phase == 'fit':
                self.trans_ohe = ColumnTransformer(
                    transformers=[('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'), columns)],
                    remainder='passthrough'
                )

                return self.trans_ohe.fit(x)

            elif phase == 'transform':
                d = self.trans_ohe.transform(x)
                return pd.DataFrame(columns=self.trans_ohe.get_feature_names_out(), data=d)

            elif phase == 'fit_transform':
                self.trans_ohe = ColumnTransformer(
                    transformers=[('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'), columns)],
                    remainder='passthrough'
                )
                d = self.trans_ohe.fit_transform(x)
                return pd.DataFrame(columns=self.trans_ohe.get_feature_names_out(), data=d)
            else:
                return x

        elif strategy == 'target':
            if phase == 'fit':
                self.TE = CE.TargetEncoder(cols=columns, handle_unknown='ignore')
                return self.TE.fit(x, y)

            elif phase == 'transform':
                return self.TE.transform(x)

            elif phase == 'fit_transform':
                self.TE = CE.TargetEncoder(cols=columns, handle_unknown='ignore')
                return self.TE.fit_transform(x, y)
            else:
                return x
        elif strategy == 'freq':
            # допишу потом эту залупу
            return None
        else:
            return x, y

    def pipeline(self, data: pd.DataFrame):
        X, y = data.drop(columns=['demand']), data['demand']

        if self.test_size == 0:
            X = self.nan_preprocessor(X, y, strategy=self.strategy_nan)
            X = self.cat_preprocessor(X, y, strategy=self.strategy_cat, phase='fit_transform',
                                            columns=self.cols_cat)
            return X, None, y, None
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=self.test_size, shuffle=self.shuffle)
            X_train = self.nan_preprocessor(X_train, y_train, strategy=self.strategy_nan)
            X_train = self.cat_preprocessor(X_train, y_train, strategy=self.strategy_cat, phase='fit_transform', columns=self.cols_cat)

            X_test = self.nan_preprocessor(X_test, y_test, strategy=self.strategy_nan)
            X_test = self.cat_preprocessor(X_test, y_test, strategy=self.strategy_cat, phase='transform', columns=self.cols_cat)

            return X_train, X_test, y_train, y_test

    def save_pipline(self, file_name: str='pipline.joblib'):
        joblib.dump(self, '../models/{file_name}')
