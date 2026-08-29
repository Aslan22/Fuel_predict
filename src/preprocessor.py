import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import category_encoders as CE

class Preprocessor:
    def __init__(self):
        self.trans_ohe = None
        self.TE = None


    @staticmethod
    def nan_preprocessor(x: pd.DataFrame, y: np.ndarray=None, strategy: str='drop', const_nan: float=5000):
        if strategy == 'drop':
            d = x.dropna(axis=1)
            msk = np.sum(d.isna(), axis=1) > 0

            return d.loc[msk, :], y[msk]
        elif strategy == 'mean':
            return x.fillna(x.select_dtypes(np.number).mean())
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

