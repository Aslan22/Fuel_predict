import pandas as pd
import numpy as np

from src.utils.config import *
from src.utils.utils import *




class Converter:
    def __init__(self, events: pd.DataFrame = None, mode='a', file_name: str = 'data.csv', traffic=None):

        if traffic is None:
            self.traffic = [750, 750, 750, 750]
        else:
            self.traffic = traffic

        if events is None:
            self.events = pd.read_csv('../data/logs.csv')
        else:
            self.events = events

        self.id_gs = events.iloc[0]['id_gs']
        self.events.loc[:,'datetime'] = self.events['datetime'].apply(np.datetime64)

        self.mode = mode
        self.file_name = file_name

    def to_data(self):
        add_data = pd.DataFrame(columns=data_columns)

        group_by_date = {}
        for i in range(len(self.events)):
            year, month, day = (self.events.iloc[i]['datetime'].year,
                                self.events.iloc[i]['datetime'].month,
                                self.events.iloc[i]['datetime'].day)

            if  (year, month, day) in group_by_date:
                group_by_date[(year, month, day)].append(self.events.iloc[i, :])
            else:
                group_by_date[(year, month, day)] = [self.events.iloc[i, :]]


        for da in group_by_date.keys():
            year, month, day = da
            eve = pd.DataFrame(group_by_date[(year, month, day)]).reset_index(drop=True)

            for interval in range(4):
                time_delta0 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval]}')
                time_delta1 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval + 1]}')


                data_ = eve.loc[
                    (time_delta0 <= eve['datetime']) & (eve['datetime'] < time_delta1)]

                if len(data_) > self.traffic[interval] * 0.7:
                    add_data.loc[len(add_data)] = [year, month, day, calc_day_of_week(year, month, day), interval,
                                                   np.random.choice(a=list(weather.keys()), p=list(weather.values())),
                                                   calc_day_before_holidays(month, day),
                                                   calc_day_after_holidays(month, day),
                                                   np.random.choice(a=[0, 1], p=[0.999, 0.001]),
                                                   None, None, None, None, None, None, None,
                                                   np.sum(data_['vol'])
                                                    ]


        if self.mode == 'a':
            add_data.to_csv(f'../data/{self.file_name}', mode='a', header=False, index=False)
        else:
            if len(add_data) > 1:
                add_data['lag1'] = add_data['demand'].shift(1)

            if len(add_data) > 2:
                add_data['lag2'] = add_data['demand'].shift(2)

            if len(add_data) > 3:
                add_data['lag3'] = add_data['demand'].shift(3)

            if len(add_data) > 7:
                add_data['lag7'] = add_data['demand'].shift(7)

            if len(add_data) > 365:
                add_data['lag365'] = add_data['demand'].shift(365)
            if len(add_data) > 7:
                add_data.loc[7:, 'mean7'] = np.mean([add_data['demand'].shift(i)[7:] for i in range(1, 8)], axis=0)

            add_data.loc[:min(7, len(add_data)), 'mean7'] = np.mean(add_data['demand'])

            add_data.to_csv(f'../data/{self.file_name}', mode='w', index=False, sep=',')
