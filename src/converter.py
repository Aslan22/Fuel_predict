import pandas as pd
import numpy as np

from src.utils.config import *
from src.utils.utils import *

print(data_columns)


class Converter:
    def __init__(self, events: pd.DataFrame = None, mode='a'):
        if events == None:
            self.events = pd.read_csv('../data/logs.csv')
        else:
            self.events = events

        self.mode = mode

    def to_data(self, is_clean=True):
        add_data = pd.DataFrame(columns=data_columns)

        if is_clean == True:
            year, month, day = (self.events.iloc[0, 'datetime'].year,
                                self.events.iloc[0, 'datetime'].month,
                                self.events.iloc[0, 'datetime'].day)

            for interval in range(4):
                time_delta0 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval]}')
                time_delta1 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval+1]}')

                data_ = self.events.loc[(time_delta0 <= self.events['datetime']) & (self.events['datetime'] < time_delta1)]

                add_data.loc[len(add_data)] = [year, month, day, calc_day_of_week(year, month, day), interval,
                                               np.random.choice(a=weather.keys(), p=weather.values()),
                                               calc_day_before_holidays(month, day),
                                               calc_day_after_holidays(month, day),
                                               np.random.choice(a=[0, 1], p=[0.999, 0.001]),
                                               None, None, None, None, None, None, None, np.sum(data_['vol'])
                                               ]
        else:
            group_by_date = {}

            for i in range(len(self.events)):
                year, month, day = (self.events.iloc[i, 'datetime'].dt.year,
                                    self.events.iloc[i, 'datetime'].dt.month,
                                    self.events.iloc[i, 'datetime'].dt.day)

                if  (year, month, day) in group_by_date:
                    group_by_date[(year, month, day)].append(self.events.iloc[i, :])
                else:
                    group_by_date[(year, month, day)] = [self.events.iloc[i, :]]


            for da in group_by_date.keys():
                year, month, day = da

                for interval in range(4):
                    time_delta0 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval]}')
                    time_delta1 = np.datetime64(f'{year:04d}-{month:02d}-{day:02d}T{time_intervals[interval + 1]}')
                    events_ = pd.DataFrame(group_by_date[da])

                    data_ = pd.DataFrame()[
                        (time_delta0 <= events_['datetime']) & (events_['datetime'] < time_delta1)]

                    add_data.loc[len(add_data)] = [year, month, day, calc_day_of_week(year, month, day), interval,
                                                   np.random.choice(a=weather.keys(), p=weather.values()),
                                                   calc_day_before_holidays(month, day),
                                                   calc_day_after_holidays(month, day),
                                                   np.random.choice(a=[0, 1], p=[0.999, 0.001]),
                                                   None, None, None, None, None, None, None, np.sum(data_['vol'])
                                                   ]


        if self.mode == 'a':
            add_data.to_csv('data/data.csv', mode='a', header=False)
        else:
            add_data.to_csv('data/data.csv', mode='w')
