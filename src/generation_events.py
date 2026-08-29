import time
import threading
from datetime import datetime
import json
from pathlib import Path
from src.gas_stations.generation_stations import gas_station
from src.utils.config import count_fuel_station
import src.utils.config
from utils import utils, config
import numpy as np
import pandas as pd
import csv
from src.converter import Converter


cars_model: pd.DataFrame

def get_distribution(traffic, coeff) -> np.ndarray:
    e = np.array(coeff)
    e = np.exp(e) / np.sum(np.exp(e))
    return np.array(traffic) * e

events = []


def get_traffic_per_interval(traffic):
    traffic = get_distribution(traffic, config.traffic_coeff)
    return [sum(traffic[:6]), sum(traffic[6:12]), sum(traffic[12:18]), sum(traffic[18:])]


def generate_logs(id_gs: int = 0, traffic_per_day: int = 0, collect_hours: int = 24):

    global cars_model

    try:
        with open('utils/date_time_now.json', 'r') as date_time_now:
            date_now = utils.CustomDate(**json.load(date_time_now))
    except Exception as exc:
        tn = datetime.now()
        date_now = utils.CustomDate(tn.year, tn.month, tn.day, tn.hour, tn.minute)

        with open('utils/date_time_now.json', 'w') as date_time_now:
            json.dump(date_now.info(), date_time_now)

    traffic = get_distribution(traffic_per_day*np.random.normal(loc=1, scale=0.2), config.traffic_coeff)


    for hour in range(collect_hours):

        ho = date_now.hour
        for it in range(int(traffic[ho])):
            car = cars_model.sample(1)
            vol = min(car.Volume.item(), car.Volume.item() * max(0.2, np.random.normal(0.7, 0.2)))

            str_datetime = (f'{date_now.year:04d}-{date_now.month:02d}-{date_now.day:02d}'
                            f'T{date_now.hour:02d}:{date_now.minute:02d}:00')

            event = {
                'datetime': np.datetime64(str_datetime),
                'car': f'{car.Manufacturer.item()} {car.Model.item()}',
                'vol': vol,
                'id_gs': id_gs
            }
            mnt = max(1, int(60/traffic[ho] * np.random.normal(1, 0.2)))

            date_now.add(minute=mnt)
            if ho != date_now.hour:
                break
            events.append(event)

        if date_now.hour == ho:
            date_now.add(hour=1)
            date_now.minute = 0



def run_collect(mode: str='w', batch: str = 'logs', collect_hours: int = 24 ):

    global cars_model

    cars_model = pd.read_csv('cars_model/cars_model.csv')
    gas_stations = pd.read_csv('gas_stations/generated_gas_stations.csv')

    threads = []


    for id_gs in range(count_fuel_station):
        thr = threading.Thread(target=generate_logs,
                                        args=(id_gs, gas_stations['traffic'].iloc[id_gs], collect_hours), daemon=False)
        thr.start()
        threads.append(thr)


    while any([t.is_alive() for t in threads]):
        continue

    events.sort(key=lambda x: x['datetime'])

    with open('utils/date_time_now.json', 'w') as file:
        ti = events[-1]['datetime'].astype(datetime)
        ye, mo, da, ho, mi = (ti.year, ti.month, ti.day, ti.hour, ti.minute)

        json.dump({
            'year':ye,
            'month':mo,
            'day':da,
            'hour':ho,
            'minute':mi
        },
            file)

    csv_path = Path('../data/logs.csv')
    logs_df = pd.DataFrame(events)

    if csv_path.exists():
        logs_df.to_csv('../data/logs.csv', mode='a', header=False, index=False)
    else:
        logs_df.to_csv('../data/logs.csv', mode='w', header=True, index=False)


    if batch == 'logs':
         logs_df = pd.read_csv('../data/logs.csv')

    for i in range(count_fuel_station):
        conv = Converter(logs_df.loc[logs_df['id_gs'] == i], mode=mode, file_name=f'data{i}.csv', traffic=get_traffic_per_interval(gas_stations.iloc[i]['traffic']))
        conv.to_data()








