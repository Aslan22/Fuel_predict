import numpy as np
import pandas as pd


from src.utils.config import count_fuel_station
import src.utils.config

coords_moscow = (55.755864, 37.617698)

gas_station_cnt = [150, 200, 300, 500, 750, 1000, 1500]
gas_station_p = [0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.05]
dic_litre = {150: 25000, 200: 30000, 300: 35000, 500: 40000, 750: 50000, 1000: 75000, 1500: 100000}


cnt = np.random.choice(a=gas_station_cnt, p=gas_station_p, size=count_fuel_station)
coords_lat = np.array(coords_moscow[0] + np.random.normal(size=count_fuel_station, loc=0, scale=0.1))
coords_lon = np.array(coords_moscow[1] + np.random.normal(size=count_fuel_station, loc=0, scale=0.1))

litres = np.array(dic_litre[x] for x in cnt)

gas_station = pd.DataFrame(columns=['coords_lat', 'coords_lon', 'traffic', 'volume'])
gas_station['coords_lat'] = coords_lat
gas_station['coords_lon'] = coords_lon
gas_station['traffic'] = cnt
gas_station['volume'] = litres

gas_station.to_csv('generated_gas_stations.csv')

