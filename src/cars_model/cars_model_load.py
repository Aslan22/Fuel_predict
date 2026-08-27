import kagglehub
import pandas as pd

path = kagglehub.dataset_download("deepcontractor/car-price-prediction-challenge")
data_cars = pd.read_csv(path + "\\car_price_prediction.csv")

vols_tank = {'Jeep': 80, 'Hatchback': 45, 'Sedan': 60, 'Microbus': 75, 'Goods wagon': 100,
             'Universal': 63, 'Coupe': 63, 'Minivan': 73, 'Cabriolet': 58, 'Limousine': 90,
             'Pickup': 90}

data_cars.drop(columns=['ID', 'Price'], inplace=True)
data_cars['Volume'] = 0
for i, x in vols_tank.items():
    data_cars.loc[data_cars['Category'] == i, 'Volume'] = x

data_cars.to_csv('cars_model.csv')
