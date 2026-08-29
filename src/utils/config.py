time_intervals = ['00:00:00', '06:00:00', '12:00:00', '18:00:00', '23:59:59']
day_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
weather = {'sunny': 0.35, 'cloudy': 0.35, 'rainy': 0.2, 'snowy': 0.1}
count_days_per_month = [-1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

logs_columns = ['year', 'month', 'day', 'time', 'car', 'vol', 'id_station']
data_columns = [
    'year', 'month', 'day', 'day_week', 'period', 'weather',
    'days_before_holiday', 'days_after_holiday', 'emergency',
    'lag1', 'lag2', 'lag3', 'lag7', 'lag30', 'lag365', 'mean7', 'demand'
]
count_fuel_station = 15

traffic_coeff = [1, 0.5, 0.5, 0.5, 0.5, 1, 1, 1.5, 1.5, 1.5, 1.5, 1, 1, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 1.5, 1, 1, 1, 1]

russian_holidays = {
    1: [1, 2, 3, 4, 5, 6, 7, 8],
    2: [14, 23],
    3: [8],
    4: [],
    5: [1, 2, 3, 9, 10],
    6: [12],
    7: [],
    8: [],
    9: [1],
    10: [],
    11: [4],
    12: []
}
