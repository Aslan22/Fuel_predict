from src.utils.config import russian_holidays, count_days_per_month
from src.utils.config import day_of_week
from src.utils.config import count_days_per_month
from datetime import datetime

def dist_day(m0, d0, m1, d1):
    if m0 > m1:
        m0, m1 = m1, m0
        d0, d1 = d1, d0

        days = count_days_per_month[m0] - d0 + d1 + 1
        for i in range(m0 + 1, m1):
            days += count_days_per_month[i]
        return 365 - days

    if m0 == m1:
        if d0 <= d1:
            return d1 - d0
        else:
            return 365 - (d0 - d1)

    days = count_days_per_month[m0] - d0 + d1 + 1
    for i in range(m0 + 1, m1):
        days += count_days_per_month[i]
    return days


def calc_day_before_holidays(month, day):
    return min(
        [dist_day(month, day, mo, da) for mo in range(1, 13) for da in russian_holidays[mo]]
    )


def calc_day_after_holidays(month, day):
    return min(
        [dist_day(mo, da, month, day) for mo in range(1, 13) for da in russian_holidays[mo]]
    )


def calc_day_of_week(year, month, day):
    da = datetime(year, month, day)
    return da.weekday()


class CustomDate:
    def __init__(self, year: int=2026, month: int=1, day: int=1, hour: int=0, minute: int=0):
        self.year = year
        self.month = month
        self.day = day
        self.hour = hour
        self.minute = minute

    def time(self):
        return f'{self.year}-{self.month:02d}-{self.day:02d}  {self.hour:02d}:{self.minute:02d}'

    def __str__(self):
        return self.time()

    def add(self, year: int=0, month: int=0, day: int=0, hour: int=0, minute: int=0):
        self.minute += minute
        d = self.minute // 60
        self.minute %= 60

        self.hour += hour + d
        d = self.hour // 24
        self.hour %= 24

        day_per_month = count_days_per_month[self.month]
        self.day += day + d

        if self.day > day_per_month:
            self.day = 1
            self.month += 1

        if self.month > 12:
            self.month = 1
            self.year += 1

    def info(self):
        return {
            'year': self.year,
            'month': self.month,
            'day': self.day,
            'hour': self.hour,
            'minute': self.minute
        }

