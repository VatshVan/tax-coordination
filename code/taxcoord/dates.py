"""Trade dates, one in each tax year. `CAL.use(k)` switches to the first k dates."""

from datetime import date

import numpy as np

ALL_DATES = [date(2026, 8, 3), date(2027, 1, 4), date(2028, 1, 4), date(2029, 1, 4)]


class Calendar:
    def __init__(self, k=3):
        self.use(k)

    def use(self, k):
        self.days, self.K = ALL_DATES[:k], k
        self.years = [d.year for d in self.days]
        self.t = np.array([(d - self.days[0]).days / 365.25 for d in self.days])


CAL = Calendar()
