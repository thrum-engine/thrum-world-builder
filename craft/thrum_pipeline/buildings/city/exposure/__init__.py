"""Water history for static vertical surfaces, in local SDK metres."""
from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class History:
    low_m: float
    mean_m: float
    high_m: float
    surge_m: float
    bed_m: float
    threshold_m: float
    connected: bool
    kind: str
    age_years: float
    splash_m: float
    shelter: float

    def __post_init__(self):
        if self.kind not in {"river", "coast"} or type(self.connected) is not bool:
            raise ValueError("Expected river or coast and measured connectivity")
        for key, value in vars(self).items():
            if key not in {"kind", "connected"} and (type(value) not in (int, float) or not isfinite(value)):
                raise ValueError("Invalid history field " + key)
        if not self.low_m <= self.mean_m <= self.high_m <= self.surge_m:
            raise ValueError("Water stages must rise in order")
        if not (0 <= self.age_years <= 500 and 0 <= self.shelter <= 1 and 0 <= self.splash_m <= 4):
            raise ValueError("Use years, fractional shelter and a splash reach in metres")

    @property
    def maturity(self):
        return 1 - exp(-self.age_years / 7)

    def reaches(self, height):
        return self.connected and height >= max(self.bed_m, self.threshold_m)

    @property
    def spray_line(self):
        return self.high_m + (1 - self.shelter) * self.splash_m

    def growth_band(self, bottom, top):
        """Persistent marine growth requires routine contact and room above the bed."""
        low = max(self.bed_m, self.low_m, bottom)
        high = min(self.high_m, top)
        if (self.kind == "coast" and self.maturity > .25 and self.reaches(self.high_m)
                and high - low > .037):
            return (low, high)
        return None
