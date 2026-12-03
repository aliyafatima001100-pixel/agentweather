# US EPA AQI breakpoints (PM2.5 uses the 2024 revision): (conc_low, conc_high, aqi_low, aqi_high)
PM25_BREAKS = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
               (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
PM10_BREAKS = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
               (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]


def _sub_index(c, breaks):
    if c is None or c != c or c < 0:
        return None
    for lo, hi, ilo, ihi in breaks:
        if c <= hi:
            return round((ihi - ilo) / (hi - lo) * (c - lo) + ilo)
    return 500


def us_aqi(pm25=None, pm10=None):
    """AQI = the worst (highest) sub-index of PM2.5 and PM10."""
    if pm25 is not None and pm25 == pm25:
        pm25 = int(pm25 * 10) / 10      # EPA truncates PM2.5 to 0.1
    if pm10 is not None and pm10 == pm10:
        pm10 = int(pm10)                # and PM10 to an integer
    subs = [s for s in (_sub_index(pm25, PM25_BREAKS), _sub_index(pm10, PM10_BREAKS))
            if s is not None]
    return max(subs) if subs else None


if __name__ == "__main__":
    print(us_aqi(127.44, 228.29))       # should print 203
    print(us_aqi(10.0, 40))             # should print 53