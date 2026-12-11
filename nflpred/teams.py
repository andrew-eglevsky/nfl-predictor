"""Team metadata: franchise continuity across relocations, stadium coordinates, time zones.

Raw nflverse abbreviations are era-specific (OAK -> LV in 2020, SD -> LAC in 2017,
STL -> LA in 2016). Ratings follow the *franchise*; travel uses the *raw* abbreviation
so the stadium location is right for that era.
"""
import math

FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def franchise(abbr: str) -> str:
    return FRANCHISE.get(abbr, abbr)


# (lat, lon, standard UTC offset of the home time zone)
STADIUM = {
    "ARI": (33.528, -112.263, -7), "ATL": (33.755, -84.401, -5), "BAL": (39.278, -76.623, -5),
    "BUF": (42.774, -78.787, -5), "CAR": (35.226, -80.853, -5), "CHI": (41.862, -87.617, -6),
    "CIN": (39.095, -84.516, -5), "CLE": (41.506, -81.700, -5), "DAL": (32.748, -97.093, -6),
    "DEN": (39.744, -105.020, -7), "DET": (42.340, -83.046, -5), "GB": (44.501, -88.062, -6),
    "HOU": (29.685, -95.411, -6), "IND": (39.760, -86.164, -5), "JAX": (30.324, -81.637, -5),
    "KC": (39.049, -94.484, -6), "LA": (33.953, -118.339, -8), "LAC": (33.953, -118.339, -8),
    "LV": (36.091, -115.184, -8), "MIA": (25.958, -80.239, -5), "MIN": (44.974, -93.258, -6),
    "NE": (42.091, -71.264, -5), "NO": (29.951, -90.081, -6), "NYG": (40.814, -74.074, -5),
    "NYJ": (40.814, -74.074, -5), "OAK": (37.751, -122.201, -8), "PHI": (39.901, -75.168, -5),
    "PIT": (40.447, -80.016, -5), "SD": (32.783, -117.120, -8), "SEA": (47.595, -122.332, -8),
    "SF": (37.403, -121.970, -8), "STL": (38.633, -90.188, -6), "TB": (27.976, -82.503, -5),
    "TEN": (36.166, -86.771, -6), "WAS": (38.908, -76.864, -5),
}


def haversine_km(a: str, b: str) -> float:
    """Great-circle distance between two teams' home stadiums (km)."""
    if a not in STADIUM or b not in STADIUM:
        return 0.0
    lat1, lon1, _ = STADIUM[a]
    lat2, lon2, _ = STADIUM[b]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def tz_offset(abbr: str) -> int:
    return STADIUM.get(abbr, (0, 0, -5))[2]
