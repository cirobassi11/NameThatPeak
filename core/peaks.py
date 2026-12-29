"""Mountain peaks from OpenStreetMap."""

import json
import os
import requests
import config

def download_peaks() -> list[dict]:
    """Download the peaks of the area that have a name and an elevation."""
    south, west, north, east = config.PEAKS_AREA_DEG
    query = f'[out:json][timeout:{config.OVERPASS_TIMEOUT_S}]; node[natural=peak][name][ele~"^[0-9.]+$"]({south},{west},{north},{east}); out;'
    response = requests.post(config.OVERPASS_URL, data={"data": query}, headers={"User-Agent": config.HTTP_USER_AGENT}, timeout=config.OVERPASS_TIMEOUT_S)
    response.raise_for_status()                 # stops with an error if the server did not answer correctly

    peaks = []
    for node in response.json()["elements"]:    # a node is a point on the map
        tags = node["tags"]                     # its properties: name, elevation, ...
        peaks.append({
            "name": tags.get("name:it", tags["name"]),      # Italian name if there is one, otherwise the main name
            "latitude_deg": node["lat"],
            "longitude_deg": node["lon"],
            "elevation_m": float(tags["ele"]),              # the server sends it as text
        })
    return peaks

def load_peaks() -> list[dict]:
    """Return the peaks: they are downloaded only the first time, then read from the file."""
    if not os.path.exists(config.PEAKS_FILE):
        peaks = download_peaks()
        with open(config.PEAKS_FILE, "w", encoding="utf-8") as file:
            json.dump(peaks, file, ensure_ascii=False)
    with open(config.PEAKS_FILE, encoding="utf-8") as file:
        return json.load(file)