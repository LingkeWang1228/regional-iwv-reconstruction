"""Run the archived terrain-grid RBF-SVR workflow for one epoch."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from regional_svr import fit_epoch, load_stations


def read_grid(folder, temperature_file):
    lat = loadmat(folder / "latitudes.mat", squeeze_me=True)["latitudes"]
    lon = loadmat(folder / "longitudes.mat", squeeze_me=True)["longitudes"]
    elevation = loadmat(folder / "elevation_data.mat")["elevation_grid"]
    temperature = loadmat(temperature_file)["weighted_temp_mat"]
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    shape = (lat.size, lon.size)
    if lat.ndim != 1 or lon.ndim != 1 or elevation.shape != shape or temperature.shape != shape:
        raise ValueError(f"Expected a latitude-by-longitude grid with shape {shape}.")
    longitude, latitude = np.meshgrid(lon, lat)
    features = np.column_stack((longitude.ravel(), latitude.ravel(), elevation.ravel(), temperature.ravel()))
    if not np.isfinite(features).all():
        raise ValueError("Grid features must all be finite.")
    return lat, lon, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_file", type=Path, help="Archived ERA5_IWV.mat")
    parser.add_argument("grid_folder", type=Path)
    parser.add_argument("temperature_file", type=Path)
    parser.add_argument("output_mat", type=Path)
    args = parser.parse_args()
    lat, lon, grid = read_grid(args.grid_folder, args.temperature_file)
    _, features, observed, _ = load_stations(args.station_file, with_era5=True)
    scaler, model, best_c = fit_epoch(features, observed)
    iwv = model.predict(scaler.transform(grid)).reshape(lat.size, lon.size)
    args.output_mat.parent.mkdir(parents=True, exist_ok=True)
    with args.output_mat.open("xb") as output:
        savemat(output, {"latitudes": lat, "longitudes": lon, "iwv_mm": iwv}, do_compression=True)
    print(f"Wrote a {lat.size} x {lon.size} IWV grid; C={best_c:g}")


if __name__ == "__main__":
    main()
