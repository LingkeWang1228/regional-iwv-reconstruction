"""Run the archived RBF-SVR comparison with radiosondes for one epoch."""

import argparse
import csv
from pathlib import Path

import numpy as np

from prepare_station_epoch import load_cells, station_name
from regional_svr import fit_epoch, load_stations


def read_coordinates(path):
    coordinates = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            name, latitude, longitude = fields[:3]
            coordinates.setdefault(name, (float(longitude), float(latitude)))
    return coordinates


def load_radiosonde_epoch(stations, radiosondes, coordinate_file, variable="GNSS_IWV_Selected"):
    raw = load_cells(stations, variable, 10 if variable == "output_era5_iwv" else 9)
    if not len(raw):
        raise ValueError("The GNSS input contains no rows.")
    epochs = {tuple(np.asarray(row[col]).item() for col in (2, 3)) for row in raw}
    if len(epochs) != 1:
        raise ValueError("The GNSS input must contain a single day and hour.")
    day, hour = epochs.pop()
    sondes = load_cells(radiosondes, "sortedC_clean", 8)
    matched = [row for row in sondes if tuple(np.asarray(row[col]).item() for col in (1, 2, 3))
               == (2022, day, hour)]
    if not matched:
        raise ValueError("No archived radiosonde records for that 2022 epoch.")
    coordinates = read_coordinates(coordinate_file)
    names = [station_name(row[0]) for row in matched]
    targets = np.array([(*coordinates[name], np.asarray(row[4]).item(), np.asarray(row[6]).item())
                        for name, row in zip(names, matched)], dtype=float)
    reference = np.array([np.asarray(row[7]).item() for row in matched], dtype=float)
    if not np.isfinite(targets).all() or not np.isfinite(reference).all():
        raise ValueError("Radiosonde fields must be finite.")
    return names, targets, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_file", type=Path)
    parser.add_argument("radiosonde_file", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    names, targets, reference = load_radiosonde_epoch(
        args.station_file, args.radiosonde_file, args.coordinates)
    _, features, observed, _ = load_stations(args.station_file)
    scaler, model, _ = fit_epoch(features, observed)
    predictions = model.predict(scaler.transform(targets))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", encoding="utf-8", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(("station_code", "radiosonde_iwv_mm", "predicted_iwv_mm", "residual_mm"))
        rows.writerows(zip(names, reference, predictions, reference - predictions))
    print(f"Wrote {len(names)} radiosonde comparisons.")


if __name__ == "__main__":
    main()
