"""Prepare station epochs and attach archived, station-collocated ERA5 IWV."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def load_cells(path, variable, columns):
    rows = loadmat(path).get(variable)
    if rows is None or rows.ndim != 2 or rows.shape[1] != columns:
        raise ValueError(f"{path} must contain {variable} with {columns} columns.")
    return rows


def station_name(cell):
    return str(np.asarray(cell).item())


def select_epoch(observations, station_index, day, hour):
    days = np.fromiter((np.asarray(value).item() for value in observations[:, 2]), float)
    hours = np.fromiter((np.asarray(value).item() for value in observations[:, 3]), float)
    selected = observations[(days == day) & (hours == hour)].copy()
    if not len(selected):
        raise ValueError(f"No observations for day {day} at {hour:02d}:00 UTC.")
    first_row = {}
    for index, row in enumerate(selected):
        first_row.setdefault(station_name(row[0]), index)
    # The original re-selection script updated the first matching row for each code.
    for code, number in station_index:
        name = station_name(code)
        if name in first_row:
            selected[first_row[name], 1] = number
    return selected


def attach_era5(selected, baseline):
    by_station = {}
    for row in baseline:
        name = station_name(row[0])
        if name in by_station:
            raise ValueError(f"Duplicate station in baseline: {name}")
        by_station[name] = row
    combined = np.empty((len(selected), 10), dtype=object)
    combined[:, :9] = selected
    for index, row in enumerate(selected):
        name = station_name(row[0])
        reference = by_station.get(name)
        if reference is None:
            raise ValueError(f"Station missing from baseline: {name}")
        # Station numbering may differ. Epoch, location and GNSS values must agree.
        if any(not np.array_equal(row[col], reference[col]) for col in range(2, 9)):
            raise ValueError(f"Station metadata or observations differ: {name}")
        value = reference[9]
        if not np.isfinite(np.asarray(value).item()):
            raise ValueError(f"Non-finite ERA5 IWV for station: {name}")
        combined[index, 9] = value
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Recover one archived station epoch.")
    split.add_argument("observations", type=Path)
    split.add_argument("station_index", type=Path)
    split.add_argument("--day", type=int, required=True)
    split.add_argument("--hour", type=int, choices=(0, 6, 12, 18), required=True)
    split.add_argument("output", type=Path)
    join = commands.add_parser("attach-era5", help="Align stored ERA5 values by station code.")
    join.add_argument("stations", type=Path)
    join.add_argument("baseline", type=Path)
    join.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "split":
        if not 1 <= args.day <= 365:
            parser.error("--day must be between 1 and 365 for the 2022 archive.")
        observations = load_cells(args.observations, "GNSS_IWV", 9)
        station_index = load_cells(args.station_index, "GNSS_name_unique", 2)
        variable = "GNSS_IWV_Selected"
        rows = select_epoch(observations, station_index, args.day, args.hour)
    else:
        selected = load_cells(args.stations, "GNSS_IWV_Selected", 9)
        baseline = load_cells(args.baseline, "output_era5_iwv", 10)
        variable = "output_era5_iwv"
        rows = attach_era5(selected, baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        savemat(output, {variable: rows}, do_compression=True)
    print(f"Wrote {len(rows)} station rows to {args.output}")


if __name__ == "__main__":
    main()
