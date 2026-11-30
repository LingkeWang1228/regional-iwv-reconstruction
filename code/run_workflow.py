"""Run a station-epoch IWV workflow with RBF-SVR, LS-SVM or both."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from lssvm import LSSVMRegressor
from predict_iwv_grid import read_grid
from predict_radiosonde import load_radiosonde_epoch
from prepare_station_epoch import load_cells, station_name
from regional_svr import load_stations


def search_model(model, features, observed):
    estimator = SVR(kernel="rbf") if model == "rbf-svr" else LSSVMRegressor()
    pipeline = make_pipeline(StandardScaler(), estimator)
    prefix = pipeline.steps[-1][0] + "__"
    search = GridSearchCV(
        pipeline,
        {prefix + "C": [0.1, 1, 10, 100], prefix + "gamma": [0.025, 0.25, 2.5]},
        cv=KFold(n_splits=4, shuffle=True, random_state=42),
        scoring="neg_mean_squared_error",
        error_score="raise",
    )
    return search.fit(features, observed)


def metrics(observed, estimated):
    residual = observed - estimated
    return {
        "rmse_mm": float(np.sqrt(np.mean(residual ** 2))),
        "mae_mm": float(np.mean(np.abs(residual))),
        "mean_observed_minus_predicted_mm": float(np.mean(residual)),
    }


def predict_grid(estimator, features, batch_size=8192):
    # Bound the size of the LS-SVM prediction kernel on full-resolution grids.
    return np.concatenate([
        estimator.predict(features[start:start + batch_size])
        for start in range(0, len(features), batch_size)
    ])


def write_comparison(path, id_column, ids, observed, predictions, era5=None):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        fields = (id_column, "observed_iwv_mm", "predicted_iwv_mm", "residual_mm")
        columns = [ids, observed, predictions, observed - predictions]
        if era5 is not None:
            fields += ("era5_iwv_mm", "era5_residual_mm")
            columns.extend((era5, observed - era5))
        writer.writerow(fields)
        writer.writerows(zip(*columns))


def run_model(name, folder, ids, features, observed, era5, grid, radiosondes):
    folder.mkdir()
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    predicted = np.empty_like(observed)
    for training, test in outer.split(features):
        fitted = search_model(name, features[training], observed[training])
        predicted[test] = fitted.predict(features[test])

    write_comparison(folder / "stations.csv", "station_code", ids, observed, predicted, era5)
    final = search_model(name, features, observed)
    summary = {
        "model": name,
        "station_count": len(ids),
        "station_validation": "5 outer folds, 4 inner tuning folds, seed 42",
        "station_out_of_fold": metrics(observed, predicted),
        "full_epoch_parameters": {k.split("__", 1)[1]: v for k, v in final.best_params_.items()},
    }
    if era5 is not None:
        summary["era5_baseline_on_same_stations"] = metrics(observed, era5)
    if grid is not None:
        lat, lon, target = grid
        iwv = predict_grid(final, target).reshape(lat.size, lon.size)
        savemat(folder / "iwv_grid.mat", {"latitudes": lat, "longitudes": lon, "iwv_mm": iwv},
                do_compression=True)
    if radiosondes is not None:
        names, target, reference = radiosondes
        estimates = final.predict(target)
        write_comparison(folder / "radiosondes.csv", "station_code", names, reference, estimates)
        summary["radiosonde_comparison"] = metrics(reference, estimates)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def load_csv_epoch(path, with_era5):
    numeric_columns = ["longitude", "latitude", "elevation_m", "mean_temperature_k", "iwv_mm"]
    if with_era5:
        numeric_columns.append("era5_iwv_mm")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = ["station_code", *numeric_columns]
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV fields: {', '.join(sorted(missing))}")
        rows = list(reader)
    if len(rows) < 6:
        raise ValueError("Expected at least six station rows in the input CSV.")
    values = np.array([[float(row[name]) for name in numeric_columns] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("CSV station fields must be finite.")
    ids = [row["station_code"].strip() for row in rows]
    return ids, values[:, :4], values[:, 4], values[:, 5] if with_era5 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_file", type=Path)
    parser.add_argument("output_dir", type=Path, help="A new directory for model outputs.")
    parser.add_argument("--model", choices=("rbf-svr", "ls-svm", "both"), default="both")
    parser.add_argument("--with-era5", action="store_true")
    parser.add_argument("--grid-folder", type=Path)
    parser.add_argument("--grid-temperature", type=Path)
    parser.add_argument("--radiosondes", type=Path)
    parser.add_argument("--radiosonde-coordinates", type=Path)
    args = parser.parse_args()
    if bool(args.grid_folder) != bool(args.grid_temperature):
        parser.error("Supply both --grid-folder and --grid-temperature.")
    if bool(args.radiosondes) != bool(args.radiosonde_coordinates):
        parser.error("Supply both --radiosondes and --radiosonde-coordinates.")
    if args.output_dir.exists():
        parser.error("The output directory already exists.")
    variable = "output_era5_iwv" if args.with_era5 else "GNSS_IWV_Selected"
    if args.station_file.suffix.lower() == ".csv":
        if args.radiosondes:
            parser.error("Radiosonde comparison requires a MAT input with a day and hour.")
        try:
            ids, features, observed, era5 = load_csv_epoch(args.station_file, args.with_era5)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
    else:
        station_rows = load_cells(args.station_file, variable, 10 if args.with_era5 else 9)
        epochs = {tuple(np.asarray(row[col]).item() for col in (2, 3)) for row in station_rows}
        if len(epochs) != 1:
            parser.error("Supply records from exactly one station epoch.")
        ids = [station_name(row[0]) for row in station_rows]
        _, features, observed, era5 = load_stations(args.station_file, args.with_era5)
    if len(set(ids)) != len(ids) or any(not code.strip() for code in ids):
        parser.error("Station codes must be non-empty and unique for station-based folds.")
    grid = read_grid(args.grid_folder, args.grid_temperature) if args.grid_folder else None
    radiosondes = None
    if args.radiosondes:
        radiosondes = load_radiosonde_epoch(args.station_file, args.radiosondes,
                                           args.radiosonde_coordinates, variable)
    names = ("rbf-svr", "ls-svm") if args.model == "both" else (args.model,)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        staging = Path(tmp) / "results"
        staging.mkdir()
        for name in names:
            run_model(name, staging / name, ids, features, observed, era5, grid, radiosondes)
        staging.rename(args.output_dir)
    print(f"Completed {', '.join(names)}. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
