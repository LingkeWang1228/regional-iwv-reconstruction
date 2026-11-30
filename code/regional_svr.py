"""Run the archived per-epoch RBF-SVR experiment on a station MAT file."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def load_stations(path, with_era5=False):
    mat = loadmat(path)
    name = "output_era5_iwv" if with_era5 else "GNSS_IWV_Selected"
    columns = (1, 5, 4, 6, 8, 7, 9) if with_era5 else (1, 5, 4, 6, 8, 7)
    stations = mat.get(name)
    if stations is None or stations.ndim != 2 or stations.shape[1] <= max(columns):
        raise ValueError(f"Expected {name} with at least {max(columns) + 1} columns.")
    # MATLAB cell entries and numeric arrays both store one scalar per field.
    numeric = np.array([
        [np.asarray(row[column]).item() for column in columns]
        for row in stations
    ], dtype=float)
    if not np.isfinite(numeric).all() or len(numeric) < 6:
        raise ValueError("Expected at least six rows with finite station fields.")
    return numeric[:, 0], numeric[:, 1:5], numeric[:, 5], numeric[:, 6] if with_era5 else None


def tune_epoch(features, observed):
    """Preserve the tuning stage and hyperparameters of the notebook."""
    scaled = StandardScaler().fit_transform(features)
    train_x, test_x, train_y, test_y = train_test_split(
        scaled, observed, test_size=0.05, random_state=42
    )
    search = GridSearchCV(
        SVR(), {"kernel": ["rbf"], "C": np.arange(0.1, 100.0, 0.1), "gamma": ["auto"]},
        cv=5, scoring="neg_mean_squared_error"
    )
    search.fit(train_x, train_y)
    holdout_rmse = np.sqrt(np.mean((test_y - search.predict(test_x)) ** 2))
    return search.best_params_["C"], holdout_rmse


def evaluate(features, observed):
    best_c, holdout_rmse = tune_epoch(features, observed)
    predicted = np.empty_like(observed)
    for index in range(len(observed)):
        training = np.arange(len(observed)) != index
        scaler = StandardScaler().fit(features[training])
        model = SVR(kernel="rbf", C=best_c)
        model.fit(scaler.transform(features[training]), observed[training])
        predicted[index] = model.predict(scaler.transform(features[index:index + 1]))[0]
    return best_c, holdout_rmse, predicted


def fit_epoch(features, observed):
    best_c, _ = tune_epoch(features, observed)
    scaler = StandardScaler().fit(features)
    model = SVR(kernel="rbf", C=best_c).fit(scaler.transform(features), observed)
    return scaler, model, best_c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_file", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--with-era5", action="store_true", help="Read output_era5_iwv and include the stored baseline.")
    args = parser.parse_args()
    if args.output_csv.suffix.lower() != ".csv":
        parser.error("The output file must end in .csv.")
    station_id, features, observed, era5 = load_stations(args.station_file, args.with_era5)
    best_c, holdout_rmse, predicted = evaluate(features, observed)
    difference = observed - predicted
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    output = [station_id, observed, predicted, difference]
    header = "station_index,observed_iwv_mm,predicted_iwv_mm,residual_mm"
    formats = ["%.0f", "%.8g", "%.8g", "%.8g"]
    if era5 is not None:
        output.extend((era5, observed - era5))
        header += ",era5_iwv_mm,era5_residual_mm"
        formats.extend(("%.8g", "%.8g"))
    np.savetxt(args.output_csv, np.column_stack(output), delimiter=",",
               header=header, comments="", fmt=formats)
    print(f"rows={len(station_id)} C={best_c:g} holdout_rmse_mm={holdout_rmse:.3f} "
          f"loo_rmse_mm={np.sqrt(np.mean(difference ** 2)):.3f}")


if __name__ == "__main__":
    main()
