"""Run the archived per-epoch RBF-SVR experiment on a station MAT file."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def load_stations(path):
    mat = loadmat(path)
    stations = mat.get("GNSS_IWV_Selected")
    if stations is None or stations.ndim != 2 or stations.shape[1] < 9:
        raise ValueError("Expected a GNSS_IWV_Selected matrix with at least nine columns.")
    # MATLAB cell entries and numeric arrays both store one scalar per field.
    numeric = np.array([
        [np.asarray(row[column]).item() for column in (1, 5, 4, 6, 8, 7)]
        for row in stations
    ], dtype=float)
    if not np.isfinite(numeric).all() or len(numeric) < 6:
        raise ValueError("Expected at least six rows with finite station fields.")
    return numeric[:, 0], numeric[:, 1:5], numeric[:, 5]


def evaluate(features, observed):
    """Preserve the two evaluation stages and hyperparameters of the notebook."""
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

    predicted = np.empty_like(observed)
    for index in range(len(observed)):
        training = np.arange(len(observed)) != index
        scaler = StandardScaler().fit(features[training])
        model = SVR(kernel="rbf", C=search.best_params_["C"])
        model.fit(scaler.transform(features[training]), observed[training])
        predicted[index] = model.predict(scaler.transform(features[index:index + 1]))[0]
    return search.best_params_["C"], holdout_rmse, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_file", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    station_id, features, observed = load_stations(args.station_file)
    best_c, holdout_rmse, predicted = evaluate(features, observed)
    difference = observed - predicted
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output_csv, np.column_stack((station_id, observed, predicted, difference)),
        delimiter=",", header="station_index,observed_iwv_mm,predicted_iwv_mm,residual_mm",
        comments="", fmt=["%.0f", "%.8g", "%.8g", "%.8g"]
    )
    print(f"rows={len(station_id)} C={best_c:g} holdout_rmse_mm={holdout_rmse:.3f} "
          f"loo_rmse_mm={np.sqrt(np.mean(difference ** 2)):.3f}")


if __name__ == "__main__":
    main()
