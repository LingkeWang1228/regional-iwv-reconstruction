# Regional integrated water vapour reconstruction

Lingke Wang and Hansjörg Kutterer developed a least-squares support vector machine approach to reconstruct integrated water vapour from GNSS observations across the Upper Rhine Graben and surrounding region.

## Paper

Wang, L., & Kutterer, H. (2025). An advanced regional integrated water vapor estimation model utilizing least squares support vector machine for the upper Rhine graben region. *GPS Solutions*, 29, 59. [Publisher version](https://doi.org/10.1007/s10291-024-01796-3) · [PDF in this repository](paper/wang-kutterer-2025-gps-solutions.pdf) · [KIT record](https://publikationen.bibliothek.kit.edu/1000180252)

The PDF is the unchanged version of record by Lingke Wang and Hansjörg Kutterer. It is distributed under the article’s [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/), subject to any separate credit lines in the article.

## Research data

The paper describes GNSS zenith total delay from the [Nevada Geodetic Laboratory](https://geodesy.unr.edu/), [ERA5](https://cds.climate.copernicus.eu/) reanalysis and [IGRA](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive) radiosonde reference observations. See the methods and notes in the article for the source details. Obtain inputs from their providers under the applicable terms.

## Code

| Component | Implementation |
| --- | --- |
| Per-epoch station experiment | [Python RBF-SVR workflow](code/regional_svr.py), extracted from the archived `svm_pre improve_figs` notebook and linked to the station MAT files in the original EGU 2024 re-test. |
| ERA5 model-level preprocessing | [MATLAB IWV collector](code/matlab/collect_era5_model_level_iwv.m), adapted from `ERA5_collect.m` with an input directory argument and separated from map generation. |
| Geospatial and evaluation utilities | [MATLAB utilities](code/matlab/) for regular-grid refinement, bilinear interpolation, station-height meteorological adjustment and exact-key IWV matching. |

### Run the station experiment

```bash
python -m pip install -r requirements.txt
python code/regional_svr.py /path/to/each_epoch/station_2022_201_18.mat outputs/stations.csv
```

The input is a MATLAB array or cell matrix named `GNSS_IWV_Selected`. The workflow uses columns 2 (station index), 5 (latitude), 6 (longitude), 7 (altitude), 8 (IWV in mm) and 9 (mean temperature), counted from one. The CSV contains observed and predicted IWV and observed-minus-predicted residuals.

This archived experiment uses scikit-learn RBF-SVR. The paper describes LS-SVM and the exact paper-matched implementation remains under review. The archived tuning stage scales the full epoch before a random 5% holdout, then selects C by five-fold cross-validation with `gamma="auto"`. The leave-one-out stage reuses C and fits its scaler per fold with the SVR default gamma. These are exploratory diagnostics and should not be treated as independent validation of the paper.

### Run the MATLAB ERA5 preprocessing

```matlab
addpath('code/matlab')
data_mat = collect_era5_model_level_iwv('path/to/era5_model_level_exports');
```

The input directory contains `lat_ml.mat`, `lon_ml.mat`, `layer_ml.mat`, `Time_ml.mat`, `gp_on_ml.mat`, `lnsp_ml.mat`, `spe_hum_ml.mat`, `Tem_ml.mat` and the matching `height_table.csv`. Each MAT file stores an array named `num`. Time rows hold year, day of year and UTC hour. Geopotential is indexed by level, latitude and longitude, and temperature and specific humidity by time, level, latitude and longitude. The collector retains the original coefficient table offset of 61 lines and returns longitude, latitude, time, the layer profile and column IWV in kg/m². It requires the matching archived model-level exports. The pressure-level directory supplied the grid-refinement utility.
