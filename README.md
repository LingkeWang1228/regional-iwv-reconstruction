# Regional integrated water vapour reconstruction

Lingke Wang and Hansjörg Kutterer developed a least-squares support vector machine approach to reconstruct integrated water vapour from GNSS observations across the Upper Rhine Graben and surrounding region.

> **Research code scope.** The article reports a least-squares support vector machine (LS-SVM). The comparison workflow below includes a new LS-SVM regression implementation alongside RBF-SVR. The original source behind the paper's reported scores remains unconfirmed. The archived notebook-derived scripts reproduce selected RBF-SVR outputs and remain available separately.

## Paper

Wang, L., & Kutterer, H. (2025). An advanced regional integrated water vapor estimation model utilizing least squares support vector machine for the upper Rhine graben region. *GPS Solutions*, 29, 59. [Publisher version](https://doi.org/10.1007/s10291-024-01796-3) · [PDF in this repository](paper/wang-kutterer-2025-gps-solutions.pdf) · [KIT record](https://publikationen.bibliothek.kit.edu/1000180252)

The PDF is the unchanged version of record by Lingke Wang and Hansjörg Kutterer. It is distributed under the article’s [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/), subject to any separate credit lines in the article.

## Research data

The paper describes GNSS zenith total delay from the [Nevada Geodetic Laboratory](https://geodesy.unr.edu/), [ERA5](https://cds.climate.copernicus.eu/) reanalysis and [IGRA](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive) radiosonde reference observations. See the methods and notes in the article for the source details. Obtain inputs from their providers under the applicable terms.

## Code

### Quick start with one test file

```bash
python -m pip install -r requirements.txt
python code/run_workflow.py testdata/stations.csv outputs/demo --model both --with-era5
```

**Input:** [`testdata/stations.csv`](testdata/stations.csv) contains 12 synthetic stations for one example epoch. The locations, IWV targets and ERA5-style baseline values are illustrative. The demo requires no downloaded datasets.

**Output:** `outputs/demo/rbf-svr/` and `outputs/demo/ls-svm/` each contain `stations.csv` with out-of-fold predictions and residuals, and `metrics.json` with error metrics, baseline metrics and selected hyperparameters. Use a new output directory for each run.

### Run with your own input

Use `--model rbf-svr` or `--model ls-svm` to run just one model. Supply one UTC epoch with distinct station codes. For the additional outputs below, use files for the same epoch. The output directory must be new.

For CSV input, the required columns are `station_code`, `longitude`, `latitude`, `elevation_m`, `mean_temperature_k` and `iwv_mm`. Add `era5_iwv_mm` when using `--with-era5`. Provide at least six distinct station rows. The grid and radiosonde options below use separately supplied inputs.

```bash
python code/run_workflow.py /path/to/ERA5_IWV.mat outputs/day208_full --model both --with-era5 --grid-folder /path/to/All_final_iwv_gene --grid-temperature /path/to/weig_tem_208_6.mat --radiosondes /path/to/Radiosonde_2022_iwv_mean_sorted_clean.mat --radiosonde-coordinates /path/to/radiosonde_list.txt
```

Each model gets its own directory with out-of-fold `stations.csv` and `metrics.json`. With `--with-era5`, the input must contain `output_era5_iwv`. The CSV includes the archived ERA5 reference and the metrics compare it on the evaluated station rows. Optional grid and radiosonde inputs produce `iwv_grid.mat` and `radiosondes.csv` using the model refit on the full GNSS epoch. To use the re-test station set with ERA5, first run the alignment command below.

Both models use the same five outer station folds and four inner tuning folds. Feature scaling is fitted inside each training fold. Both tune `C` over 0.1, 1, 10 and 100 and RBF `gamma` over 0.025, 0.25 and 2.5. RBF-SVR uses scikit-learn with epsilon fixed at 0.1 mm. LS-SVM solves the squared-error regression system with an unpenalized intercept, using `K + I/C` and `K(x,z) = exp(-gamma * ||x-z||^2)`. These defaults define the new comparison protocol. The resulting metrics describe the supplied epoch and do not reproduce the published study's experimental scores.

### Archived components

| Component | Implementation |
| --- | --- |
| Station epoch and ERA5 alignment | [Python preparation CLI](code/prepare_station_epoch.py) for recovering archived GNSS station epochs and matching stored ERA5 IWV by station code. |
| Per-epoch station experiment | [Python RBF-SVR workflow](code/regional_svr.py), extracted from the archived `svm_pre improve_figs` notebook and linked to the station MAT files in the original EGU 2024 re-test. |
| Terrain-grid experiment | [Python grid predictor](code/predict_iwv_grid.py), adapted from `DEM_final_iwv_generation.ipynb` in the original `DATA_FUSION` workspace. |
| Radiosonde comparison | [Python radiosonde predictor](code/predict_radiosonde.py), adapted from `EGU-Radiosonde.ipynb` in the same workspace. |
| ERA5 model-level preprocessing | [MATLAB IWV collector](code/matlab/collect_era5_model_level_iwv.m), adapted from `ERA5_collect.m` with an input directory argument and separated from map generation. |
| Geospatial and evaluation utilities | [MATLAB utilities](code/matlab/) for regular-grid refinement, bilinear interpolation, station-height meteorological adjustment and exact-key IWV matching. |

### Run the station experiment

```bash
python -m pip install -r requirements.txt
python code/regional_svr.py /path/to/each_epoch/station_2022_201_18.mat outputs/stations.csv
```

The input is a MATLAB array or cell matrix named `GNSS_IWV_Selected`. The workflow uses columns 2 (station index), 5 (latitude), 6 (longitude), 7 (altitude), 8 (IWV in mm) and 9 (mean temperature), counted from one. The CSV contains observed and predicted IWV and observed-minus-predicted residuals.

This archived experiment uses scikit-learn RBF-SVR. The paper describes LS-SVM and the exact paper-matched implementation remains under review. The archived tuning stage scales the full epoch before a random 5% holdout, then selects C by five-fold cross-validation with `gamma="auto"`. The leave-one-out stage reuses C and fits its scaler per fold with the SVR default gamma. These are exploratory diagnostics and should not be treated as independent validation of the paper.

### Recover a station epoch and compare with stored ERA5 IWV

```bash
python code/prepare_station_epoch.py split /path/to/GNSS_IWV_DEL.mat /path/to/GNSS_name_index.mat --day 208 --hour 6 outputs/stations.mat
python code/prepare_station_epoch.py attach-era5 outputs/stations.mat /path/to/Output_2022_208_6/ERA5_IWV.mat outputs/matched.mat
python code/regional_svr.py outputs/matched.mat outputs/comparison.csv --with-era5
```

The station split follows the archived `reselsect.m` logic. The ERA5 command attaches existing collocations from `output_era5_iwv`, checks the epoch, station coordinates and observation fields, and preserves the re-test station order and numbering. The original baseline file may contain extra stations. The comparison CSV adds ERA5 IWV and the observed-minus-ERA5 residual, both in mm. The MAT inputs contain study observations or derived products and are obtained separately.

The six 06:00 UTC epochs shown in Figure 8 (days 1, 52, 120, 208, 246 and 256) were recovered and compared field by field with the archived re-test inputs. The stored ERA5 baselines were matched for every selected station in those six epochs. This verifies the input preparation and alignment for those dates. The paper's reported model predictions and scores require the original LS-SVM implementation.

### Run the archived terrain-grid experiment

```bash
python code/predict_iwv_grid.py /path/to/ERA5_IWV.mat /path/to/All_final_iwv_gene /path/to/weig_tem_208_6.mat outputs/iwv_grid.mat
```

Use the archived `ERA5_IWV.mat` and the weighted-temperature file from the same epoch. The grid folder supplies `latitudes.mat`, `longitudes.mat` and `elevation_data.mat`. The command uses longitude, latitude, elevation and weighted mean temperature in the archived order. It refits the RBF-SVR on the full station epoch after tuning and saves the coordinate vectors and latitude-by-longitude array `iwv_mm`. This is the grid branch of the archived RBF-SVR experiment.

### Compare the archived model with radiosondes

```bash
python code/predict_radiosonde.py /path/to/station_2022_208_6.mat /path/to/Radiosonde_2022_iwv_mean_sorted_clean.mat /path/to/radiosonde_list.txt outputs/radiosondes.csv
```

Use the earlier `DATA_FUSION` station epoch for direct comparison with the saved radiosonde notebook output. The CLI selects the 2022 soundings for the day and UTC hour in the GNSS input. It reads the `sortedC_clean` array and a whitespace-delimited station list with code, latitude and longitude as its first three fields. The CSV gives observed and predicted IWV and their difference in mm. This branch fits the archived RBF-SVR on GNSS observations, then evaluates predictions at the radiosonde locations.

### Run the MATLAB ERA5 preprocessing

```matlab
addpath('code/matlab')
data_mat = collect_era5_model_level_iwv('path/to/era5_model_level_exports');
```

The input directory contains `lat_ml.mat`, `lon_ml.mat`, `layer_ml.mat`, `Time_ml.mat`, `gp_on_ml.mat`, `lnsp_ml.mat`, `spe_hum_ml.mat`, `Tem_ml.mat` and the matching `height_table.csv`. Each MAT file stores an array named `num`. Time rows hold year, day of year and UTC hour. Geopotential is indexed by level, latitude and longitude, and temperature and specific humidity by time, level, latitude and longitude. The collector retains the original coefficient table offset of 61 lines and returns longitude, latitude, time, the layer profile and column IWV in kg/m². It requires the matching archived model-level exports. The pressure-level directory supplied the grid-refinement utility.
