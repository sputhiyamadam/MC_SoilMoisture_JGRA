# Variability of Soil Moisture in the Maritime Continent (JGR: Atmospheres)

Analysis scripts, notebooks, and figure generation workflows supporting:

> **Vasu, S. P., Ray, P., Johnson, N. C., Nikolopoulos, E., Lestari, S., Sulaeman, A., & Barrett, B. (2026).** *Variability of Soil Moisture in the Maritime Continent.* Journal of Geophysical Research: Atmospheres.

---

## Repository Structure

```text
MC_SoilMoisture_JGRA/
├── scripts/
│   ├── config.py                       # Centralized data & output paths
│   ├── plot_style.py                   # Shared Times/STIX publication styling
│   ├── mjo_utils.py                    # Normalized 20–100d Lanczos filter & OMI/RMM loaders
│   ├── fig01_esacci_map.py             # Figure 1: ESA CCI global SM & Sumatra inset
│   ├── fig02_station_validation.py     # Figure 2: SMAP L4 vs. BRG/SESAME stations
│   ├── fig03_climatology_layers.py     # Figure 3: Precip, topography, SM, EVI, WRB soils
│   ├── fig04_seasonal_anomalies.py     # Figure 4: DJF/MAM/JJA/SON departures
│   ├── fig05_06_hemisphere_water_budget.py # Figures 5 & 6: NH & SH water budget
│   ├── fig07_08_eof_enso_iod.py        # Figures 7 & 8: EOF/PC & ONI/DMI correlations
│   ├── fig09_intraseasonal_variance.py # Figure 9: 20–100d variance ratio
│   ├── fig10_intraseasonal_lag.py      # Figure 10: Land-only SM–P lead–lag correlations
│   ├── fig11_omi_phase_diagram.py      # Figure 11: OMI phase diagram (SM PC-2)
│   ├── fig12_omi_phase_composites.py   # Figure 12: Seasonal OMI phase composites
│   ├── fig13_omi_spatial_composites.py # Figure 13: Spatial OMI MJO vs. Non-MJO composites
│   ├── verify_rc9_soil_types.py        # Soil-type retention & lag verification (RC9)
│   └── fig_response_rmm_vs_omi.py      # RMM vs. OMI comparison (Reviewer Response)
├── notebooks/                          # Exploratory & verification Jupyter notebooks
├── figures/                            # Generated publication figures (300 DPI PNG + PDF)
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
└── README.md
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n mc-sm python=3.10
conda activate mc-sm
pip install -r requirements.txt
```

### 2. Configure Data Paths
Large third-party datasets are **not** stored in this repository. Download the datasets listed below into a local `data/` directory (or point to an existing directory via the `MC_SM_DATA_DIR` environment variable):

```bash
export MC_SM_DATA_DIR="/path/to/your/datasets"
export MC_SM_FIG_DIR="./figures"
```

### 3. Run Figure Scripts
```bash
python scripts/fig01_esacci_map.py
```

---

## Datasets & Sources

All datasets used in this study are publicly available from their respective archives:

| Dataset | Role in Study | Source / DOI |
| :--- | :--- | :--- |
| **SMAP L4 (SPL4SMGP v007)** | Daily 9-km surface SM (2015–2022) | https://doi.org/10.5067/EVKPQZ4AFC4D (NSIDC) |
| **ESA CCI SM v6** | Global coverage comparison (Fig. 1) | https://doi.org/10.5194/essd-11-717-2019 |
| **BRG / SESAME In-Situ** | Peatland station validation (Fig. 2) | Badan Restorasi Gambut (BRG), Indonesia |
| **CMORPH (0.25° / 9 km)** | Precipitation climatology & MJO (Figs. 3–6, 10, 12) | https://www.ncei.noaa.gov/data/cmorph-high-resolution-global-precipitation-estimates/access/ |
| **ERA5-Land (0.1°)** | Terrestrial water budget P, E, R, TWS (Figs. 5–6) | https://cds.climate.copernicus.eu/ |
| **WRB / SoilGrids 2.0 (250 m)** | Soil classification (Fig. 3e) | https://soilgrids.org/ |
| **ETOPO1 (1 arc-min)** | Topography (Fig. 3b) | https://doi.org/10.7289/V5C8276M |
| **MODIS EVI (MOD13)** | Vegetation index (Fig. 3d) | https://modis.gsfc.nasa.gov/data/dataprod/mod13.php |
| **ONI (ERSSTv5)** | ENSO index (Fig. 8a) | https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php |
| **DMI (OISST v2.1)** | IOD index (Fig. 8b) | https://www.ncei.noaa.gov/products/optimum-interpolation-sst |
| **RMM Index** | MJO circulation/convection index (Figs. 11–13) | http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt |
| **OMI Index** | OLR-based MJO index verification (Figs. 11–13 / SI) | https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt |

---

## Workflow Overview

1. **Climatology & Validation (Figs. 1–3):** ESA CCI coverage gap map, BRG/SESAME peatland station validation, and annual mean precipitation, topography, SMAP SM, MODIS EVI, and WRB soil types.
2. **Seasonal Cycle & Water Budget (Figs. 4–6):** Seasonal departures (DJF/MAM/JJA/SON) and Northern (`0°–10°N`) vs. Southern (`0°–10°S`) MC terrestrial water budget (`dS/dt = P - E - R`).
3. **Interannual Variability (Figs. 7–8):** Daily SM anomaly EOF analysis (after removing first three annual harmonics) and PC-1 correlation with ONI (ENSO) and DMI (IOD).
4. **Intraseasonal Variability & MJO (Figs. 9–13):** 20–100 day normalized Lanczos bandpass-filtered variance ratio, regional land-only SM–precipitation lead–lag correlations, EOF-2/PC-2 lagged regression in Wheeler–Hendon phase space (RMM & OMI), seasonal MJO phase composites, and spatial MJO vs. Non-MJO composites.

---

## Citation & Archiving

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25035999.svg)](https://doi.org/10.5281/zenodo.25035999)

> Vasu, S. P. (2026). *sputhiyamadam/MC_SoilMoisture_JGRA: Variability of Soil Moisture in the Maritime Continent (v1.0.0)* [Software]. Zenodo. https://doi.org/10.5281/zenodo.25035999

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
