# 🪐 Exoplanet Detection with Machine Learning

Automated classification of exoplanet transit signals from real TESS photometric data using classical machine learning. This project moves beyond curated Kaggle datasets to work directly with raw, messy observational data from NASA's ongoing sky surveys — the same data professional astronomers use.

---

## Overview

NASA's TESS (Transiting Exoplanet Survey Satellite) and Kepler missions have collectively observed hundreds of millions of stars, generating light curve data at a scale no human team could manually review. This project builds an end-to-end ML pipeline to automate the classification of transit signals — periodic dips in stellar brightness caused by a planet crossing in front of its host star.

The classifier distinguishes between three classes:
- **Confirmed Planets (CP)** — verified exoplanet transits
- **False Positives (FP)** — astrophysical mimics (e.g. eclipsing binaries)
- **Easy Negatives** — stars with no transit signal

> 🔭 Future work: compare classical ML results against quantum machine learning models.

---

## Pipeline

```
NASA Exoplanet Archive (TAP/SQL)
        ↓
  Target selection & labeling
        ↓
  MAST / lightkurve download
  (SPOC → TESS-SPOC → fallback)
        ↓
  Multi-sector stitching
        ↓
  HDF5 local cache (lc_cache.h5)
        ↓
  Feature engineering & preprocessing
        ↓
  ML classification
```

---

## Data

### Sources
- **[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)** — queried via TAP (Table Access Protocol) with ADQL to pull confirmed planets, false positives, and planet candidate metadata
- **[MAST (Mikulski Archive for Space Telescopes)](https://mast.stsci.edu/)** — raw TESS light curves accessed via the `lightkurve` library

### Dataset Composition
| Class | Count | Label |
|---|---|---|
| Confirmed Planets (CP) | 653 | 1 |
| False Positives (FP) | 1,065 | 0 |
| Easy Negatives | TBD | 0 |

### Light Curve Acquisition
Light curves are fetched in priority order for data quality:
1. **SPOC** (Science Processing Operations Center) — 2-minute cadence, highest quality
2. **TESS-SPOC** — FFI-based (10/30-min cadence), official pipeline
3. **Any available author** — fallback (QLP, TASOC, etc.)

All downloaded light curves are stitched across sectors and persisted to a local **HDF5 cache** (`lc_cache.h5`) to avoid redundant MAST queries across runs. Corrupt or truncated `.fits` files are automatically detected, cleaned, and re-downloaded.

---

## Tech Stack

### Core ML & Data Science
| Library | Role |
|---|---|
| `scikit-learn` | Classification models, preprocessing, evaluation |
| `numpy` | Numerical computation, array operations |
| `pandas` | Tabular data handling, TAP query results |
| `scipy` | Signal processing, transit feature extraction |

### Astronomical Data
| Library | Role |
|---|---|
| `lightkurve` | TESS/Kepler light curve download and processing |
| `astropy` | FITS file I/O, time systems, astronomical units |
| `astroquery` | Programmatic access to MAST and other archives |

### Data Storage & I/O
| Library | Role |
|---|---|
| `h5py` | HDF5-format light curve cache for fast local I/O |
| `urllib` | TAP/SQL queries to NASA Exoplanet Archive |

### Development Environment
| Tool | Role |
|---|---|
| `Jupyter Notebook` | Interactive development and analysis |
| `tqdm` | Progress tracking across large MAST download batches |
| `conda` | Environment management (`exoplanet` env, Python 3.11) |

---

## Key Engineering Challenges

**Working with real observational data is fundamentally different from Kaggle datasets.** This project required solving several real-world data engineering problems:

- **Interrupted downloads** — MAST downloads can be truncated mid-file. The pipeline detects corrupt `.fits` files from error messages, deletes them, and automatically retries with a forced fresh download (`cache=False`).
- **Multi-sector coverage** — Individual stars may have light curves across dozens of TESS sectors. All available sectors are downloaded and stitched into a single continuous time series.
- **Data source fallback** — Not all targets have high-cadence SPOC products. The pipeline gracefully degrades through SPOC → TESS-SPOC → any available pipeline.
- **Scale** — Processing thousands of targets requires HDF5 caching to avoid re-querying MAST on every run.

---

## Repository Structure

```
exoplanet/
├── exoplanet.ipynb      # Main analysis notebook
├── lc_cache.h5          # HDF5 light curve cache (generated, not tracked)
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites
```bash
conda create -n exoplanet python=3.11
conda activate exoplanet
pip install lightkurve numpy pandas scipy scikit-learn h5py astropy astroquery tqdm jupyter
```

### Run
```bash
jupyter notebook exoplanet.ipynb
```

The notebook will query the NASA Exoplanet Archive for target lists, then download and cache TESS light curves from MAST. Expect the initial data collection to take time proportional to your target count — cached runs are fast.

---

## Background

Transit photometry works by measuring the tiny, periodic dimming of a star as a planet passes in front of it. A planet the size of Jupiter blocks ~1% of its star's light; an Earth-sized planet blocks ~0.01%. Distinguishing these signals from stellar variability, instrumental artifacts, and astrophysical false positives (like eclipsing binary stars) is the core classification challenge.

This project applies ML to that challenge at scale, using the same raw data products (SPOC-processed FITS files) that professional astronomers use in peer-reviewed exoplanet research.

---

## References

- [TESS Mission](https://tess.mit.edu/)
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [lightkurve documentation](https://docs.lightkurve.org/)
- [MAST Portal](https://mast.stsci.edu/)
- Shallue & Vanderburg (2018) — *Identifying Exoplanets with Deep Learning* (AstroNet, the paper this builds on)
