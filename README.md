# CT Image Quality Assessment: Fan-Beam FBP Reconstruction and SNR / CNR Analysis

End-to-end pipeline for an optical CT phantom scan: raw projections → flat-field correction → sinogram → fan-beam FBP reconstruction (ASTRA Toolbox) → ROI-based SNR and CNR.

## Pipeline

1. Parse scanner geometry (`calibration.xml`) and projection count (`info.xml`)
2. Flat-field correction with reference scans and log transform
3. Build the sinogram
4. Fan-beam FBP reconstruction with ASTRA
5. Locate each insert and take a disc ROI inside it, plus a background disc in the water at the center
6. Compute SNR = μₒ / σₒ and CNR = (μₒ − μ_B) / √(σₒ² + σ_B²)

## Results

| Sinogram | Reconstruction | ROIs |
|---|---|---|
| ![sinogram](reconstruction_fullscan/sinogram_fullscan.png) | ![reconstruction](reconstruction_fullscan/reconstruction_fullscan.png) | ![rois](reconstruction_fullscan/rois_snr_cnr.png) |

| ROI | Mean μ | Std σ | SNR | CNR |
|---|---|---|---|---|
| 1 | 46.27 | 0.91 | 50.7 | 43.4 |
| 2 | 11.36 | 0.96 | 11.9 | 9.7 |
| 3 | 27.81 | 0.94 | 29.5 | 25.1 |
| 4 | 4.97 | 0.58 | 8.6 | 5.4 |
| 5 | 18.14 | 0.76 | 23.9 | 18.9 |
| Background | 0.81 | 0.52 | – | – |

Disc ROIs of radius 12 px, statistics on the unsmoothed reconstruction ([`snr_cnr_results.csv`](reconstruction_fullscan/snr_cnr_results.csv)). The ROI means agree with Table 1 of the report. Noise is similar across inserts (σ ≈ 0.6–1.0), so SNR and CNR scale mainly with the insert's attenuation: the densest insert (ROI 1) is about 8× as distinguishable from water as the faintest (ROI 4).

**Dose and image quality** (from the report; reasoning, not a measurement here): photon counts are Poisson, so σ grows as √N while the signal grows as N. SNR and CNR therefore improve only as the square root of dose (exposure time), which is the trade-off against radiation risk.

## Run

```bash
pip install numpy scipy matplotlib pandas astra-toolbox
# run from the folder that contains ScanData/, ScanRef/, calibration.xml and info.xml
python path/to/reconstruction_fullscan/reconstruction.py
```

Figures, the CSV and the `.npy` volume are written to the current directory.

To recompute only the SNR / CNR table and ROI figure from the included reconstruction (no raw data needed):

```bash
pip install numpy matplotlib pandas
python reconstruction_fullscan/roi_analysis.py
```

The raw scan (`ScanData/`, `ScanRef/`, `calibration.xml`, `info.xml`, several hundred MB) is not included. To run on your own scanner data, use the same layout.
