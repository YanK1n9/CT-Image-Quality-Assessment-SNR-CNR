# CT Image Quality Assessment: Fan-Beam FBP Reconstruction and SNR / CNR Analysis

End-to-end pipeline for an optical CT phantom scan: raw projections → flat-field correction → sinogram → fan-beam FBP reconstruction (ASTRA Toolbox) → ROI-based SNR and CNR.

## Pipeline

1. Parse scanner geometry (`calibration.xml`) and projection count (`info.xml`)
2. Flat-field correction with reference scans and log transform
3. Build the sinogram
4. Fan-beam FBP reconstruction with ASTRA
5. Select object ROIs and a background ROI
6. Compute SNR = μₒ / σₒ and CNR = (μₒ − μ_B) / √(σₒ² + σ_B²)

## Results

| Sinogram | Reconstruction | ROIs |
|---|---|---|
| ![sinogram](reconstruction_fullscan/sinogram_fullscan.png) | ![reconstruction](reconstruction_fullscan/reconstruction_fullscan.png) | ![rois](reconstruction_fullscan/rois_snr_cnr.png) |

Per-ROI values are in [`snr_cnr_results.csv`](reconstruction_fullscan/snr_cnr_results.csv) (five ROIs, CNR 2.8–24.4). The reconstructed volume is saved as `reconstruction_fullscan.npy`. The project report (`Project report.pdf`) covers the dose versus image-quality analysis.

## Run

```bash
pip install numpy scipy matplotlib pandas astra-toolbox
# run from the folder that contains ScanData/, ScanRef/, calibration.xml and info.xml
python path/to/reconstruction_fullscan/reconstruction.py
```

Figures, the CSV and the `.npy` volume are written to the current directory.

The raw scan (`ScanData/`, `ScanRef/`, `calibration.xml`, `info.xml`, several hundred MB) is not included. To run on your own scanner data, use the same layout.
