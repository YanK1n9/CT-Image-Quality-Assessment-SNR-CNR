import os
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import astra
from scipy.ndimage import gaussian_filter
from roi_analysis import analyze

# ------------------------------
# Configuration
scan_data_dir = 'ScanData'
scan_ref_dir = 'ScanRef'
calib_path = 'calibration.xml'
info_path = 'info.xml'
header_bytes = 54

# BMP image dimensions
bmp_height = 480  # number of rows
bmp_width = 640  # number of detector channels


# ------------------------------
def parse_xml(calib_file, info_file):
    """Parse XML and return geometric parameters."""
    calib = ET.parse(calib_file).getroot()
    info = ET.parse(info_file).getroot()

    # distances in mm
    d_sod_mm = float(calib.find('SourceToAxis').text)
    d_odd_mm = float(calib.find('AxisToDetector').text)
    px_sz_mm = float(calib.find('HorizPixelSize').text)
    axis_off_mm = float(calib.find('AxisOfRotationOffset').text)
    num_proj = int(info.find('DataProjections').text)

    # convert axis offset to pixels
    axis_off_px = axis_off_mm / px_sz_mm

    return d_sod_mm, d_odd_mm, px_sz_mm, axis_off_px, num_proj


def load_projection_line(fp):
    """Load a 16-bit BMP, reshape to (480,640), return its central row."""
    with open(fp, 'rb') as f:
        buf = f.read()
    arr = np.frombuffer(buf, dtype=np.uint16, offset=header_bytes)
    arr = arr[:bmp_height * bmp_width]
    img = arr.reshape((bmp_height, bmp_width))
    return img[bmp_height // 2, :].astype(np.float32)


def main():
    # 1. Parse geometry
    d_sod_mm, d_odd_mm, px_sz_mm, axis_off_px, num_proj = parse_xml(calib_path, info_path)
    print(
        f"Projections={num_proj}, SOD={d_sod_mm}mm, ODD={d_odd_mm}mm, px_sz={px_sz_mm}mm, axis_off={axis_off_px:.1f}px")

    # 2. Build flat-field line
    ref_files = sorted([f for f in os.listdir(scan_ref_dir) if f.lower().endswith('.bmp')])[:num_proj]
    flats = [load_projection_line(os.path.join(scan_ref_dir, f)) for f in ref_files]
    flat_line = np.mean(flats, axis=0)
    flat_line = np.clip(flat_line, 1e-6, None)

    # 3. Load projections, correct and log-transform → sinogram
    data_files = sorted([f for f in os.listdir(scan_data_dir) if f.lower().endswith('.bmp')])[:num_proj]
    sinogram = np.zeros((num_proj, bmp_width), dtype=np.float32)
    for i, fname in enumerate(data_files):
        proj = load_projection_line(os.path.join(scan_data_dir, fname))
        proj = np.clip(proj, 1e-6, None)
        corr = proj / flat_line
        corr = np.clip(corr, 1e-8, None)
        sinogram[i] = -np.log(corr)

    # visualize sinogram
    plt.figure(figsize=(8, 6))
    plt.imshow(sinogram, cmap='gray', aspect='auto')
    plt.title('Sinogram (Full-scan Fan-beam)')
    plt.xlabel('Detector pixel')
    plt.ylabel('Projection index')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('sinogram_fullscan.png', dpi=300)

    # 4. Set up ASTRA full-scan fan-beam geometry
    angles = np.linspace(0, 2 * np.pi, num_proj, endpoint=False)
    proj_geom = astra.create_proj_geom('fanflat',
                                       px_sz_mm,  # detector spacing [mm]
                                       bmp_width,
                                       angles,
                                       d_sod_mm,
                                       d_odd_mm)

    # 5. Create volume geometry with physical extents in mm
    xmin = -0.5 * bmp_width * px_sz_mm
    xmax = 0.5 * bmp_width * px_sz_mm
    ymin = -0.5 * bmp_height * px_sz_mm
    ymax = 0.5 * bmp_height * px_sz_mm
    vol_geom = astra.create_vol_geom(bmp_height, bmp_width,
                                     xmin, xmax,
                                     ymin, ymax)

    # 6. Create ASTRA data and run FBP
    sino_id = astra.data2d.create('-sino', proj_geom, sinogram)
    rec_id = astra.data2d.create('-vol', vol_geom, 0)

    try:
        cfg = astra.astra_dict('FBP_CUDA')
        print("Using GPU FBP_CUDA")
    except:
        cfg = astra.astra_dict('FBP')
        print("Using CPU FBP")

    cfg.update(ProjectionDataId=sino_id,
               ReconstructionDataId=rec_id,
               option={'FilterType': 'Hamming',
                       'ParkerWeighting': False})

    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)
    rec = astra.data2d.get(rec_id)

    # 7. Optional denoising
    denoised = gaussian_filter(rec, sigma=1.0)

    # 8. Display reconstructions
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(rec, cmap='gray', vmin=0, vmax=np.percentile(rec, 99))
    axes[0].set_title('Raw Reconstruction')
    axes[0].axis('off')
    axes[1].imshow(denoised, cmap='gray', vmin=0, vmax=np.percentile(denoised, 99))
    axes[1].set_title('Denoised (σ=1)')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig('reconstruction_fullscan.png', dpi=300)

    # 9. Save the reconstruction and measure SNR / CNR on disc ROIs (see roi_analysis.py)
    np.save('reconstruction_fullscan.npy', rec)
    print(analyze(rec, out_dir='.').to_string(index=False))

    astra.algorithm.delete(alg_id)
    astra.data2d.delete(sino_id)
    astra.data2d.delete(rec_id)


if __name__ == '__main__':
    main()