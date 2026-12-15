"""SNR / CNR of the five phantom inserts, computed from the saved FBP reconstruction.

Runs without the raw scan:

    python roi_analysis.py            # reads reconstruction_fullscan.npy in this folder

Each insert ROI is a disc of radius R_ROI around the insert's intensity centroid,
kept well inside the insert so that edges and background do not enter the
statistics. The background ROI is a disc of the same size in the empty water
region at the image center. Statistics are taken on the unsmoothed
reconstruction, so sigma reflects the image noise.

    SNR = mu_o / sigma_o
    CNR = (mu_o - mu_B) / sqrt(sigma_o^2 + sigma_B^2)
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R_ROI = 12      # ROI radius in pixels (inserts are roughly 30 px in radius)
SEARCH = 40     # half-size of the window used to locate each insert

# Approximate insert positions as fractions of (width, height) from the image center,
# the same layout as the original box ROIs in reconstruction.py.
APPROX = [(-1 / 20, 9 / 40), (-1 / 15, -9 / 40), (9.5 / 60, 1 / 7), (-11 / 60, 1 / 100), (9 / 60, -9 / 60)]


def disc(shape, cy, cx, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def locate(img, cy, cx):
    """Refine an approximate insert position to the centroid of its bright pixels."""
    y0, x0 = int(cy) - SEARCH, int(cx) - SEARCH
    win = img[y0:y0 + 2 * SEARCH, x0:x0 + 2 * SEARCH]
    mask = win > 0.5 * np.percentile(win, 95)
    ys, xs = np.nonzero(mask)
    return y0 + ys.mean(), x0 + xs.mean()


def analyze(rec, out_dir=HERE):
    h, w = rec.shape
    cy0, cx0 = h / 2, w / 2
    centers = [locate(rec, cy0 + fy * h, cx0 + fx * w) for fx, fy in APPROX]
    bg = rec[disc(rec.shape, cy0, cx0, R_ROI)]
    mu_b, sd_b = bg.mean(), bg.std()
    rows = []
    for i, (cy, cx) in enumerate(centers, 1):
        v = rec[disc(rec.shape, cy, cx, R_ROI)]
        mu, sd = v.mean(), v.std()
        rows.append({'ROI': f'ROI {i}', 'Mean': mu, 'Std': sd, 'SNR': mu / sd,
                     'CNR': (mu - mu_b) / np.hypot(sd, sd_b)})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {'ROI': 'Background', 'Mean': mu_b, 'Std': sd_b, 'SNR': np.nan, 'CNR': np.nan}
    df.to_csv(os.path.join(out_dir, 'snr_cnr_results.csv'), index=False, float_format='%.4f')

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rec, cmap='gray', vmin=0, vmax=np.percentile(rec, 99))
    for (cy, cx), r in zip(centers, rows):
        ax.add_patch(plt.Circle((cx, cy), R_ROI, ec='red', fc='none', lw=1.5))
        ax.text(cx + R_ROI + 3, cy, f"{r['ROI']}\nSNR={r['SNR']:.1f}\nCNR={r['CNR']:.1f}",
                color='red', fontsize=8, va='center')
    ax.add_patch(plt.Circle((cx0, cy0), R_ROI, ec='deepskyblue', fc='none', lw=1.5))
    ax.text(cx0 + R_ROI + 3, cy0, 'Background', color='deepskyblue', fontsize=8, va='center')
    ax.set_title('Disc ROIs inside each insert (unsmoothed FBP reconstruction)')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'rois_snr_cnr.png'), dpi=200)
    return df


if __name__ == '__main__':
    print(analyze(np.load(os.path.join(HERE, 'reconstruction_fullscan.npy'))).to_string(index=False))
