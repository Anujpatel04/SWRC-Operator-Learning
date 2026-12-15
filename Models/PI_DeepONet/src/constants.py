import numpy as np

SEED = 42

H_POINTS = np.array(
    [1, 3, 5, 10, 30, 50, 100, 300, 500, 1000, 3000, 5000, 10000, 15000],
    dtype=np.float32,
)
PF_POINTS = np.log10(H_POINTS)

PERCENTILES = np.linspace(0.05, 0.95, 10).astype(np.float32)

H_CONST = 1490.0

THETA_COL_NAMES = [f"theta_h{j + 1:02d}" for j in range(len(H_POINTS))]

R2_SST_EPS = 1e-10

SOURCE_ORDER = ["GRIZZLY", "UNSODA", "HANDFORD"]

SOURCE_COLORS = {
    "GRIZZLY": "tab:blue",
    "UNSODA": "tab:red",
    "HANDFORD": "black",
    "OTHER": "tab:gray",
}

SOURCE_DISPLAY = {"HANDFORD": "Hanford"}

PUB_MARKERS = {"GRIZZLY": "o", "UNSODA": "^", "HANDFORD": "s"}
