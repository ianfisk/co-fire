import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import numpy as np
from pathlib import Path
import rasterio

# Colors picked from the CO FS Atlas.
FUEL_COLORS = {
    # Non-burnable surface
    92:  (225, 225, 225),  # NB2 Snow/Ice
    93:  (255, 242, 204),  # NB3 Agricultural
    98:  (0, 14, 214),     # NB8 Open Water
    99:  (77, 110, 112),   # NB9 Bare Ground
    # Grass
    101: (255, 235, 190),  # GR1
    102: (255, 211, 115),  # GR2
    103: (255, 236, 139),  # GR3
    104: (255, 255, 115),  # GR4
    111: (211, 255, 190),  # GR1 Alpine
    112: (233, 255, 191),  # GR2 Alpine
    # Grass-shrub
    121: (255, 170, 1),    # GS1
    122: (255, 167, 127),  # GS2
    123: (255, 99, 1),     # GS3
    124: (205, 102, 1),    # GS4
    131: (230, 152, 3),    # GS1 Alpine
    # Shrub
    141: (216, 194, 158),  # SH1
    142: (215, 175, 158),  # SH2
    144: (137, 90, 68),    # SH4
    145: (205, 170, 103),  # SH5
    147: (205, 125, 57),   # SH7
    157: (205, 125, 57),   # SH7 (legend shows same color as 147)
    # Timber-understory
    161: (233, 255, 191),  # TU1
    162: (170, 255, 3),    # TU2
    163: (180, 215, 158),  # TU3
    171: (39, 115, 1),     # TUML1
    # Timber litter
    181: (191, 255, 232),  # TL1
    182: (3, 255, 198),    # TL2
    183: (190, 210, 255),  # TL3
    191: (190, 232, 254),  # TLML1
    # Slash-blowdown
    203: (255, 190, 232),  # SB3
    204: (255, 127, 127),  # SB4
    # Urban
    911: (204, 204, 204),  # UIL
    912: (153, 153, 153),  # USL
    913: (102, 102, 102),  # UCL
    914: (201, 166, 189),  # UIH
    915: (194, 123, 160),  # USH
    916: (117, 26, 71),    # UCH
    919: (0, 0, 0),        # UNB
    # Agriculture
    931: (255, 242, 204),  # ASL
    932: (255, 217, 102),  # ASH
    938: (13, 236, 84),    # AGC
    939: (3, 255, 0),      # ANB
    # Roads
    941: (208, 225, 226),  # RNL
    942: (162, 196, 201),  # RNH
    943: (118, 165, 176),  # RML
    944: (69, 129, 142),   # RMH
    949: (12, 52, 61),     # RNB
    # Water
    981: (208, 226, 243),  # WNL
    982: (111, 169, 220),  # WNH
    989: (0, 0, 255),      # WBD
}

FUEL_LABELS = {
    92: "NB2 - Snow/Ice",
    93: "NB3 - Agricultural",
    98: "NB8 - Open Water",
    99: "NB9 - Bare Ground",
    101: "GR1 - Short, Sparse Dry Climate Grass",
    102: "GR2 - Low Load, Dry Climate Grass",
    103: "GR3 - Low Load, Very Coarse, Humid Climate Grass",
    104: "GR4 - Moderate Load, Dry Climate Grass",
    111: "GR1 - Short, Sparse Dry Climate Grass (Alpine)",
    112: "GR2 - Low Load, Dry Climate Grass (Alpine)",
    121: "GS1 - Low Load, Dry Climate Grass-Shrub",
    122: "GS2 - Moderate Load, Dry Climate Grass-Shrub",
    123: "GS3 - Moderate Load, Humid Climate Grass-Shrub",
    124: "GS4 - High Load, Humid Climate Grass-Shrub",
    131: "GS1 - Low Load, Dry Climate Grass-Shrub (Alpine)",
    141: "SH1 - Low Load Dry Climate Shrub",
    142: "SH2 - Moderate Load Dry Climate Shrub",
    144: "SH4 - Low Load, Humid Climate Timber-Shrub",
    145: "SH5 - High Load, Dry Climate Shrub",
    147: "SH7 - Very High Load, Dry Climate Shrub",
    157: "SH7 - Very High Load, Dry Climate Shrub",
    161: "TU1 - Low Load Dry Climate Timber-Grass-Shrub",
    162: "TU2 - Moderate Load, Humid Climate Timber-Shrub",
    163: "TU3 - Moderate Load, Humid Climate Timber-Grass-Shrub",
    171: "TUML1 - Timber Understory Dynamic ML (TSYL 2022)",
    181: "TL1 - Low Load Compact Conifer Litter",
    182: "TL2 - Low Load Broadleaf Litter",
    183: "TL3 - Moderate Load Conifer Litter",
    191: "TLML1 - Timber Litter ML (TSYL 2022)",
    203: "SB3 - High Load Activity Fuel or Moderate Load Blowdown",
    204: "SB4 - High Load Blowdown",
    911: "UIL - Isolated urban surrounded by Low FB fuel",
    912: "USL - Scattered urban surrounded by Low FB fuel",
    913: "UCL - Urban core surrounded by Low FB fuel",
    914: "UIH - Isolated urban surrounded by High FB fuel",
    915: "USH - Scattered urban surrounded by High FB fuel",
    916: "UCH - Urban core surrounded by High FB fuel",
    919: "UNB - Unburnable urban areas",
    931: "ASL - Agricultural Low Load Fuels, seasonal burnable condition",
    932: "ASH - Agricultural High Load Fuels, seasonal burnable condition",
    938: "AGC - Golf courses, Non-Burnable (no encroachment)",
    939: "ANB - Agricultural Fields, maintained Non-Burnable",
    941: "RNL - Minor roads Low FB",
    942: "RNH - Minor roads High FB",
    943: "RML - Major roads Low FB",
    944: "RMH - Major roads High FB",
    949: "RNB - Roads surrounded by non-burnable fuels",
    981: "WNL - Minor water streams, Low Load Fuel (moderate encroachment)",
    982: "WNH - Minor water streams, High Load Fuel (high encroachment)",
    989: "WBD - Water Bodies",
}


def save_fuel_legend(dst_path: Path, ncols: int = 2, wrap: int = 48, dpi: int = 200):
    """Render a color legend for FUEL_COLORS to a PNG.

    codes: optional iterable of fuel codes to include (e.g. np.unique(prediction)).
           Codes not in FUEL_COLORS are skipped. Default: every code.
    """
    entries = []
    for c in FUEL_COLORS:
        text = f"{c}: " + textwrap.fill(FUEL_LABELS.get(c, "?"), wrap, subsequent_indent="      ")
        entries.append((FUEL_COLORS[c], text, text.count("\n") + 1))

    # Split entries across columns, balancing total line count.
    total = sum(n for *_, n in entries)
    cols, cur, acc = [[]], 0, 0
    for e in entries:
        if acc >= total / ncols and len(cols) < ncols:
            cols.append([]); acc = 0
        cols[-1].append(e); acc += e[2]

    line_h, pad = 0.17, 0.22          # inches per text line, per-entry padding
    col_w = 0.45 + wrap * 0.085       # inches per column
    height = max(sum(n * line_h + pad for *_, n in col) for col in cols) + 0.4
    fig = plt.figure(figsize=(col_w * len(cols), height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, col_w * len(cols)); ax.set_ylim(0, height); ax.axis("off")

    for i, col in enumerate(cols):
        x, y = i * col_w + 0.15, height - 0.2
        for (r, g, b), text, n in col:
            h = n * line_h
            ax.add_patch(Rectangle((x, y - 0.26), 0.3, 0.26, facecolor=(r/255, g/255, b/255),
                                   edgecolor="0.4", linewidth=0.6))
            ax.text(x + 0.42, y, text, va="top", ha="left", fontsize=9, linespacing=1.15)
            y -= h + pad

    fig.savefig(dst_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def surface_fuel_map_to_png(src_path: Path, dst_path: Path):
    # Instruct rasterio to forget geospatial information instead of writing it to
    # an extra XML file.
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(src_path) as src:
            surface_fuel_codes = src.read(1)
            rgba = colorize(surface_fuel_codes)

            profile = src.profile.copy()
            profile.update(driver="PNG", count=4, dtype="uint8", nodata=None)
            profile.pop("compress", None)
            profile.pop("photometric", None)

            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(rgba)

def colorize(predicted_fuels):
    """(rows, cols) int array of fuel codes -> (4, rows, cols) uint8 RGBA."""
    rgba = np.zeros((4, *predicted_fuels.shape), dtype=np.uint8)

    for fuel_code, (r, g, b) in FUEL_COLORS.items():
        px_mask = predicted_fuels == fuel_code
        rgba[0][px_mask], rgba[1][px_mask], rgba[2][px_mask], rgba[3][px_mask] = r, g, b, 255
    return rgba
