"""3-angle x 3-phase SLM patterns and MetroCon text for linear SIM at 488 nm.

Each raw image shows one pattern, with one trigger: 9 images and 9 triggers per set.

Run it once. It writes to SVD:
    *.bmp                 9 one-bit images
    <STEM>_filelist.txt   image list lines, in slot order
    <STEM>_ro.txt         running orders, to paste into the .rep file, one per sequence

With only the +-1 orders of a grating at the sample, the sample pattern has half
the period of the grating image and moves twice as fast:
    sample phase = 2 x grating phase
    3 phases     = grating steps of period/6 = 2.5 px = 120 deg at the sample
The gratings are computed pixel by pixel, so the half-pixel steps are fine.
"""
import os
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- patterns --
SVD = r"C:\Users\ruizhe.lin\Documents\Data\slm_files\QXGA"
SIZE = (2048, 1536)                    # width, height
PERIOD = 15.0                          # px on the SLM = 325 nm at the sample (189x, 8.2 um pixels)
ANGLES = [12, 72, 132]                 # deg, 60 apart, all > 4 deg off the pixel axes
                                       # grating-vector angle, clockwise on the BMP (y down)
N_PHASES = 3                           # evenly spaced over 360 deg at the sample
STEM = f"binary_phase_{round(PERIOD)}pixel_lsim_{len(ANGLES)}a{N_PHASES}p"  # start of every file name

# ----------------------------------------------------------- running orders --
BASE = 1                               # slot of the first image (0 = all-on, 10-89 = NL-SIM)
GPO = 2                                # SPO1, the 488 readout line
# Sequences as loaded in MetroCon: letter -> light (ms) of ONE frame.
# Every image is shown as a + and a - frame and both are lit, so an image gets twice this.
SEQUENCES = {"A": 1, "B": 2, "C": 5, "D": 10}
# -----------------------------------------------------------------------------


def generate_grating_binary_phase(size=SIZE, period=15.0, angle=0.0, sample_phase=0.0,
                                  value=255, typ=np.uint8):
    """Binary 0/pi grating computed pixel by pixel about the chip center.

    period: line spacing in px, may be fractional. angle: grating-vector angle
    in deg (x right, y down). sample_phase: phase of the pattern at the sample.
    """
    width, height = size
    x = np.arange(width) - (width - 1) / 2
    y = (np.arange(height) - (height - 1) / 2)[:, None]
    t = np.deg2rad(angle)
    cycles = (x * np.cos(t) + y * np.sin(t)) / period + sample_phase / (4 * np.pi)
    return np.where(np.mod(cycles, 1.0) < 0.5, value, 0).astype(typ)


def file_name(a, p):
    return f"{STEM}_488_{a * N_PHASES + p:03d}_a{a}p{p}_1bit.bmp"


def running_order(seq):
    """MetroCon text. The loop exit value is exclusive: that slot is not shown."""
    end = BASE + len(ANGLES) * N_PHASES
    name = f"lsim_{seq}_{2 * SEQUENCES[seq]}ms_{round(PERIOD)}_pix_{N_PHASES}_phs_{len(ANGLES)}_ang"
    return "\n".join([f'"{name}"', "[s", " GPO3 GPO2 GPO1", f" int v1={BASE}", f" <v1={BASE}>",
                      f" {{v1+=1 v1=={end} GPO={GPO} t({seq}+,v1) ({seq}-,v1) }}", "]"])


if __name__ == "__main__":
    os.makedirs(SVD, exist_ok=True)
    names = []
    for a, angle in enumerate(ANGLES):
        for p in range(N_PHASES):
            pattern = generate_grating_binary_phase(SIZE, PERIOD, angle, 2 * np.pi * p / N_PHASES)
            names.append(file_name(a, p))
            Image.fromarray(pattern).convert("1", dither=Image.Dither.NONE).save(
                os.path.join(SVD, names[-1]))
    with open(os.path.join(SVD, STEM + "_filelist.txt"), "w") as fh:
        fh.writelines(f'1 "{n}"\n' for n in names)
    with open(os.path.join(SVD, STEM + "_ro.txt"), "w") as fh:
        fh.write("\n\n".join(running_order(s) for s in SEQUENCES) + "\n")
    print(f"{len(names)} images -> {SVD}, slots {BASE}-{BASE + len(names) - 1}")
