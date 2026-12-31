"""5-angle x 8-phase SLM patterns and MetroCon text for patterned NL-SIM.

Per raw image the SLM shows four steps, with a delay after each:
    1. reset 488 nm  uniform dose    off image, then readout image
    2. on    405 nm  activation      sample phase = phi
    3. off   488 nm  off-switching   sample phase = phi + pi
    4. read  488 nm  readout         sample phase = phi

The two reset images are pi apart, so their summed dose is flat at the sample. This
works with the zero order blocked at the mask. The all-on image in slot 0 sends its
light into the zero order only; RESET = "all_on" uses it, if the mask lets that pass.

pi is 4 of the 8 phase steps, so off at phase p is the 488 image of phase p+4,
wrapped within the angle. Off needs no images of its own.

Gratings are computed pixel by pixel as in Li et al., Science 2015
(10.1126/science.aab3500), except for the phase step: with 8 phases their step
of p/N would give only 4 distinct phases at the sample, so it is p/(2N) here.

Run it once. It writes to SVD:
    *.bmp                 80 one-bit images (405 and 488, 5 angles x 8 phases each)
    <STEM>_filelist.txt   image list lines, in slot order
    <STEM>_ro.txt         running orders, to paste into the .rep file: one pair per
                          protein (1trig, alltrig) and two for the bead calibration

With only the +-1 orders of a grating at the sample, the sample pattern has half
the period of the grating image and moves twice as fast:
    sample phase = 2 x grating phase
    8 phases     = grating steps of period/16 = 1 px
    pi at sample = grating shift of period/4  = 4 px (period/2 gives the SAME pattern)
"""
import os
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- patterns --
SVD = r"C:\Users\ruizhe.lin\Documents\Data\slm_files\QXGA"
SIZE = (2048, 1536)                    # width, height
N_PHASES = 8                           # must be even, so that off can reuse the 488 images
ANGLES = [12, 48, 84, 120, 156]        # deg, 36 apart, all > 4 deg off the pixel axes
                                       # grating-vector angle, clockwise on the BMP (y down)
PERIOD = 16.0                          # px on the SLM = 347 nm at the sample (189x, 8.2 um pixels)

# Line spacing (px) of the grating on the SLM, one value per angle.
PERIOD_488 = [PERIOD] * 5
# 405 needs its own period, angle and phase per angle, from the bead calibration
# (match_405_488.py: g405.period, g405.angle, g405.phase). UNCALIBRATED here.
PERIOD_405 = [PERIOD] * 5
ANGLES_405 = list(ANGLES)              # deg
PHASE_405 = [0.0] * 5                  # radians, at the sample
MIN_PERIOD = 10                        # finest SLM period the system passes, px
STEM = f"binary_phase_{round(PERIOD)}pixel_nlsim_{len(ANGLES)}a{N_PHASES}p"  # start of every file name

# ----------------------------------------------------------- running orders --
ALL_ON = 0                             # slot of the all-on image
BASE = 1                               # slot of the first 405 image
PORTS = ("GPO3", "GPO2", "GPO1")
OPEN = "[s"
LOOPED = True                          # False writes every frame out explicitly
# Sequences as loaded in MetroCon: letter -> (name, light us, total us) of ONE frame,
# from the ForthDD timing reports. Light starts 270.19 us into each frame.
# Every image is shown as a + and a - frame and both are lit, so a pair gives twice this.
SEQUENCES = {
    "A": ("48037 1ms 1-bit Lit Pair", 1000, 1310.72),
    "B": ("48090 5ms 1-bit Lit Pair", 5000, 5310.72),
    "C": ("48091 10ms 1-bit Lit Pair", 10000, 10310.72),
    "D": ("48092 20ms 1-bit Lit Pair", 20000, 20310.72),   # no report seen; total inferred
}
# GPO value per step: 2=SPO1  4=SPO2  6=SPO1+2  8=SPO3  10=SPO1+3
GPO = {"reset": 6, "on": 10, "off": 6, "read": 2}      # CHECK "on", the 405 trigger line

# One set per protein: step -> (sequence, +/- pairs per image).
# Light per image = 2 x sequence x pairs, so ("A", 2) is 4 ms.
# peak: 488 W/cm2 at the bright fringes that the times assume, for off, read and reset.
# dose: 488 J/cm2 per off-switching lifetime, (low, high) estimates from the literature.
# At another power, scale the light time by peak / your peak. Measure the lifetime first.
PROTEINS = {
    "rsegfp2":  {"peak": 400, "dose": (0.4, 3.0),       # times assume 0.4; 3 would need off = ("D", 1)
                 "reset": ("A", 1), "on": ("A", 1), "off": ("A", 3), "read": ("A", 1)},
    "dronpa2":  {"peak": 50,  "dose": (0.04, 0.1),      # M159T; long reset, it recovers in the dark
                 "reset": ("B", 1), "on": ("A", 1), "off": ("A", 4), "read": ("A", 1)},
    "skylanns": {"peak": 500, "dose": (1.0, 1.0),
                 "reset": ("A", 2), "on": ("A", 1), "off": ("B", 1), "read": ("A", 2)},
}
BEADS = {"on": ("A", 1), "read": ("A", 1)}              # bead calibration
RESET = "two_image"                    # "two_image" or "all_on" (slot ALL_ON)
# Delay after each step, us: 20 to 20000 in steps of 10 (MetroCon wait limits), 0 = none.
DELAY_US = {"reset": 500, "on": 500, "off": 500, "read": 500}
DELAY_GPO = 0                          # GPO value during a delay (0 = all lines low)

PI = N_PHASES // 2                     # phase steps that make pi at the sample
# step -> images shown, each (image block, phase offset); None = the all-on image
IMAGES = {
    "reset": [None] if RESET == "all_on" else [("488", PI), ("488", 0)],
    "on":    [("405", 0)],
    "off":   [("488", PI)],
    "read":  [("488", 0)],
}
CYCLE = ("reset", "on", "off", "read")
TAG = f"nlsim_{round(PERIOD)}_pix_{N_PHASES}_phs_{len(ANGLES)}_ang"
# name -> (settings, steps per angle and phase, trigger)
#   trigger "raw":  one trigger starts each raw image; the delays set the step timing
#   trigger "each": every image waits for its own trigger, as in the earlier running
#                   orders; a delay is then only the minimum gap before the next one
RUNNING_ORDERS = {}
for _name, _set in PROTEINS.items():
    RUNNING_ORDERS[f"{_name}_1trig_{TAG}"] = (_set, CYCLE, "raw")
    RUNNING_ORDERS[f"{_name}_alltrig_{TAG}"] = (_set, CYCLE, "each")
RUNNING_ORDERS[f"405_only_{TAG}"] = (BEADS, ("on",), "each")
RUNNING_ORDERS[f"488_only_{TAG}"] = (BEADS, ("read",), "each")
# -----------------------------------------------------------------------------

COLORS = ("405", "488")                # block order in the image store
N_ANGLES = len(ANGLES)
BLOCK = N_ANGLES * N_PHASES


def generate_grating_binary_phase(size=SIZE, period=16.0, angle=0.0, sample_phase=0.0,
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


def pattern_settings(color, a, p):
    """(period, angle, sample phase) for angle index a and phase index p."""
    phi = 2 * np.pi * p / N_PHASES
    if color == "405":
        return PERIOD_405[a], ANGLES_405[a], phi + PHASE_405[a]
    return PERIOD_488[a], ANGLES[a], phi


def slot(color, a, p):
    return BASE + COLORS.index(color) * BLOCK + a * N_PHASES + p % N_PHASES


def file_name(color, a, p):
    return f"{STEM}_{color}_{slot(color, a, p) - BASE:03d}_a{a}p{p}_1bit.bmp"


def image_order():
    return [(c, a, p) for c in COLORS for a in range(N_ANGLES) for p in range(N_PHASES)]


def cycle_text(settings, steps, trigger, index):
    """Frames and delays of one raw image. index(image) gives a slot or variable."""
    out = []
    for i, step in enumerate(steps):
        seq, pairs = settings[step]
        out.append(f"GPO={GPO[step]}")
        for j, image in enumerate(IMAGES[step]):
            t = "t" if trigger == "each" or (i == 0 and j == 0) else ""
            n = ALL_ON if image is None else index(image)
            out.append(t + " ".join([f"({seq}+,{n}) ({seq}-,{n})"] * pairs))
        if len(steps) > 1 and DELAY_US[step]:
            out.append(f"GPO={DELAY_GPO} wait({DELAY_US[step]})")
    return " ".join(out)


def step_time(settings, step):
    """(light per image, frame time of the step) in us, delay not included."""
    seq, pairs = settings[step]
    _, light, total = SEQUENCES[seq]
    return 2 * pairs * light, 2 * pairs * len(IMAGES[step]) * total


def raw_image_time(settings):
    """Shortest time from one raw image to the next, us (frames plus delays)."""
    return sum(step_time(settings, s)[1] + DELAY_US[s] for s in CYCLE)


def running_order(name, settings, steps, trigger, looped=None):
    """MetroCon text. The loop exit value is exclusive: that slot is not shown.

    The off index wraps from phase 7 back to phase 0 halfway through each angle,
    so running orders with off use two loops per angle (phases 0-3, then 4-7).
    """
    looped = LOOPED if looped is None else looped
    head = [f'"{name}"', OPEN, " " + " ".join(PORTS)]
    if not looped:
        body = " ".join(cycle_text(settings, steps, trigger, lambda im: slot(im[0], a, p + im[1]))
                        for a in range(N_ANGLES) for p in range(N_PHASES))
        return "\n".join(head + [f" <{body} >", "]"])
    # one variable per image track
    tracks = list(dict.fromkeys(im for st in steps for im in IMAGES[st] if im is not None))
    var = {t: f"v{i + 1}" for i, t in enumerate(tracks)}
    if any(d for _, d in tracks):
        runs = [(a, p, PI) for a in range(N_ANGLES) for p in (0, PI)]
    else:
        runs = [(0, 0, BLOCK)]
    incs = " ".join(f"{var[t]}+=1" for t in tracks)
    body = cycle_text(settings, steps, trigger, var.get)
    groups = []
    for a, p, count in runs:
        start = {t: slot(t[0], a, p + t[1]) for t in tracks}
        groups.append("<" + " ".join(f"{var[t]}={start[t]}" for t in tracks) + ">")
        groups.append(f"{{{incs} {var[tracks[0]]}=={start[tracks[0]] + count} {body} }}")
    first = {t: slot(t[0], 0, t[1]) for t in tracks}
    return "\n".join(head + [f" int {var[t]}={first[t]}" for t in tracks]
                     + [" " + g for g in groups] + ["]"])


def check_settings():
    for name in ("PERIOD_488", "PERIOD_405", "ANGLES_405", "PHASE_405"):
        if len(globals()[name]) != N_ANGLES:
            raise ValueError(f"{name} needs {N_ANGLES} values, one per angle")
    if N_PHASES % 2:
        raise ValueError("N_PHASES must be even: off reuses the 488 image half a set away")
    if min(PERIOD_488 + PERIOD_405) < MIN_PERIOD:
        raise ValueError(f"a period is below the {MIN_PERIOD} px passband limit")
    if RESET not in ("all_on", "two_image"):
        raise ValueError('RESET must be "all_on" or "two_image"')
    for name, settings in PROTEINS.items():
        for step in CYCLE:
            seq, pairs = settings[step]
            if seq not in SEQUENCES or pairs < 1:
                raise ValueError(f"{name} {step}: unknown sequence or fewer than 1 pair")
    for step, d in DELAY_US.items():
        if d and (not 20 <= d <= 20000 or d % 10):
            raise ValueError(f"delay after {step}: {d} us is not 20-20000 in steps of 10")
    if RESET == "all_on" and BASE <= ALL_ON < BASE + len(COLORS) * BLOCK:
        raise ValueError("ALL_ON lies inside the grating slots")
    if BASE + len(COLORS) * BLOCK > 1024:
        raise ValueError("images would run past slot 1023")


if __name__ == "__main__":
    check_settings()
    os.makedirs(SVD, exist_ok=True)
    names = []
    for c, a, p in image_order():
        period, angle, phase = pattern_settings(c, a, p)
        pattern = generate_grating_binary_phase(SIZE, period, angle, phase)
        names.append(file_name(c, a, p))
        Image.fromarray(pattern).convert("1", dither=Image.Dither.NONE).save(
            os.path.join(SVD, names[-1]))

    with open(os.path.join(SVD, STEM + "_filelist.txt"), "w") as fh:
        fh.writelines(f'1 "{n}"\n' for n in names)
    with open(os.path.join(SVD, STEM + "_ro.txt"), "w") as fh:
        fh.write("\n\n".join(running_order(n, *f) for n, f in RUNNING_ORDERS.items()) + "\n")

    print(f"{len(names)} images -> {SVD}, grating {PERIOD} px")
    for c in COLORS:
        print(f"  {c} slots {slot(c, 0, 0)}-{slot(c, N_ANGLES - 1, N_PHASES - 1)}")
    for name, settings in PROTEINS.items():
        print(f"{name}, assuming {settings['peak']} W/cm2 peak at 488 nm")
        for step in CYCLE:
            seq, pairs = settings[step]
            light, _ = step_time(settings, step)
            text = f"  {step:5s} {seq} x{pairs}  light {light / 1000:4.1f} ms per image"
            if step != "on":
                low, high = (settings["peak"] * light * 1e-6 / d for d in settings["dose"][::-1])
                text += f", {low:.1f}-{high:.1f} lifetimes"
            print(text)
        t = raw_image_time(settings) / 1000
        print(f"  raw image {t:.2f} ms (1trig triggers must be further apart), "
              f"set of {BLOCK} {t * BLOCK / 1000:.2f} s")
    if PERIOD_405 == PERIOD_488 and not any(PHASE_405):
        print("NOTE: 405 is not calibrated; it uses the same grating as 488.")
