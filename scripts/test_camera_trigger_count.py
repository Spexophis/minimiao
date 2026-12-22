# -*- coding: utf-8 -*-
"""
Camera + TriggerBox test: does the camera record one frame per DO#1 pulse, and if not, is the
first or the last pulse lost?

Runs (camera on external rising-edge trigger, DO#1 -> camera trigger input):
    1. 10 pulses, 10 ms wide, 100 ms apart        (slow: no timing stress)
    2.  1 pulse,  10 ms wide
    3. 3000 pulses, PULSE ms wide, 1 ms apart     (the acquisition case)

Close minimiao first (camera and serial port must be free), then from the repository folder:
    python scripts/test_camera_trigger_count.py
    python scripts/test_camera_trigger_count.py --port COM5 --exposure 0.5 --pulse 0.1 --roi 1472 1472 256 256 1

Frames are written to a temporary folder that is deleted at the end. The camera counts every frame it
gets (no frame limit), so an extra pulse would show up too.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from minimiao.devices import trigger_box as tbx  # noqa: E402
from minimiao.devices.kinetix_camera_proxy import KinetixCameraProxy  # noqa: E402


def do1(start, width, interval, n):
    rows = [{"channel": 1, "start_ms": start, "width_ms": width, "interval_ms": interval, "n_pulses": n}]
    rows += [{"channel": c, "start_ms": 0, "width_ms": 10, "interval_ms": 100, "n_pulses": 0} for c in range(2, 9)]
    return rows


def run(cam, tb, folder, name, rows, n_expected):
    seq, summary = tbx.sequence_from_outputs(rows)
    print(f"\n== {name}: {tbx.describe_outputs(summary)}  (clock {seq.sysclk_hz} Hz)")
    for c in seq.commands():
        print("   box:", c)
    tb.prepare(seq)
    path = os.path.join(folder, name.split(":")[0].replace(" ", "_") + ".tif")
    cam.start_recording(path, n_frames=None, max_frames=None, bigtiff=False, preview=False)
    tb.execute(seq, wait=True)
    time.sleep(1.0)  # let the last frames arrive
    s = cam.stop_recording() or {}
    nrs = [n for n in (s.get("frame_nrs") or []) if n is not None]
    gaps = [(a, b) for a, b in zip(nrs, nrs[1:]) if b != a + 1]
    got = s.get("n_frames", len(nrs))
    print(f"   frames: {got} of {n_expected} expected | dropped by reader: {s.get('n_dropped')} | "
          f"camera frame numbers {nrs[0] if nrs else '-'}..{nrs[-1] if nrs else '-'}"
          + (f" | gaps {gaps[:5]}" if gaps else ""))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM7", help="TriggerBox serial port (default COM7)")
    ap.add_argument("--exposure", type=float, default=0.5, help="camera exposure in ms (default 0.5)")
    ap.add_argument("--pulse", type=float, default=0.1, help="DO#1 pulse width in ms for the 3000-pulse run")
    ap.add_argument("--roi", type=int, nargs=5, default=[1472, 1472, 256, 256, 1], metavar=("X", "Y", "NX", "NY", "BIN"),
                    help="camera ROI and binning (default 1472 1472 256 256 1)")
    ap.add_argument("--readout", type=int, nargs=3, default=[1, 0, 1], metavar=("PORT", "SPEED", "GAIN"),
                    help="camera readout port / speed / gain index (default 1 0 1, as minimiao)")
    a = ap.parse_args()
    warnings.simplefilter("ignore")

    folder = tempfile.mkdtemp(prefix="trigger_count_")
    cam = tb = None
    results = []
    try:
        cam = KinetixCameraProxy()
        x, y, nx, ny, bn = a.roi
        cam.s_bin, cam.p_bin = bn, bn
        cam.s1, cam.pixels_x = x, nx
        cam.p1, cam.pixels_y = y, ny
        cam.t_exposure = a.exposure
        cam.prepare_recording("external", *a.readout)
        info = cam.get_recording_info() or {}
        print(f"Camera: exposure {info.get('exposure_ms')} ms, readout {info.get('readout_time_ms')} ms, "
              f"ROI {info.get('pixels_x')} x {info.get('pixels_y')}, trigger {info.get('trigger_mode')}")
        tb = tbx.TriggerBox(a.port)
        for name, rows, n in (("run1: 10 slow pulses", do1(500, 10, 100, 10), 10),
                              ("run2: 1 pulse", do1(500, 10, 100, 1), 1),
                              ("run3: 3000 pulses at 1 kHz", do1(500, a.pulse, 1, 3000), 3000)):
            try:
                results.append((name, run(cam, tb, folder, name, rows, n), n))
            except Exception as e:
                print(f"   FAILED: {e}")
                results.append((name, None, n))
    finally:
        if tb is not None:
            try:
                tb.stop()
            except Exception:
                pass
            tb.close()
        if cam is not None:
            cam.close()
        shutil.rmtree(folder, ignore_errors=True)

    print("\nSUMMARY")
    for name, got, n in results:
        print(f"   {name:32s} {got} / {n}")
    r = {name.split(":")[0]: got for name, got, _ in results}
    if r.get("run1") == 10 and r.get("run3") == 3000:
        print("   All pulses recorded.")
    elif r.get("run1") == 10:
        print("   Slow pulses all recorded; frames lost only at 1 kHz -> camera exposure + readout too close to 1 ms.")
    elif r.get("run1") == 9 and r.get("run2") == 0:
        print("   The first trigger of every run is lost (camera not ready, or the box skips the first pulse).")
    elif r.get("run1") == 9 and r.get("run2") == 1:
        print("   The last pulse of a train is lost at the window end (TriggerBox).")
    print("\nCopy everything above and send it back.")


if __name__ == "__main__":
    main()
