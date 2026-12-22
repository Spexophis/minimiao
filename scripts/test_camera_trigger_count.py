# -*- coding: utf-8 -*-
"""
Camera + TriggerBox test: does the camera record one frame per DO#1 pulse, and if not, is the
first or the last pulse lost?

Runs (camera on external rising-edge trigger, DO#1 -> camera trigger input):
    1. 10 pulses, 10 ms wide, 100 ms apart        (slow: no timing stress)
    2.  1 pulse,  10 ms wide
    3. 3000 pulses, PULSE ms wide, 1 ms apart     (DO#1 alone)
    4. full settings: run 3 plus DO#2 5 x 10 ms at 5 Hz, DO#3 10 x 10 ms at 50 Hz, AO#1 4 V, AO#2 1 V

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


def full(pulse):
    """The acquisition settings (screenshot): DO#1 camera 3000 x PULSE ms at 1 kHz, DO#2 5 x 10 ms at 5 Hz,
    DO#3 10 x 10 ms at 50 Hz, AO#1 4 V 400-3805 ms, AO#2 1 V 1400-2400 ms."""
    rows = do1(500, pulse, 1, 3000)
    rows[1].update(start_ms=1400, width_ms=10, interval_ms=200, n_pulses=5)
    rows[2].update(start_ms=1000, width_ms=10, interval_ms=20, n_pulses=10)
    rows += [{"kind": "analog", "channel": 1, "start_ms": 400, "duration_ms": 3405, "v_start": 4, "v_stop": 4},
             {"kind": "analog", "channel": 2, "start_ms": 1400, "duration_ms": 1000, "v_start": 1, "v_stop": 1}]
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
    ap.add_argument("--roi", type=int, nargs=5, default=[0, 400, 2400, 1580, 2], metavar=("X", "Y", "NX", "NY", "BIN"),
                    help="camera ROI and binning (default 1472 1472 256 256 2)")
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
                              ("run3: 3000 pulses at 1 kHz", do1(500, a.pulse, 1, 3000), 3000),
                              ("run4: full settings", full(a.pulse), 3000)):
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
    if r.get("run3") == 3000 and r.get("run4") is not None and r.get("run4") < 3000:
        print("   DO#1 alone: all frames; with the other outputs: frames lost -> the box is overloaded at its clock.\n"
              "   Widen the camera pulse (e.g. --pulse 0.5 -> 4 kHz clock) and run again.")
    elif r.get("run1") == 10 and r.get("run3") == 3000 and r.get("run4") == 3000:
        print("   All pulses recorded, also with the full settings: with these camera settings nothing is lost.\n"
              "   If the GUI acquisition still gets 2999, run this again with its exact ROI / exposure.")
    elif r.get("run1") == 10 and r.get("run3") == 3000:
        print("   All pulses recorded.")
    elif None in r.values():
        print("   A run failed (see FAILED above); no verdict.")
    elif r.get("run1") == 10:
        print("   Slow pulses all recorded; frames lost only at 1 kHz -> camera exposure + readout too close to 1 ms.")
    elif r.get("run1") == 9 and r.get("run2") == 0:
        print("   The first trigger of every run is lost (camera not ready, or the box skips the first pulse).")
    elif r.get("run1") == 9 and r.get("run2") == 1:
        print("   The last pulse of a train is lost at the window end (TriggerBox).")
    print("\nCopy everything above and send it back.")


if __name__ == "__main__":
    main()


r'''
INFO: [Camera] Kinetix camera opened: PMPCIECam00
INFO: [Camera] Kinetix Serial Number: A24F723013
INFO: [Camera] Readout port set to index 1
INFO: [Camera] Speed index 0 (Standard)
INFO: [Camera] Gain index 1 (Sensitivity)
INFO: [Camera] ROI: s1=0p1=400bin=2x2 → 2400x1580 px
INFO: [Camera] Exposure mode: External Rising-Edge Trigger
INFO: [Camera] Expose-out mode: First Row
INFO: [Camera] Exposure time: 0.5 ms (1 us resolution)
INFO: [Camera] Readout time: 1.000 ms
INFO: [Camera] Pixel time: 5 ns
Camera: exposure 0.5 ms, readout 1 ms, ROI 2400 x 1580, trigger external

== run1: 10 slow pulses: DO#1: 10 x 10 ms every 100 ms from 500 ms  (clock 1000 Hz)
   box: SYSCLK:16:1000
   box: TRIG:8:0
   box: DIG1:16:500;1455;10;10000;1
   box: DIG1EN:8:1
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:1000
   OK: System clock set to 1000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:500;1455;10;10000;1
   OK: DIG1 pulse: start=500 ms stop=1455 ms freq=10 Hz width=10000 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 1000 Hz (TCC0, DIV1)
   DIG1: 500.0-1455.0 ms, 10.00 Hz, 10.000 ms pulse, out=1 (SW)
INFO: [Camera] Recording to C:\Users\Janos\AppData\Local\Temp\trigger_count_1famw111\run1.tif (continuous, buffer 283 frames; up to 163.8 GB of frames can wait in RAM for the disk)
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 1000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:68
INFO: >> STATUS
   STATUS:RUNNING,TICK:233
INFO: >> STATUS
   STATUS:RUNNING,TICK:392
INFO: >> STATUS
   STATUS:RUNNING,TICK:552
INFO: >> STATUS
   STATUS:RUNNING,TICK:713
INFO: >> STATUS
   STATUS:RUNNING,TICK:871
INFO: >> STATUS
   STATUS:RUNNING,TICK:1029
INFO: >> STATUS
   STATUS:RUNNING,TICK:1190
INFO: >> STATUS
   STATUS:RUNNING,TICK:1351
INFO: >> STATUS
   STATUS:ARMED,TICK:1455
INFO:    done: STATUS ARMED, TICK 1455
INFO: [Camera] Recording stopped: 10 frames, 0 dropped
   frames: 10 of 10 expected | dropped by reader: 0 | camera frame numbers 1..10

== run2: 1 pulse: DO#1: 1 x 10 ms from 500 ms  (clock 1000 Hz)
   box: SYSCLK:16:1000
   box: TRIG:8:0
   box: DIGTRIG1:16:500;510;1
   box: DIG1EN:8:1
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:1000
   OK: System clock set to 1000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIGTRIG1:16:500;510;1
   OK: DIG1 trigger: start=500 ms stop=510 ms out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 1000 Hz (TCC0, DIV1)
   DIG1 TRIG: 500.0-510.0 ms, out=1
INFO: [Camera] Recording to C:\Users\Janos\AppData\Local\Temp\trigger_count_1famw111\run2.tif (continuous, buffer 283 frames; up to 163.7 GB of frames can wait in RAM for the disk)
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 1000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:58
INFO: >> STATUS
   STATUS:RUNNING,TICK:223
INFO: >> STATUS
   STATUS:RUNNING,TICK:381
INFO: >> STATUS
   STATUS:ARMED,TICK:510
INFO:    done: STATUS ARMED, TICK 510
INFO: [Camera] Recording stopped: 1 frames, 0 dropped
   frames: 1 of 1 expected | dropped by reader: 0 | camera frame numbers 11..11

== run3: 3000 pulses at 1 kHz: DO#1: 3000 x 0.1 ms every 1 ms from 500 ms  (clock 20000 Hz)
   box: SYSCLK:16:20000
   box: TRIG:8:0
   box: DIG1:16:500;3500;1000;100;1
   box: DIG1EN:8:1
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:20000
   OK: System clock set to 20000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> DIG1:16:500;3500;1000;100;1
   OK: DIG1 pulse: start=500 ms stop=3500 ms freq=1000 Hz width=100 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 20000 Hz (TCC0, DIV1)
   DIG1: 500.0-3500.0 ms, 1000.00 Hz, 0.100 ms pulse, out=1 (SW)
INFO: [Camera] Recording to C:\Users\Janos\AppData\Local\Temp\trigger_count_1famw111\run3.tif (continuous, buffer 283 frames; up to 163.7 GB of frames can wait in RAM for the disk)
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 20000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:1156
INFO: >> STATUS
   STATUS:RUNNING,TICK:4420
INFO: >> STATUS
   STATUS:RUNNING,TICK:7640
INFO: >> STATUS
   STATUS:RUNNING,TICK:10808
INFO: >> STATUS
   STATUS:RUNNING,TICK:14026
INFO: >> STATUS
   STATUS:RUNNING,TICK:17196
INFO: >> STATUS
   STATUS:RUNNING,TICK:20400
INFO: >> STATUS
   STATUS:RUNNING,TICK:23617
INFO: >> STATUS
   STATUS:RUNNING,TICK:26785
INFO: >> STATUS
   STATUS:RUNNING,TICK:29997
INFO: >> STATUS
   STATUS:RUNNING,TICK:33157
INFO: >> STATUS
   STATUS:RUNNING,TICK:36373
INFO: >> STATUS
   STATUS:RUNNING,TICK:39580
INFO: >> STATUS
   STATUS:RUNNING,TICK:42779
INFO: >> STATUS
   STATUS:RUNNING,TICK:45960
INFO: >> STATUS
   STATUS:RUNNING,TICK:49160
INFO: >> STATUS
   STATUS:RUNNING,TICK:52358
INFO: >> STATUS
   STATUS:RUNNING,TICK:55554
INFO: >> STATUS
   STATUS:RUNNING,TICK:58714
INFO: >> STATUS
   STATUS:RUNNING,TICK:61941
INFO: >> STATUS
   STATUS:RUNNING,TICK:65123
INFO: >> STATUS
   STATUS:RUNNING,TICK:68322
INFO: >> STATUS
   STATUS:ARMED,TICK:70000
INFO:    done: STATUS ARMED, TICK 70000
INFO: [Camera] Recording stopped: 3000 frames, 0 dropped
   frames: 3000 of 3000 expected | dropped by reader: 0 | camera frame numbers 12..3011

== run4: full settings: DO#1: 3000 x 0.1 ms every 1 ms from 500 ms; DO#2: 5 x 10 ms every 200 ms from 1400 ms; DO#3: 10 x 10 ms every 20 ms from 1000 ms; AO#1: 4 V, 400-3805 ms; AO#2: 1 V, 1400-2400 ms  (clock 20000 Hz)
   box: SYSCLK:16:20000
   box: TRIG:8:0
   box: ANA1:16:400;3805;4000
   box: ANA1EN:8:1
   box: ANA2:16:1400;2400;1000
   box: ANA2EN:8:1
   box: DIG1:16:500;3500;1000;100;1
   box: DIG1EN:8:1
   box: DIG2:16:1400;2305;5;10000;2
   box: DIG2EN:8:1
   box: DIG3:16:1000;1195;50;10000;3
   box: DIG3EN:8:1
INFO: >> RESET
   OK: System reset - all channels cleared, defaults restored
INFO: >> SYSCLK:16:20000
   OK: System clock set to 20000 Hz
INFO: >> TRIG:8:0
   OK: Trigger mode = SOFTWARE (RUN)
INFO: >> ANA1:16:400;3805;4000
   OK: ANA1 fixed: start=0 ms stop=0 ms voltage=4000 mV
INFO: >> ANA1EN:8:1
   OK: ANA1 enabled
INFO: >> ANA2:16:1400;2400;1000
   OK: ANA2 fixed: start=0 ms stop=0 ms voltage=1000 mV
INFO: >> ANA2EN:8:1
   OK: ANA2 enabled
INFO: >> DIG1:16:500;3500;1000;100;1
   OK: DIG1 pulse: start=500 ms stop=3500 ms freq=1000 Hz width=100 us out=1
INFO: >> DIG1EN:8:1
   OK: DIG1 enabled
INFO: >> DIG2:16:1400;2305;5;10000;2
   OK: DIG2 pulse: start=1400 ms stop=2305 ms freq=5 Hz width=10000 us out=2
INFO: >> DIG2EN:8:1
   OK: DIG2 enabled
INFO: >> DIG3:16:1000;1195;50;10000;3
   OK: DIG3 pulse: start=1000 ms stop=1195 ms freq=50 Hz width=10000 us out=3
INFO: >> DIG3EN:8:1
   OK: DIG3 enabled
INFO: >> ARM
   OK: ARMED - GCLK4 prescaler=1 (48000000 Hz)
   System Clock: 20000 Hz (TCC0, DIV1)
   DIG1: 500.0-3500.0 ms, 1000.00 Hz, 0.100 ms pulse, out=1 (SW)
   DIG2: 1400.0-2305.0 ms, 5.00 Hz, 10.000 ms pulse, out=2 (SW)
   DIG3: 1000.0-1195.0 ms, 50.00 Hz, 10.000 ms pulse, out=3 (SW)
   ANA1: 400.0-3805.0 ms, 4.000 V
   ANA2: 1400.0-2400.0 ms, 1.000 V
INFO: [Camera] Recording to C:\Users\Janos\AppData\Local\Temp\trigger_count_1famw111\run4.tif (continuous, buffer 283 frames; up to 162.6 GB of frames can wait in RAM for the disk)
INFO: >> RUN
   OK: RUNNING - sequence started, system clock 20000 Hz
INFO: >> STATUS
   STATUS:RUNNING,TICK:1202
INFO: >> STATUS
   STATUS:RUNNING,TICK:4493
INFO: >> STATUS
   STATUS:RUNNING,TICK:7687
INFO: >> STATUS
   STATUS:RUNNING,TICK:10895
INFO: >> STATUS
   STATUS:RUNNING,TICK:14103
INFO: >> STATUS
   STATUS:RUNNING,TICK:17279
INFO: >> STATUS
   STATUS:RUNNING,TICK:20488
INFO: >> STATUS
   STATUS:RUNNING,TICK:23674
INFO: >> STATUS
   STATUS:RUNNING,TICK:26871
INFO: >> STATUS
   STATUS:RUNNING,TICK:30040
INFO: >> STATUS
   STATUS:RUNNING,TICK:33231
INFO: >> STATUS
   STATUS:RUNNING,TICK:36440
INFO: >> STATUS
   STATUS:RUNNING,TICK:39630
INFO: >> STATUS
   STATUS:RUNNING,TICK:42843
INFO: >> STATUS
   STATUS:RUNNING,TICK:46043
INFO: >> STATUS
   STATUS:RUNNING,TICK:49242
INFO: >> STATUS
   STATUS:RUNNING,TICK:52396
INFO: >> STATUS
   STATUS:RUNNING,TICK:55614
INFO: >> STATUS
   STATUS:RUNNING,TICK:58810
INFO: >> STATUS
   STATUS:RUNNING,TICK:62030
INFO: >> STATUS
   STATUS:RUNNING,TICK:65190
INFO: >> STATUS
   STATUS:RUNNING,TICK:68377
INFO: >> STATUS
   STATUS:RUNNING,TICK:71617
INFO: >> STATUS
   STATUS:RUNNING,TICK:74800
INFO: >> STATUS
   STATUS:ARMED,TICK:76100
INFO:    done: STATUS ARMED, TICK 76100
INFO: [Camera] Recording stopped: 2997 frames, 0 dropped
   frames: 2997 of 3000 expected | dropped by reader: 0 | camera frame numbers 3012..6008
INFO: >> STOP
   OK: STOPPED at 76100 (3805 ms)
INFO: [Camera] Kinetix camera closed

SUMMARY
   run1: 10 slow pulses             10 / 10
   run2: 1 pulse                    1 / 1
   run3: 3000 pulses at 1 kHz       3000 / 3000
   run4: full settings              2997 / 3000
   DO#1 alone: all frames; with the other outputs: frames lost -> the box is overloaded at its clock.
   Widen the camera pulse (e.g. --pulse 0.5 -> 4 kHz clock) and run again.

Copy everything above and send it back.

Process finished with exit code 0
'''