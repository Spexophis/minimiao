# Writing your own acquisition

An *acquisition* is anything that records one or more camera stacks while the program steps through
settings: SLM slots, laser powers, or something you control yourself. You write **one short
function** in `src/minimiao/acquisitions.py`. The program does everything else: the GUI controls,
preparing the devices, triggering, saving, metadata, the live view and aborting.

You do not need to touch any other file.

---

## 1. The idea in one picture

```
your function  ──►  a list of steps  ──►  the framework records one stack per step
(GUI values in)     (what to do)          (how to do it, always the same way)
```

For every step the framework does, in this order:

1. `action(devs)` – your own device code, if the step has one
2. set the laser power, if the step has one
3. start the camera (it waits for trigger edges)
4. show the SLM slot and wait (20 ms, or the step's `wait_ms`), if the step has a slot
5. fire the Trigger Box sequence (the DO / AO rows in the Ctrl Panel)
6. collect the frames (Frame #, or the step's `frames`) and save the stack under the step's file name

---

## 2. Your first acquisition (copy this)

Open `src/minimiao/acquisitions.py` and add at the end:

```python
@acquisition("Repeat One Slot", params=[
    Int("Slot", default=1, min=1, max=1024),
    Int("Repeats", default=5, min=1, max=1000)])
def repeat_slot(slot, repeats):
    return [step(f"slot_{slot:02d}_rep_{k:03d}.tif", slot=slot, info={"repeat": k})
            for k in range(repeats)]
```

Restart the program. The **Acq Panel** now has a group "Repeat One Slot" with two spin boxes
(Slot, Repeats) and a **Run** button. Clicking Run records `repeats` stacks of the chosen slot.

That is all.

---

## 3. Declaring parameters (the GUI controls)

`params` is a list. Each entry becomes one control in the Acq Panel, and its value is passed to your
function **as an argument, in the same order**.

| Helper | GUI control | Arguments |
|---|---|---|
| `Int(label, default, min, max, step=1)` | spin box (whole numbers) | `label` is the text next to the box |
| `Float(label, default, min, max, step=0.1, decimals=2)` | double spin box | `decimals` = digits shown |

```python
@acquisition("My Title", params=[
    Int("From slot", default=1, min=1, max=1024),
    Float("Power / mW", default=2.0, min=0, max=200, step=0.1),
])
def my_acquisition(first_slot, power):    # 2 parameters -> 2 arguments, same order
    ...
```

- The **title** is the group's heading in the Acq Panel.
- The **function name** (`my_acquisition`) is used for the data folder and the metadata file, so
  choose a short, clear name with no spaces.
- The values you type are remembered when the program is closed and reopened.

---

## 4. What a step can do

Your function returns a list of `step(...)`. **One step = one saved stack.**

```python
step(file,                 # file name of the stack, e.g. "slot_03.tif"   (required, must be unique)
     slot=None,            # SLM slot to show before triggering           (None: SLM not touched, no wait)
     power_mw=None,        # laser power for this stack                    (None: keep the current power)
     frames=None,          # frames in this stack                          (None: Frame # in the Ctrl Panel)
     wait_ms=None,         # wait after showing the slot, before the trigger (None: 20 ms)
     action=None,          # your own function action(devs), run first    (None: nothing)
     info=None)            # dict saved with this stack in the metadata    (None: nothing)
```

### Examples

```python
step("slot_05.tif", slot=5)                                  # show slot 5, record Frame # frames
step("slot_05_2mW.tif", slot=5, power_mw=2.0)                # same, at 2 mW
step("long.tif", slot=5, frames=5000)                        # this stack only: 5000 frames
step("slow_slm.tif", slot=5, wait_ms=100)                    # wait 100 ms after the slot instead of 20
step("dark.tif")                                             # no slot, no power change: just trigger + record
step("z_010.tif", action=lambda devs: move_stage(devs, 10),  # your own device code first
     info={"z_um": 10})                                      # ... and remember the position in the metadata
```

### `action(devs)`

`action` is any function that takes one argument, `devs` (all devices: `devs.camera`, `devs.slm`,
`devs.laser`, `devs.trg`, ...). It runs **before** everything else in that step.

```python
def set_my_device(devs, value):
    devs.my_device.set_value(value)

steps = [step(f"v_{v:.1f}.tif", action=lambda devs, v=v: set_my_device(devs, v), info={"value": v})
         for v in (0.5, 1.0, 1.5)]
```

Note the `v=v` in the lambda: it freezes the value of `v` for each step. Without it, every step would
use the last value of the loop.

---

## 5. What is read from the Ctrl Panel (not from your acquisition)

When you click Run, these settings are read from the **Ctrl Panel** and the devices are prepared once:

| Setting | Where |
|---|---|
| Trigger Box sequence | the DO#1–8 and AO#1–4 rows (exactly what **Fire** would send) |
| Laser | Laser 473 power (laser set to modulation mode: light only while its TTL is high) |
| Camera | ROI, binning, exposure, readout; camera set to **external trigger** |
| Frames per stack | **Frame #** (unless a step sets `frames`) |

So the camera must be triggered by one of the DO rows, and **the number of camera pulses (N in that
DO row) should equal the number of frames per stack.** Use **Show Traces** to check the sequence
before running.

---

## 6. What you get

```
<data folder>/202612051430_my_acquisition/      # <YYYYMMDDHHMM>_<function name>
    slot_01.tif                                  # one file per step (your file names)
    slot_02.tif
    ...
    my_acquisition.json                          # metadata, rewritten after every stack
```

A second run in the same minute gets `_2`, `_3`, ... so nothing is overwritten.

The JSON contains:

- `status`: `complete`, `aborted` or `error: ...`
- `plan`: the parameter values you used and the number of stacks
- `camera`, `laser`, `trigger_box`: the settings and the exact Trigger Box commands
- `stacks`: one entry per stack, with `file`, `slot`, `power_mw`, `frames_expected`,
  `frames_received`, `complete`, `wait_ms`, timing, and everything you put in `info`
- `warnings`: e.g. stacks that are short of frames

**Missing frames:** if a stack does not reach its frame count, the framework waits at most 0.5 s after
the trigger sequence, then saves the stack as it is, marks it `complete: false` with a note, and
continues. A run never hangs on a missing frame.

**Abort:** Esc (or closing the progress dialog) stops after the current stack. Everything recorded
so far is saved, and the JSON says `aborted`.

At the end (also after an abort or error) the Trigger Box is stopped. The laser is left as it is.

---

## 7. Rules and tips

1. **File names must be unique** within an acquisition (the run will not start otherwise). Put the
   loop variables in the name: `f"slot_{s:02d}_power_{k:02d}.tif"`.
2. **Keep the plan function fast and free of hardware calls.** It only builds the list; hardware
   is used later, step by step. Put device code in `action`.
3. **Do not change the Trigger Box in an `action`.** The sequence is uploaded once at the start and
   replayed for every stack. To use a different sequence, change the DO / AO rows and start a new run.
4. **Do not touch GUI widgets in an `action`.** Actions run in a background thread; use `devs` only.
5. **Laser powers** must be within the laser's range (0–200 mW); the run will not start otherwise.
6. **Restart the program** after editing `acquisitions.py` to see your new acquisition.
7. Look at the two built-in examples, `sequential` and `power_ramp`, at the end of
   `acquisitions.py`; they are good starting points.

---

## 8. Template

```python
@acquisition("My Acquisition", params=[
    Int("Some value", default=1, min=0, max=100),
    Float("Other value", default=0.5, min=0, max=10, step=0.05, decimals=2)])
def my_acquisition(some_value, other_value):
    steps = []
    for k in range(some_value):
        steps.append(step(f"stack_{k:03d}.tif",
                          slot=None,          # or an SLM slot number
                          power_mw=None,      # or a laser power
                          frames=None,        # or a frame count for this stack
                          wait_ms=None,       # or a wait after the slot (ms)
                          action=None,        # or lambda devs: <set a device>
                          info={"k": k}))
    return steps
```
