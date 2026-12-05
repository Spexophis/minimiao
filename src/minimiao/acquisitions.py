# -*- coding: utf-8 -*-
"""
Acquisitions
============

Write your own acquisition here. The framework does the rest:
  - an Acq Panel group with your parameters and a Run button is created automatically
  - Run: reads the Trigger Box rows, laser and camera settings from the Ctrl Panel and
    prepares the devices, creates the folder <YYYYMMDDHHMM>_<name>/, then records one stack per
    step: [action] -> [laser power] -> camera on -> [SLM slot, wait 20 ms] -> fire DO/AO ->
    collect Frame # frames (short stacks are saved and noted) -> save <file>
  - <name>.json with every stack, live camera in the viewer, Esc aborts

An acquisition is ONE function that returns a list of steps:

    @acquisition("My Title", params=[Int(...), Float(...), ...])
    def my_name(value1, value2, ...):          # one argument per parameter, in order
        return [step(file="...", slot=..., power_mw=..., frames=..., wait_ms=..., action=..., info=...), ...]

Int(...) becomes a spin box, Float(...) a double spin box in the Acq Panel.

Full guide for students: docs/ACQUISITIONS.md
"""

ACQUISITIONS = {}  # name -> {"title", "params", "plan"}; filled by @acquisition, read by the Acq Panel


class Int:
    """Whole-number parameter (spin box)."""
    def __init__(self, label, default, min=0, max=100000, step=1):
        self.label, self.default, self.min, self.max, self.step = label, int(default), int(min), int(max), int(step)


class Float:
    """Decimal parameter (double spin box)."""
    def __init__(self, label, default, min=0.0, max=1000.0, step=0.1, decimals=2):
        self.label, self.default, self.min, self.max = label, float(default), float(min), float(max)
        self.step, self.decimals = float(step), int(decimals)


def acquisition(title, params=()):
    """Register a plan function as an acquisition (its function name is the folder / JSON name)."""
    def register(plan):
        ACQUISITIONS[plan.__name__] = {"title": title, "params": list(params), "plan": plan}
        return plan
    return register


def step(file, slot=None, power_mw=None, frames=None, wait_ms=None, action=None, info=None):
    """
    One stack.
      file      file name of the stack, e.g. "slot_03.tif"
      slot      SLM slot to show before triggering (None: leave the SLM as it is, no wait)
      power_mw  laser power for this stack (None: keep the current power)
      frames    frames in this stack (None: Frame # from the Ctrl Panel)
      wait_ms   wait after showing the slot, before triggering (None: 20 ms)
      action    optional function action(devs), run first, e.g. lambda devs: devs.<device>.<method>(...)
      info      optional dict saved with this stack in the metadata
    """
    return {"file": file, "slot": slot, "power_mw": power_mw, "frames": frames, "wait_ms": wait_ms,
            "action": action, "info": info or {}}


# ================================================================ examples

@acquisition("Sequential (SLM slots)", params=[
    Int("From slot", default=1, min=1, max=1024),
    Int("To slot", default=6, min=1, max=1024)])
def sequential(first, last):
    return [step(f"slot_{s:02d}.tif", slot=s) for s in range(first, last + 1)]


@acquisition("Power Ramp (SLM slots x laser power)", params=[
    Int("From slot", default=1, min=1, max=1024),
    Int("To slot", default=6, min=1, max=1024),
    Float("Power p1 / mW", default=1.0, min=0, max=200, step=0.1),
    Float("Power pn / mW", default=10.0, min=0, max=200, step=0.1),
    Int("Steps n", default=10, min=1, max=1000)])
def power_ramp(first, last, p1, pn, n):
    powers = [round(p1 + (pn - p1) * k / max(n - 1, 1), 3) for k in range(n)]
    return [step(f"slot_{s:02d}_power_{k:02d}_{pw:.2f}mW.tif", slot=s, power_mw=pw)
            for s in range(first, last + 1) for k, pw in enumerate(powers)]


# ================================================================ template: copy, rename, fill in
#
# @acquisition("My Acquisition", params=[
#     Int("Some value", default=1, min=0, max=100),
#     Float("Other value", default=0.5, min=0, max=10, step=0.05, decimals=2)])
# def my_acquisition(some_value, other_value):
#     steps = []
#     for k in range(some_value):
#         steps.append(step(f"stack_{k:03d}.tif",
#                           slot=None,                 # or an SLM slot number
#                           power_mw=None,             # or a laser power
#                           frames=None,               # or a frame count for this stack
#                           wait_ms=None,              # or a wait after the slot (ms)
#                           action=None,               # or lambda devs: <set a device>
#                           info={"k": k}))
#     return steps
