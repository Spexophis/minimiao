# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
Thorlabs PMT2100 / PMT1000-series (PMT1001, PMT1002) control through the
Thorlabs PMT2100 SDK DLL (PMT2100_SDK.h; installed with "Thorlabs PMT2100 4.0",
SDK component; needs the Keysight IO Libraries / VISA runtime the installer
lists).

From the PMT1000 series user guide (60-0105):
- gain = PMT control voltage 0.5 - 1.1 V (set here in percent, read back in V);
  setting the gain to 0 while the PMT is on switches it off;
- low-pass bandwidth 80 MHz, 2.5 MHz or 250 kHz;
- the output is negative and can be offset ("output offset"); output range
  +/-1.5 V into 50 Ohm;
- the PMT1000 series has no overload trip circuit: keep the average anode
  current below 100 uA (strong light can permanently damage the photocathode);
- warm-up 30 - 60 min before applying the control voltage.

The SDK exposes one parameter interface for up to six PMTs on a device:
SetParam / GetParam with the parameter IDs below (gain in %, enable,
bandwidth in Hz, output offset in V, trip status, gain voltage, serial
number). As in Thorlabs' PMT2100Test.cpp, every change is applied with
PreflightPosition, SetupPosition, StartPosition, StatusPosition (while busy)
and PostflightPosition; TeardownDevice ends the session. Every set value is
checked against the range GetParamInfo reports.

Config (optional, all keys optional)::

    "PMT2100": {"DLL": "C:/.../ThorPMT2100.dll", "Device": 0, "Channel": 1,
                "Gain": 0.0, "Bandwidth": null, "Offset": null}
"""

import ctypes
import os
import time

from minimiao import logger

# --- PMT2100_SDK.h: enum Params (values as compiled from the header) -----------------
PARAM_DEVICE_TYPE = 0
PARAM_CONNECTED_PMTS = 782
_GAIN = {1: 700, 2: 702, 3: 704, 4: 706, 5: 766, 6: 774}            # PMTn_GAIN_POS (percent)
_ENABLE = {1: 701, 2: 703, 3: 705, 4: 707, 5: 767, 6: 775}          # PMTn_ENABLE
_SAFETY = {1: 713, 2: 714, 3: 715, 4: 716, 5: 769, 6: 777}          # PMTn_SAFETY (trip, read only)
_BANDWIDTH = {1: 722, 2: 723, 3: 724, 4: 725, 5: 768, 6: 776}       # PMTn_BANDWIDTH_POS (Hz)
_GAIN_VOLTS = {1: 750, 2: 754, 3: 758, 4: 762, 5: 770, 6: 778}      # PMTn_GAIN_POS_CURRENT_VOLTS (read only)
_OFFSET = {1: 751, 2: 755, 3: 759, 4: 763, 5: 771, 6: 779}          # PMTn_OUTPUT_OFFSET (V)
_OFFSET_NOW = {1: 752, 2: 756, 3: 760, 4: 764, 5: 772, 6: 780}      # PMTn_OUTPUT_OFFSET_CURRENT (read only)
_SERIAL = {1: 753, 2: 757, 3: 761, 4: 765, 5: 773, 6: 781}          # PMTn_SERIALNUMBER (read only)
_BANDWIDTH_NOW = {n: 919 + n for n in range(1, 7)}                    # PMTn_BANDWIDTH_POS_CURRENT (Hz)
# enum DeviceType: bit of each PMT in PARAM_CONNECTED_PMTS / PARAM_DEVICE_TYPE
DEVICE_BITS = {1: 0x00000400, 2: 0x00000800, 3: 0x00080000, 4: 0x00100000, 5: 0x04000000, 6: 0x08000000}
# enum ParamType / StatusType
TYPE_LONG, TYPE_DOUBLE = 0, 1
STATUS_BUSY, STATUS_READY, STATUS_ERROR = 0, 1, 2

DEFAULT_DLL_NAMES = ("ThorPMT2100.dll", "PMT2100.dll", "PMT2100_SDK.dll")
# where the PMT2100 installer puts the software (searched if no DLL path is configured)
DEFAULT_INSTALL_DIRS = ("C:/Program Files/Thorlabs/PMT2100 4.0", "C:/Program Files/Thorlabs")
BANDWIDTHS_HZ = (250e3, 2.5e6, 80e6)  # low-pass settings of the amplifier


class PMT2100Error(RuntimeError):
    pass


def _guide_param_info(param_id):
    """Parameter info from the PMT1000 series user guide, for SDKs without GetParamInfo:
    (type, available, read_only, min, max, default)."""
    if param_id in _GAIN.values():
        return TYPE_DOUBLE, True, False, 0.0, 100.0, 0.0
    if param_id in _ENABLE.values():
        return TYPE_LONG, True, False, 0.0, 1.0, 0.0
    if param_id in _BANDWIDTH.values():
        return TYPE_DOUBLE, True, False, min(BANDWIDTHS_HZ), max(BANDWIDTHS_HZ), max(BANDWIDTHS_HZ)
    if param_id in _OFFSET.values():
        return TYPE_DOUBLE, True, False, -1.5, 1.5, 0.0
    if param_id in _SAFETY.values():
        return TYPE_LONG, False, True, 0.0, 1.0, 0.0  # PMT1000 series: no trip circuit
    # read-only values (gain volts, current offset / bandwidth, serial, connected mask)
    return TYPE_DOUBLE, True, True, 0.0, 0.0, 0.0


class ThorlabsPMT2100:
    """One PMT (``channel`` 1-6) on the Thorlabs PMT2100 SDK, e.g. a PMT1001 (channel 1)."""

    def __init__(self, logg=None, config=None, dll=None):
        """``dll``: an already loaded SDK library (for tests); otherwise loaded from the
        config "PMT2100" / "DLL" path or the default DLL names."""
        self.logg = logg or logger.setup_logging()
        cfg = (config or {}).get("PMT2100", {}) if isinstance(config, dict) else {}
        self.channel = int(cfg.get("Channel", 1))
        if self.channel not in _GAIN:
            raise PMT2100Error(f"PMT channel must be 1-6, got {self.channel}")
        self._dll = dll if dll is not None else self._load_dll(cfg.get("DLL"))
        self._declare_functions()
        self._open = False
        self._connect(int(cfg.get("Device", 0)))
        # start safe: gain at the configured value (0 by default), high voltage off
        self.set_gain(float(cfg.get("Gain", 0.0)))
        if cfg.get("Bandwidth") is not None:
            self.set_bandwidth(float(cfg["Bandwidth"]))
        if cfg.get("Offset") is not None:
            self.set_offset(float(cfg["Offset"]))
        self.enable(False)

    # ------------------------------------------------------------------ DLL
    def _load_dll(self, path):
        """The configured DLL, else the default names on the DLL search path, else any
        DLL in the PMT2100 install folder that exports the SDK functions."""
        candidates = [path] if path else list(DEFAULT_DLL_NAMES) + self._installed_dlls()
        errors = []
        for name in candidates:
            try:
                folder = os.path.dirname(name)
                if folder and hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(os.path.abspath(folder))  # its own dependencies
                lib = ctypes.CDLL(name)  # WINAPIV = cdecl
                if all(hasattr(lib, f) for f in ("FindDevices", "SelectDevice", "SetParam", "GetParam")):
                    self.dll_path = self._module_path(lib) or os.path.abspath(name)
                    self.logg.info(f"PMT2100 SDK: {self.dll_path}")
                    return lib
                errors.append(f"{name}: not the PMT2100 SDK")
            except OSError as e:
                errors.append(f"{name}: {e}")
        raise PMT2100Error("PMT2100 SDK DLL not found (" + "; ".join(errors[-4:]) + "). "
                           "Install the PMT2100 software with the SDK component, or set config "
                           "'PMT2100' / 'DLL' to the SDK DLL path.")

    @staticmethod
    def _module_path(lib):
        """Full path of a loaded DLL (Windows), or None."""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            if ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(lib._handle), buf, len(buf)):
                return buf.value
        except Exception:
            pass
        return None

    @staticmethod
    def _installed_dlls():
        import glob
        found = []
        for root in DEFAULT_INSTALL_DIRS:
            found += sorted(glob.glob(os.path.join(root, "**", "*PMT*.dll"), recursive=True))
        return found

    def _declare_functions(self):
        d, L, D = self._dll, ctypes.c_long, ctypes.c_double
        P = ctypes.POINTER
        sig = {
            "FindDevices": [P(L)], "SelectDevice": [L], "TeardownDevice": [],
            "GetParamInfo": [L, P(L), P(L), P(L), P(D), P(D), P(D)],
            "SetParam": [L, D], "GetParam": [L, P(D)],
            "PreflightPosition": [], "SetupPosition": [], "StartPosition": [],
            "StatusPosition": [P(L)], "PostflightPosition": [],
            "ReadPosition": [ctypes.c_int, P(D)], "GetLastErrorMsg": [ctypes.c_wchar_p, L],
        }
        # functions the driver cannot work without; the others are used if the DLL exports them
        required = {"FindDevices", "SelectDevice", "TeardownDevice", "SetParam", "GetParam",
                    "PreflightPosition", "SetupPosition", "StartPosition", "StatusPosition",
                    "PostflightPosition"}
        self._has = set()
        missing = []
        for name, args in sig.items():
            try:
                f = getattr(d, name)
            except AttributeError:
                if name in required:
                    missing.append(name)
                continue
            f.argtypes, f.restype = args, L
            self._has.add(name)
        if missing:
            raise PMT2100Error(f"PMT2100 SDK DLL {getattr(d, '_name', '')} lacks {', '.join(missing)}")
        absent = sorted(set(sig) - self._has)
        if absent:
            self.logg.info(f"PMT2100 SDK: optional functions not exported: {', '.join(absent)}")

    def _last_error(self):
        if "GetLastErrorMsg" not in self._has:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        try:
            self._dll.GetLastErrorMsg(buf, len(buf))
        except Exception:
            return ""
        return buf.value

    def _check(self, ok, what):
        """SDK functions return nonzero on success."""
        if not ok:
            raise PMT2100Error(f"PMT2100 {what} failed: {self._last_error() or 'no error message'}")

    # ------------------------------------------------------------------ session
    def _search_dirs(self):
        """Working folders to search the PMT from: the current one, the SDK DLL's folder and
        the Thorlabs folders above it / the install folders (the SDK reads its PMT settings
        file - serial numbers - relative to the working folder)."""
        dirs = [os.getcwd()]
        dll_path = getattr(self, "dll_path", None)
        if dll_path:
            d = os.path.dirname(os.path.abspath(dll_path))
            for _ in range(3):
                dirs.append(d)
                parent = os.path.dirname(d)
                if parent == d or os.path.basename(parent).lower() in ("program files", "program files (x86)"):
                    break
                d = parent
        dirs += [d for d in DEFAULT_INSTALL_DIRS if os.path.isdir(d)]
        out = []
        for d in dirs:
            if d and os.path.isdir(d) and os.path.normcase(os.path.abspath(d)) not in [os.path.normcase(o) for o in out]:
                out.append(os.path.abspath(d))
        return out

    @staticmethod
    def _settings_files(folder):
        import glob
        return sorted(os.path.basename(f) for f in glob.glob(os.path.join(folder, "*.xml"))
                      + glob.glob(os.path.join(folder, "*ettings*")))

    def _connect(self, device):
        n = ctypes.c_long(0)
        cwd = os.getcwd()
        tried = []
        try:
            for folder in self._search_dirs():
                os.chdir(folder)
                ok = self._dll.FindDevices(ctypes.byref(n))
                tried.append(f"{folder} (settings files: {', '.join(self._settings_files(folder)) or 'none'})"
                             f" -> {'%d found' % n.value if ok else 'failed'}")
                if ok and n.value >= 1:
                    if not 0 <= device < n.value:
                        raise PMT2100Error(f"PMT2100 device index {device} not available ({n.value} found)")
                    self._check(self._dll.SelectDevice(device), "SelectDevice")
                    if folder != cwd:
                        self.logg.info(f"PMT2100 found from {folder}")
                    break
            else:
                msg = self._last_error()
                raise PMT2100Error(
                    "PMT2100 FindDevices found no PMT" + (f" ({msg})" if msg else "") + ". Tried: "
                    + "; ".join(tried) + ". Check: the PMT is on USB and shows under 'USB Test and "
                    "Measurement Devices'; the PMT2100 Control program is closed; its Connection Settings "
                    "hold the PMT serial number ('Update Settings SN'; six-character SN prefixed with 00); "
                    "with NI software installed, the Keysight VISA settings (user guide 6.2.1).")
        finally:
            os.chdir(cwd)
        self._open = True
        mask = self.connected_mask()
        if mask is not None and not mask & DEVICE_BITS[self.channel]:
            self.logg.error(f"PMT2100: PMT {self.channel} is not connected (mask {mask:#x})")
        self.logg.info(f"PMT2100 connected: device {device} of {n.value}, PMT {self.channel}, "
                       f"serial {self.serial_number()}")

    def close(self):
        """Gain to 0 and high voltage off, then release the device."""
        if not self._open:
            return
        for step in (lambda: self.set_gain(0.0), lambda: self.enable(False)):
            try:
                step()
            except Exception as e:
                self.logg.error(f"PMT2100 close: {e}")
        try:
            self._check(self._dll.TeardownDevice(), "TeardownDevice")
        finally:
            self._open = False
            self.logg.info("PMT2100 closed")

    # ------------------------------------------------------------------ parameters
    def param_info(self, param_id):
        """(type, available, read_only, min, max, default) of a parameter; from GetParamInfo,
        or from the PMT1000 series user guide if the DLL does not export it."""
        if "GetParamInfo" not in self._has:
            return _guide_param_info(param_id)
        t, a, r = ctypes.c_long(), ctypes.c_long(), ctypes.c_long()
        mn, mx, df = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self._check(self._dll.GetParamInfo(param_id, ctypes.byref(t), ctypes.byref(a), ctypes.byref(r),
                                           ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(df)),
                    f"GetParamInfo({param_id})")
        return t.value, bool(a.value), bool(r.value), mn.value, mx.value, df.value

    def get(self, param_id):
        v = ctypes.c_double()
        self._check(self._dll.GetParam(param_id, ctypes.byref(v)), f"GetParam({param_id})")
        return v.value

    def set(self, param_id, value, apply=True):
        """Set a parameter after checking it is available, writable and in range;
        ``apply`` sends it to the device (SetupPosition + StartPosition)."""
        ptype, available, read_only, mn, mx, _ = self.param_info(param_id)
        if not available:
            raise PMT2100Error(f"PMT2100 parameter {param_id} is not available on this device")
        if read_only:
            raise PMT2100Error(f"PMT2100 parameter {param_id} is read only")
        if mn < mx and not mn <= value <= mx:
            raise PMT2100Error(f"PMT2100 parameter {param_id}: {value} outside {mn} .. {mx}")
        if ptype == TYPE_LONG:
            value = float(int(round(value)))
        self._check(self._dll.SetParam(param_id, float(value)), f"SetParam({param_id}, {value})")
        if apply:
            self._apply()

    def _apply(self, timeout_s=5.0):
        """Send the parameters set so far to the device (sequence of PMT2100Test.cpp)."""
        self._check(self._dll.PreflightPosition(), "PreflightPosition")
        self._check(self._dll.SetupPosition(), "SetupPosition")
        self._check(self._dll.StartPosition(), "StartPosition")
        status = ctypes.c_long(STATUS_BUSY)
        t_end = time.monotonic() + timeout_s
        while True:
            self._check(self._dll.StatusPosition(ctypes.byref(status)), "StatusPosition")
            if status.value != STATUS_BUSY:
                break
            if time.monotonic() > t_end:
                raise PMT2100Error("PMT2100 did not become ready after applying settings")
            time.sleep(0.005)
        self._check(self._dll.PostflightPosition(), "PostflightPosition")
        if status.value == STATUS_ERROR:
            raise PMT2100Error(f"PMT2100 error while applying settings: {self._last_error()}")

    # ------------------------------------------------------------------ PMT controls
    def set_gain(self, percent):
        """PMT gain in percent of its range (checked against the device's limits)."""
        self.set(_GAIN[self.channel], float(percent))
        self.logg.info(f"PMT2100 PMT {self.channel}: gain {percent:.1f} %")

    def get_gain(self):
        return self.get(_GAIN[self.channel])

    def get_gain_volts(self):
        """Control voltage currently applied for the gain (read only)."""
        return self.get(_GAIN_VOLTS[self.channel])

    def enable(self, on=True):
        """High voltage on / off."""
        self.set(_ENABLE[self.channel], 1.0 if on else 0.0)
        self.logg.info(f"PMT2100 PMT {self.channel}: {'enabled' if on else 'disabled'}")

    def is_enabled(self):
        return bool(round(self.get(_ENABLE[self.channel])))

    def set_bandwidth(self, hz):
        """Amplifier low-pass bandwidth: 80e6, 2.5e6 or 250e3 Hz."""
        if not any(abs(hz - b) <= 1e-6 * b for b in BANDWIDTHS_HZ):
            raise PMT2100Error(f"PMT2100 bandwidth must be one of {BANDWIDTHS_HZ} Hz, got {hz}")
        self.set(_BANDWIDTH[self.channel], float(hz))
        self.logg.info(f"PMT2100 PMT {self.channel}: bandwidth {hz:g} Hz")

    def get_bandwidth(self):
        """Bandwidth currently in use (Hz)."""
        return self.get(_BANDWIDTH_NOW[self.channel])

    def set_offset(self, volts):
        self.set(_OFFSET[self.channel], float(volts))
        self.logg.info(f"PMT2100 PMT {self.channel}: output offset {volts:g} V")

    def get_offset(self):
        """Output offset currently in use (V)."""
        return self.get(_OFFSET_NOW[self.channel])

    def has_trip(self):
        """Whether the PMT reports an overload trip status (the PMT1000 series has no trip circuit)."""
        try:
            return self.param_info(_SAFETY[self.channel])[1]
        except PMT2100Error:
            return False

    def is_tripped(self):
        """True when the PMT's overload protection has tripped; None when the PMT has no
        trip circuit (PMT1000 series)."""
        if not self.has_trip():
            return None
        tripped = bool(round(self.get(_SAFETY[self.channel])))
        if tripped:
            self.logg.error(f"PMT2100 PMT {self.channel}: overload protection tripped")
        return tripped

    def reset_trip(self, gain_percent=None):
        """Re-arm after an overload trip: high voltage off, gain lowered (to
        ``gain_percent``, default 0), then on again. Remove the excess light first."""
        self.enable(False)
        self.set_gain(0.0 if gain_percent is None else gain_percent)
        self.enable(True)
        return not self.is_tripped()

    def connected_mask(self):
        """Bit mask of the PMTs connected to the device (DEVICE_BITS), or None if unsupported."""
        try:
            return int(self.get(PARAM_CONNECTED_PMTS))
        except PMT2100Error:
            return None

    def serial_number(self):
        """Serial number: the SDK returns it as a number whose hex digits are ASCII codes."""
        try:
            raw = int(self.get(_SERIAL[self.channel]))
        except PMT2100Error:
            return ""
        if raw <= 0:
            return ""
        h = format(raw, "x")
        h = "0" * (len(h) % 2) + h
        try:
            return bytes.fromhex(h).decode("ascii", errors="replace").strip("\x00 ")
        except ValueError:
            return str(raw)

    def status(self):
        """Dictionary of the PMT's current settings and state (None for what it does not report)."""
        out = {"channel": self.channel}
        for key, read in (("enabled", self.is_enabled), ("gain_percent", self.get_gain),
                          ("gain_volts", self.get_gain_volts), ("bandwidth_hz", self.get_bandwidth),
                          ("offset_volts", self.get_offset), ("tripped", self.is_tripped),
                          ("serial", self.serial_number)):
            try:
                out[key] = read()
            except PMT2100Error:
                out[key] = None
        return out
