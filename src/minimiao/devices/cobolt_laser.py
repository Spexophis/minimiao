# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import re

import pycobolt

from minimiao import logger


class CoboltLaser:

    def __init__(self, logg=None, config=None):
        self.logg = logg or logger.setup_logging()
        self.config = config or self.load_configs()
        laser_dict = {}
        self._types = {}
        self._dpl_currents = {}  # DPL modulation currents (mA) from the config: name -> (high, low)
        for las, inf in self.config["Light Sources"]["Lasers"]["Cobolt"].items():
            laser_dict[las] = inf["Serial"]
            self._types[las] = str(inf.get("Type", "")).upper()  # optional: "MLD" / "DPL"
            self._dpl_currents[las] = (self._mA(inf.get("Modulation High Current")),
                                       self._mA(inf.get("Modulation Low Current")))
        self._dpl_logged = set()
        self.lasers, self._h = self._initiate_lasers(laser_dict)

    @staticmethod
    def _mA(value):
        return None if value is None or value == "" else float(value)

    def _log_dpl_modulation(self, name, when):
        """Modulation settings of a 06-DPL laser, as the laser reports them."""
        laser = self.lasers[name]
        try:
            analog, digital = laser.get_modulation_state()
            high, low = laser.get_modulation_current()
            self.logg.info(f"{name} DPL modulation ({when}): digital {digital}, analog {analog}, "
                           f"high current {high} mA, low current {low} mA")
        except Exception as e:
            self.logg.error(f"{name} DPL modulation settings not read: {e}")

    # 06-DPL model numbers (pycobolt's own classification)
    _DPL_MODEL = re.compile(r"-06-(5|9).*-(\d{3})(|-C)$")

    def _is_dpl(self, name, laser):
        """06-DPL laser: from the config ("Type": "DPL") or its model number."""
        if self._types.get(name) in ("DPL", "MLD"):
            return self._types[name] == "DPL"
        return bool(self._DPL_MODEL.search(str(getattr(laser, "modelnumber", "") or "")))

    def _initiate_lasers(self, laser_dict):
        lasers = {}
        for laser, ids in laser_dict.items():
            try:
                lasers[laser] = pycobolt.Cobolt06MLD(serialnumber=ids)
                if self._is_dpl(laser, lasers[laser]):
                    lasers[laser].__class__ = pycobolt.Cobolt06DPL  # its own modulation commands
                lasers[laser].send_cmd('@cobas 0')
                self.logg.info(f"{laser} Laser Connected ({type(lasers[laser]).__name__}, "
                               f"model {getattr(lasers[laser], 'modelnumber', '?')})")
            except Exception as e:
                self.logg.error(f"Laser Error: {e}")
        _h = {key: True for key in lasers.keys()}
        self.lasers = lasers
        for name, las in lasers.items():
            if isinstance(las, pycobolt.Cobolt06DPL):
                self._log_dpl_modulation(name, "as found")
        return lasers, _h

    def close(self):
        self.laser_off("all")
        for key, _l in self._h.items():
            if _l:
                self.lasers[key].disconnect()
                del self.lasers[key]

    @staticmethod
    def load_configs():
        import json
        config_file = input("Enter configuration file directory: ")
        with open(config_file, 'r') as f:
            cfg = json.load(f)
        return cfg

    def laser_off(self, laser):
        if laser == "all":
            for key, _l in self.lasers.items():
                _l.send_cmd('l0')
        else:
            for ind, ln in enumerate(laser):
                if self._h.get(ln, False):
                    self.lasers[ln].send_cmd('l0')

    def laser_on(self, laser):
        if laser == "all":
            for key, _l in self.lasers.items():
                _l.send_cmd('l1')
        else:
            for ind, ln in enumerate(laser):
                if self._h.get(ln, False):
                    self.lasers[ln].send_cmd('l1')

    def set_constant_power(self, laser, power):
        for ind, ln in enumerate(laser):
            if self._h.get(ln, False):
                self.lasers[ln].constant_power(power[ind])

    def set_constant_current(self, laser, current):
        for ind, ln in enumerate(laser):
            if self._h.get(ln, False):
                self.lasers[ln].constant_current(current[ind])

    def set_modulation_mode(self, laser, pw):
        """Digital modulation. 06-MLD: at modulation power ``pw`` (mW). 06-DPL:
        digital current modulation (up to 50 kHz, < 6 us edges) between the
        config "Modulation High Current" / "Modulation Low Current" (mA; when
        not given, those stored in the laser), analog modulation off; ``pw``
        is not sent (a DPL modulation level is a current, not a power)."""
        for ind, ln in enumerate(laser):
            if self._h.get(ln, False):
                las = self.lasers[ln]
                if isinstance(las, pycobolt.Cobolt06DPL):
                    # digital current modulation between the high and the low current;
                    # a low current below the lasing threshold keeps the laser dark
                    # while the TTL is low (light leaks if it is above threshold)
                    high, low = self._dpl_currents.get(ln, (None, None))
                    las.modulation_mode(high)  # None: keep the high current stored in the laser
                    if low is not None:
                        las.set_modulation_current_low(low)
                    las.digital_modulation(enable=1)
                    las.analog_modulation(enable=0)  # an enabled analog input can let light out
                    if ln not in self._dpl_logged:
                        self._dpl_logged.add(ln)
                        self._log_dpl_modulation(ln, "set")
                else:
                    las.modulation_mode(pw[ind])
                    las.digital_modulation(enable=1)
