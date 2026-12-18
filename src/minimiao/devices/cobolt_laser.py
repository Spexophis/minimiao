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
        for las, inf in self.config["Light Sources"]["Lasers"]["Cobolt"].items():
            laser_dict[las] = inf["Serial"]
            self._types[las] = str(inf.get("Type", "")).upper()  # optional: "MLD" / "DPL"
        self.lasers, self._h = self._initiate_lasers(laser_dict)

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
        its modulation level is a current (mA), not a power, so it keeps the
        high current stored in the laser (``pw`` is not sent)."""
        for ind, ln in enumerate(laser):
            if self._h.get(ln, False):
                if isinstance(self.lasers[ln], pycobolt.Cobolt06DPL):
                    self.lasers[ln].modulation_mode()
                else:
                    self.lasers[ln].modulation_mode(pw[ind])
                self.lasers[ln].digital_modulation(enable=1)
