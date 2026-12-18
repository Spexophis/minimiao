# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

from minimiao import logger
from . import leica_dmi
from . import alpao_dm
from . import cobolt_laser
from . import ni_daq
from . import galvo_mirror
from . import thorlabs_pmt


class DeviceManager:
    def __init__(self, config=None, logg=None, path=None, cf=None):
        self.config = config
        self.logg = logg or logger.setup_logging()
        self.data_folder = path
        self.cf = cf
        try:
            self.dmi = leica_dmi.LeicaDMI(logg=self.logg, config=self.config)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.laser = cobolt_laser.CoboltLaser(logg=self.logg, config=self.config)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.daq = ni_daq.NIDAQ(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.dfm = alpao_dm.DeformableMirror(logg=self.logg, config=self.config, path=self.data_folder, cfn=self.cf)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.gvs = galvo_mirror.GalvoWaveform(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        self.pmt = None  # Thorlabs PMT1001 (PMT2100 SDK); optional
        try:
            self.pmt = thorlabs_pmt.ThorlabsPMT2100(logg=self.logg, config=self.config)
        except Exception as e:
            self.logg.error(f"PMT: {e}")
        self.logg.info("Finish initiating devices")

    def close(self):
        try:
            self.laser.close()  # the Cobolt lasers off
        except Exception as e:
            self.logg.error(f"{e}")
        try:  # the 561 nm laser off: no power, TTL low
            self.daq.set_laser_power(0.0)
            self.daq.set_digital_line(3, False)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.daq.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.dfm.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            if self.pmt is not None:
                self.pmt.close()  # gain 0, high voltage off
        except Exception as e:
            self.logg.error(f"{e}")
