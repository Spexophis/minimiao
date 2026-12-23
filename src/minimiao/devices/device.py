# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import importlib

from minimiao import logger


def driver(name):
    """Import a device module on demand: a vendor SDK that is not installed only disables its own device."""
    return importlib.import_module(f"minimiao.devices.{name}")


class DeviceManager:
    def __init__(self, config=None, logg=None, path=None):
        self.config = config
        self.logg = logg or logger.setup_logging()
        self.data_folder = path
        # imaging cameras by emission channel; a camera that fails to load is left out
        self.cameras = {}
        try:
            self.cameras["green"] = driver("revealer_scmos").RevealerCamera(logg=self.logg, path=self.data_folder)
        except Exception as e:
            self.logg.error(f"Revealer sCMOS (green) not loaded: {e}")
        try:
            cam = driver("hamamatsu_scmos").HamamatsuCamera(logg=self.logg)
            if cam.dcam is None:  # HamamatsuCamera logs a failed open instead of raising
                raise RuntimeError("no DCAM camera opened")
            self.cameras["red"] = cam
        except Exception as e:
            self.logg.error(f"Hamamatsu sCMOS (red) not loaded: {e}")
        # the camera single-camera tasks (focus finding, AO, calibrations) use; set by the executor
        self.img_cam = next(iter(self.cameras.values()), None)
        try:
            self.dpc_cam = driver("thorlab_scmos").ThorCMOS(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.slm = driver("fdd_slm").QXGA(logg=self.logg, config=self.config)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.dfm = driver("phaseform_dpp").DPP(logg=self.logg, config=self.config, path=self.data_folder)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.laser = driver("cobolt_laser").CoboltLaser(logg=self.logg, config=self.config)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.daq = driver("ni_daq").NIDAQ(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.deck = driver("mcl_deck").MCLMicroDrive(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.piezo = driver("mcl_piezo").MCLNanoDrive(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        # try:
        #     self.retard = lcc25d_retarder.LCC25DRetarder(logg=self.logg)
        # except Exception as e:
        #     self.logg.error(f"{e}")
        try:
            self.led = driver("neopixel_ring").NeoPixel(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")
        self.logg.info("Finish initiating devices")
        try:
            self.gvs = driver("scannermax_galvo").GalvoWaveform(logg=self.logg)
        except Exception as e:
            self.logg.error(f"{e}")

    def close(self):
        for cam in self.cameras.values():
            try:
                cam.close()
            except Exception as e:
                self.logg.error(f"{e}")
        try:
            self.dpc_cam.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.laser.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.slm.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.dfm.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.daq.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.deck.close()
        except Exception as e:
            self.logg.error(f"{e}")
        try:
            self.piezo.close()
        except Exception as e:
            self.logg.error(f"{e}")
        # try:
        #     self.retard.close()
        # except Exception as e:
        #     self.logg.error(f"{e}")
        try:
            del self.gvs
        except Exception as e:
            self.logg.error(f"{e}")


if __name__ == '__main__':
    import json

    with open(r"C:\Users\ruizhe.lin\Documents\data\config_files\microscope_configurations_20240426.json", 'r') as f:
        cfg = json.load(f)
    devs = DeviceManager(config=cfg)
    devs.close()
