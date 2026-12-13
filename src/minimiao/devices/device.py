# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

from minimiao import logger

try:
    from . import cobolt_laser
except ImportError:
    from minimiao.devices import cobolt_laser

try:
    from . import trigger_box
except ImportError:
    from minimiao.devices import trigger_box

try:
    from . import kinetix_camera_proxy
except ImportError:
    from minimiao.devices import kinetix_camera_proxy

try:
    from . import slm_proxy
except ImportError:
    from minimiao.devices import slm_proxy

try:
    from . import vialux_dmd
except ImportError:
    from minimiao.devices import vialux_dmd


class DeviceManager:

    def __init__(self, logg=None):

        self.logg = logg or logger.setup_logging()

        self.camera = None
        self.laser = None
        self.slm = None
        self.trg = None
        self.dmd = None

        try:
            self.camera = kinetix_camera_proxy.KinetixCameraProxy(logg=self.logg)
        except Exception as e:
            self.logg.error(f"Camera init failed: {e}")

        try:
            self.laser = cobolt_laser.CoboltLaser(logg=self.logg)
        except Exception as e:
            self.logg.error(f"Laser init failed: {e}")

        try:
            self.slm = slm_proxy.HamamatsuSLMProxy(logg=self.logg)
        except Exception as e:
            self.logg.error(f"SLM init failed: {e}")

        try:
            self.trg = trigger_box.TriggerBox(logg=self.logg)
        except Exception as e:
            self.logg.error(f"Trigger box init failed: {e}")

        try:
            self.dmd = vialux_dmd.DMD(dll_path=r"C:\Program Files\ALP-4.3\ALP-4.3 API\Samples\x64\alp4395.dll", logg=self.logg)
        except Exception as e:
            self.logg.error(f"DMD init failed: {e}")

        self.logg.info("Finish initiating devices")

    def close(self):

        if self.slm:
            try:
                self.slm.close()
            except Exception as e:
                self.logg.error(f"SLM close failed: {e}")

        if self.camera:
            try:
                self.camera.close()
            except Exception as e:
                self.logg.error(f"Camera close failed: {e}")

        if self.laser:
            try:
                self.laser.close()
            except Exception as e:
                self.logg.error(f"Laser close failed: {e}")

        if self.trg:
            try:
                self.trg.close()
            except Exception as e:
                self.logg.error(f"Trigger box close failed: {e}")

        if self.dmd:
            try:
                self.dmd.close()
            except Exception as e:
                self.logg.error(f"DMD close failed: {e}")


if __name__ == '__main__':
    device_manager = DeviceManager()
    device_manager.close()
