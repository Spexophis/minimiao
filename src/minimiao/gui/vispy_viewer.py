# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
High-throughput uint16 image viewers: grayscale, and two-camera (gray or green/red overlay).

Rendering is built directly on vispy's scene graph -- the same GPU
rendering core (SceneCanvas, PanZoomCamera, the Image visual with its
clim/gamma color transform) that napari uses under its own layer system.
"""

import numpy as np
import vispy

vispy.use(app="pyqt6")

from vispy import scene
from vispy.color import Colormap
from PyQt6.QtCore import QSize, pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


class VispyViewer(QWidget):
    """
    Call .set_frame(frame_u16) from the GUI thread (or via Qt signal with QueuedConnection).
    """
    frameConsumed = pyqtSignal(object)   # token
    frameDiscarded = pyqtSignal(object)  # token when replaced before upload
    mousePixelChanged = pyqtSignal(int, int, int)  # x, y, value (uint16), -1 if invalid

    def __init__(self, parent=None):
        super().__init__(parent)

        self._display_frame = None
        self._display_token = None
        self._img_w = 0
        self._img_h = 0

        self.black_u16 = 0
        self.white_u16 = 65535
        self.gamma = 1.0

        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor="black")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.PanZoomCamera(aspect=1)
        self.view.camera.flip = (False, True, False)  # row 0 at top, like a numpy image

        self._image = scene.visuals.Image(
            np.zeros((1, 1), dtype=np.uint16),
            parent=self.view.scene,
            cmap="grays",
            clim=(0, 65535),
            interpolation="linear",
            texture_format="auto",
        )
        self.view.camera.rect = (0, 0, 1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas.native)
        self.setLayout(layout)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.canvas.events.mouse_move.connect(self._on_mouse_move)

    def sizeHint(self) -> QSize:
        return QSize(700, 700)

    def minimumSizeHint(self) -> QSize:
        return QSize(300, 300)

    def _on_mouse_move(self, event):
        if self._img_w <= 0 or self._img_h <= 0:
            self.mousePixelChanged.emit(-1, -1, -1)
            return

        x, y = self._image.get_transform("canvas", "visual").map(event.pos)[:2]
        ix, iy = int(np.floor(x)), int(np.floor(y))

        if ix < 0 or ix >= self._img_w or iy < 0 or iy >= self._img_h or self._display_frame is None:
            self.mousePixelChanged.emit(-1, -1, -1)
            return

        val = int(self._display_frame[iy, ix])
        self.mousePixelChanged.emit(ix, iy, val)

    def set_levels(self, black_u16: int, white_u16: int, gamma: float = 1.0):
        self.black_u16 = int(np.clip(black_u16, 0, 65535))
        self.white_u16 = int(np.clip(white_u16, 0, 65535))
        if self.white_u16 <= self.black_u16:
            self.white_u16 = min(65535, self.black_u16 + 1)
        self.gamma = float(max(gamma, 1e-6))

        self._image.clim = (self.black_u16, self.white_u16)
        # vispy applies pow(v, gamma); invert so gamma > 1 brightens, matching the old shader.
        self._image.gamma = 1.0 / self.gamma
        self.canvas.update()

    def fit_to_window(self):
        if self._img_w > 0 and self._img_h > 0:
            self.view.camera.rect = (0, 0, self._img_w, self._img_h)

    def auto_levels(self):
        black = self._display_frame.min()
        white = self._display_frame.max()
        self.set_levels(black, white)
        return black, white

    def set_frame(self, frame_u16: np.ndarray, token=None):
        frame = np.ascontiguousarray(frame_u16)
        h, w = frame.shape

        # vispy copies the array into its own buffer synchronously (copy=True),
        # so the caller's buffer is safe to reuse the moment this call returns.
        self._image.set_data(frame, copy=True)

        if (w, h) != (self._img_w, self._img_h):
            self._img_w, self._img_h = w, h
            self.view.camera.rect = (0, 0, w, h)

        self._display_frame = frame
        self._display_token = token
        self.canvas.update()

        if token is not None:
            self.frameConsumed.emit(token)


class TwoColorViewer(QWidget):
    """
    Two camera images in one view. display("green") / display("red") shows that camera in gray scale,
    display("both") adds the two up in green and red on the GPU, each with its own levels. The images share the
    top-left corner; they may differ in size. Call everything from the GUI thread.
    """
    CHANNELS = {"green": (0., 1., 0.), "red": (1., 0., 0.)}
    mousePixelChanged = pyqtSignal(int, int, object)  # x, y, {channel: value}; -1, -1, {} if invalid

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor="black")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.PanZoomCamera(aspect=1)
        self.view.camera.flip = (False, True, False)  # row 0 at top, like a numpy image

        self._color_maps = {ch: Colormap([(0., 0., 0.), rgb]) for ch, rgb in self.CHANNELS.items()}
        self._images = {}
        for ch in self.CHANNELS:
            img = scene.visuals.Image(np.zeros((1, 1), dtype=np.uint16), parent=self.view.scene, cmap="grays",
                                      clim=(0, 65535), interpolation="linear", texture_format="auto")
            img.set_gl_state(depth_test=False, cull_face=False, blend=True, blend_func=("one", "one"))
            self._images[ch] = img
        self._frames = {ch: None for ch in self.CHANNELS}
        self._shapes = {ch: None for ch in self.CHANNELS}  # kept over clear(), so a restart keeps the zoom
        self.mode = "green"
        self.display("green")
        self.view.camera.rect = (0, 0, 1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas.native)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.canvas.events.mouse_move.connect(self._on_mouse_move)

    def sizeHint(self) -> QSize:
        return QSize(700, 700)

    def minimumSizeHint(self) -> QSize:
        return QSize(300, 300)

    def displayed_channels(self):
        return list(self.CHANNELS) if self.mode == "both" else [self.mode]

    def displayed_frames(self):
        """{channel: frame} of the displayed channels that have an image."""
        return {ch: self._frames[ch] for ch in self.displayed_channels() if self._frames[ch] is not None}

    def display(self, mode: str):
        """mode: "green", "red" (that camera in gray) or "both" (overlay in color)."""
        self.mode = mode
        for ch, img in self._images.items():
            img.cmap = self._color_maps[ch] if mode == "both" else "grays"
        self._update_visibility()

    def _update_visibility(self):
        shown = self.displayed_frames()
        for ch, img in self._images.items():
            img.visible = ch in shown
        self.canvas.update()

    def clear(self, channel: str):
        self._frames[channel] = None
        self._update_visibility()

    def set_frame(self, channel: str, frame_u16: np.ndarray):
        frame = np.ascontiguousarray(frame_u16)
        # vispy copies the array synchronously (copy=True), the caller may reuse its buffer afterwards
        self._images[channel].set_data(frame, copy=True)
        first = self._frames[channel] is None
        self._frames[channel] = frame
        if first:
            self._update_visibility()
        if frame.shape != self._shapes[channel]:
            self._shapes[channel] = frame.shape
            self.fit_to_window()
        self.canvas.update()

    def set_levels(self, channel: str, black_u16: int, white_u16: int):
        black = int(np.clip(black_u16, 0, 65534))
        white = int(np.clip(white_u16, black + 1, 65535))
        self._images[channel].clim = (black, white)
        self.canvas.update()

    def auto_levels(self):
        """Min / max levels for every displayed channel; returns {channel: (black, white)}."""
        levels = {ch: (int(f.min()), int(f.max())) for ch, f in self.displayed_frames().items()}
        for ch, (black, white) in levels.items():
            self.set_levels(ch, black, white)
        return levels

    def fit_to_window(self):
        shapes = [f.shape for f in self.displayed_frames().values()]
        if shapes:
            self.view.camera.rect = (0, 0, max(s[1] for s in shapes), max(s[0] for s in shapes))

    def _on_mouse_move(self, event):
        x, y = self._images["green"].get_transform("canvas", "visual").map(event.pos)[:2]
        ix, iy = int(np.floor(x)), int(np.floor(y))
        values = {ch: int(f[iy, ix]) for ch, f in self.displayed_frames().items()
                  if 0 <= iy < f.shape[0] and 0 <= ix < f.shape[1]}
        if values:
            self.mousePixelChanged.emit(ix, iy, values)
        else:
            self.mousePixelChanged.emit(-1, -1, {})
