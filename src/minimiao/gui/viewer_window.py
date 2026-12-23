# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


from functools import partial

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QMutex, QMutexLocker, pyqtSlot, pyqtSignal, Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QSplitter, QHBoxLayout, QStackedWidget

try:
    from . import custom_widgets as cw
except ImportError as e:
    from minimiao.gui import custom_widgets as cw

try:
    from . import vispy_viewer
except ImportError as e:
    from minimiao.gui import vispy_viewer


class FramePool(QObject):
    def __init__(self, shape=(2048, 2048), dtype=np.uint16, n_buffers=4):
        super().__init__()
        self.shape = tuple(shape)
        self._buffers = [np.empty(shape, dtype=dtype) for _ in range(n_buffers)]
        self._free = list(range(n_buffers))
        self._in_use = set()
        self._m = QMutex()

    def acquire(self):
        """Reserve a buffer index for writing. Returns idx or None if none free."""
        with QMutexLocker(self._m):
            if not self._free:
                return None
            idx = self._free.pop()
            self._in_use.add(idx)
            return idx

    def buffer(self, idx: int) -> np.ndarray:
        return self._buffers[idx]

    @pyqtSlot(object)
    def release(self, token):
        """Return a buffer to the free list after viewer consumed/discarded it."""
        idx = int(token)
        with QMutexLocker(self._m):
            if idx in self._in_use:
                self._in_use.remove(idx)
                self._free.append(idx)


# display selector entry -> TwoColorViewer mode
DISPLAY_MODES = {"Revealer (Gray)": "green",
                 "Hamamatsu (Gray)": "red",
                 "Both (Green / Red)": "both"}


class LiveViewer(QWidget):
    frame_ready_signal = pyqtSignal(str, object, int)  # channel, FramePool, buffer index

    def __init__(self, config, logg, parent=None):
        super().__init__(parent)
        self.config = config
        self.logg = logg
        pg.setConfigOptions(useOpenGL=True, antialias=False)
        self._setup_ui()
        self._overlay_n = 0
        self.pools = {}  # channel -> FramePool of the running cameras, see switch_camera()
        self.fft_mode = False
        self.fft_worker = None
        self.dpc_worker = None
        self.view_stack.setCurrentIndex(0)
        self._setup_signal_connections()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Vertical)

        image_widget = QWidget()
        image_layout = self._create_image_widgets()
        image_widget.setLayout(image_layout)
        splitter.addWidget(image_widget)

        plot_widget = QWidget()
        plot_layout = self._create_plot_widgets()
        plot_widget.setLayout(plot_layout)
        splitter.addWidget(plot_widget)

        layout.addWidget(splitter)
        self.setLayout(layout)

    def _setup_signal_connections(self):
        for ch in self.contrast_rows:
            self.QSlider_black[ch].valueChanged.connect(self.QSpinBox_black[ch].setValue)
            self.QSlider_white[ch].valueChanged.connect(self.QSpinBox_white[ch].setValue)
        self.QPushButton_fit_view.clicked.connect(self.fit_view)
        self.QPushButton_contrast_auto.clicked.connect(self.auto_contrast)
        self.QPushButton_contrast_manual.clicked.connect(self.manual_contrast)
        self.image_viewer.mousePixelChanged.connect(self.on_mouse)
        self.frame_ready_signal.connect(self.on_frame_ready, Qt.ConnectionType.QueuedConnection)
        self.QComboBox_viewer_selection.currentIndexChanged.connect(self.switch_viewer)
        self.QComboBox_display_mode.currentTextChanged.connect(self.switch_display)
        self.switch_display(self.QComboBox_display_mode.currentText())

    def _create_image_widgets(self):
        layout_view = QVBoxLayout()
        layout_view.setContentsMargins(4, 4, 4, 4)

        self.image_viewer = vispy_viewer.TwoColorViewer()

        self.fft_viewer = vispy_viewer.VispyViewer()

        self.dpc_viewer = vispy_viewer.VispyViewer()

        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.image_viewer)  # index 0
        self.view_stack.addWidget(self.fft_viewer)  # index 1
        self.view_stack.addWidget(self.dpc_viewer)  # index 1

        controls = QWidget()
        row = QHBoxLayout(controls)
        self.QComboBox_viewer_selection = cw.ComboBoxWidget(list_items=["Image", "FFT", "DPC"])
        self.QComboBox_display_mode = cw.ComboBoxWidget(list_items=list(DISPLAY_MODES), maxlen=160)
        self.QPushButton_fit_view = cw.PushButtonWidget("Fit to Window")
        self.QPushButton_contrast_manual = cw.PushButtonWidget("Set")
        self.QPushButton_contrast_auto = cw.PushButtonWidget("Auto Set")
        row.addWidget(self.QComboBox_viewer_selection)
        row.addWidget(self.QComboBox_display_mode)
        row.addStretch(1)
        row.addWidget(self.QPushButton_fit_view)
        row.addWidget(self.QPushButton_contrast_manual)
        row.addWidget(self.QPushButton_contrast_auto)

        # one contrast row per camera, shown while that camera is displayed
        self.QSlider_black, self.QSpinBox_black = {}, {}
        self.QSlider_white, self.QSpinBox_white = {}, {}
        self.contrast_rows = {}
        for ch, name in (("green", "Revealer"), ("red", "Hamamatsu")):
            self.QSlider_black[ch] = cw.SliderWidget(0, 65535, 0)
            self.QSpinBox_black[ch] = cw.SpinBoxWidget(0, 65535, 1, 0)
            self.QSlider_white[ch] = cw.SliderWidget(0, 65535, 65535)
            self.QSpinBox_white[ch] = cw.SpinBoxWidget(0, 65535, 1, 65535)
            self.contrast_rows[ch] = QWidget()
            contrast = QHBoxLayout(self.contrast_rows[ch])
            contrast.addWidget(cw.LabelWidget(name))
            contrast.addWidget(cw.LabelWidget("Min"))
            contrast.addWidget(self.QSlider_black[ch])
            contrast.addWidget(self.QSpinBox_black[ch])
            contrast.addWidget(cw.LabelWidget("Max"))
            contrast.addWidget(self.QSlider_white[ch])
            contrast.addWidget(self.QSpinBox_white[ch])

        self.QLabel_cursor = cw.LabelWidget("x:-  y:-  v:-")

        layout_view.addWidget(controls)
        for contrast_row in self.contrast_rows.values():
            layout_view.addWidget(contrast_row)
        layout_view.addWidget(self.view_stack, stretch=1)
        layout_view.addWidget(self.QLabel_cursor)
        return layout_view

    def _create_plot_widgets(self):
        layout_plot = QHBoxLayout()

        self.graph_plot = pg.PlotWidget()
        self.graph_plot.setAspectLocked(True)
        self.graph_plot.getPlotItem().hideAxis("left")
        self.graph_plot.getPlotItem().hideAxis("bottom")

        self.graph_img_item = pg.ImageItem(axisOrder="row-major")  # numpy (H,W)
        self.graph_plot.addItem(self.graph_img_item)
        self.graph_plot.invertY(True)

        self.data_plot = pg.PlotWidget()
        self.data_plot.showGrid(x=True, y=True)

        self.data_curve = self.data_plot.plot()

        self.data_curve.setDownsampling(auto=True, method="peak")
        self.data_curve.setSkipFiniteCheck(True)

        pi = self.data_plot.getPlotItem()
        pi.setClipToView(True)
        pi.enableAutoRange(x=False)

        layout_plot.addWidget(self.graph_plot, stretch=1)
        layout_plot.addWidget(self.data_plot, stretch=1)
        return layout_plot

    def on_mouse(self, ix, iy, values):
        if ix < 0:
            self.QLabel_cursor.setText("x:-  y:-  v:-")
        else:
            if len(values) == 1:
                txt = f"v:{next(iter(values.values()))}"
            else:
                txt = "  ".join(f"{ch}:{val}" for ch, val in values.items())
            self.QLabel_cursor.setText(f"x:{ix}  y:{iy}  {txt}")

    def switch_camera(self, shapes: dict):
        """shapes: {channel: (h, w)} of the cameras about to run."""
        self.pools = {ch: FramePool(shape=shape, dtype=np.uint16, n_buffers=4) for ch, shape in shapes.items()}
        for ch in self.image_viewer.CHANNELS:
            if ch not in shapes:
                self.image_viewer.clear(ch)  # no old image next to the live one
        self.show_single_camera(list(shapes))

    def show_single_camera(self, channels):
        """With one camera, display that one; with two the display choice stays as it is."""
        if len(channels) == 1:
            self.QComboBox_display_mode.setCurrentText(
                next(name for name, mode in DISPLAY_MODES.items() if mode == channels[0]))

    @pyqtSlot(str)
    def switch_display(self, name: str):
        self.image_viewer.display(DISPLAY_MODES[name])
        for ch, contrast_row in self.contrast_rows.items():
            contrast_row.setVisible(ch in self.image_viewer.displayed_channels())

    def displayed_frames(self):
        """[(frame, plot color)] of the displayed cameras; the color is None for a single (gray) one."""
        frames = self.image_viewer.displayed_frames()
        if self.image_viewer.mode != "both":
            return [(frame, None) for frame in frames.values()]
        return [(frame, tuple(int(255 * c) for c in self.image_viewer.CHANNELS[ch])) for ch, frame in frames.items()]

    @pyqtSlot(int)
    def switch_viewer(self, ind: int):
        self.view_stack.setCurrentIndex(ind)

    def camera_callback(self, channel: str):
        """Frame callback for the camera of this channel (CameraDataList.on_update)."""
        return partial(self.on_camera_update_from_thread, channel)

    def on_camera_update_from_thread(self, channel: str, frame: np.ndarray):
        """Runs in camera thread. Do NOT touch Qt widgets here."""
        pool = self.pools.get(channel)
        if frame is None or pool is None:
            return

        # normalize shape/dtype
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        if frame.dtype != np.uint16:
            frame = frame.astype(np.uint16, copy=False)

        if frame.shape != pool.shape:
            return  # an unexpected frame size must not stop the camera thread, which also saves the data

        idx = pool.acquire()
        if idx is None:
            return  # drop if GUI behind

        dst = pool.buffer(idx)
        np.copyto(dst, frame, casting="no")

        # send only the buffer index to the GUI thread
        self.frame_ready_signal.emit(channel, pool, idx)

    @pyqtSlot()
    def fit_view(self):
        self.view_stack.currentWidget().fit_to_window()

    @pyqtSlot()
    def manual_contrast(self):
        for ch in self.image_viewer.displayed_channels():
            self.image_viewer.set_levels(ch, self.QSpinBox_black[ch].value(), self.QSpinBox_white[ch].value())

    @pyqtSlot()
    def auto_contrast(self):
        for ch, (b, w) in self.image_viewer.auto_levels().items():
            self.QSlider_black[ch].setValue(b)
            self.QSlider_white[ch].setValue(w)

    def fft_channel(self):
        """The FFT shows one camera: the displayed one, or the first running one if both are displayed."""
        shown = [ch for ch in self.image_viewer.displayed_channels() if ch in self.pools]
        return (shown or list(self.pools) or [None])[0]

    @pyqtSlot(str, object, int)
    def on_frame_ready(self, channel: str, pool: FramePool, idx: int):
        try:
            if pool is not self.pools.get(channel):
                return  # still queued from the previous run
            frame = pool.buffer(idx)
            self.image_viewer.set_frame(channel, frame)
            if self.fft_mode and channel == self.fft_channel():
                self.fft_worker.push_frame(frame)
        finally:
            pool.release(idx)  # set_frame and push_frame have copied it

    def on_fft_frame(self, frame_u16):
        self.fft_viewer.set_frame(frame_u16)

    def on_dpc_frame(self, frame_u16):
        self.dpc_viewer.set_frame(frame_u16)

    def plot_trace(self, y, x=None, overlay=False, color=None):
        y = np.asarray(y)
        if y.size == 0:
            return
        if not overlay:
            self.data_plot.clear()
            self._overlay_n = 0
        if x is None:
            x = np.arange(y.size)
        self.data_plot.enableAutoRange(x=True)
        if color is None:
            color = pg.intColor(self._overlay_n, hues=12)  # 12 distinct-ish hues, repeats after 12
        pen = pg.mkPen(color=color, width=1.)
        self._overlay_n += 1
        self.data_plot.plot(x, y, pen=pen)
