# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import itertools
import threading
import traceback
from collections import deque

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot


class PhotonCountThread(threading.Thread):
    """Reads one photon counter every ``interval`` s (the DAQ buffers in between)."""

    def __init__(self, daq, ind, interval=0.001):
        threading.Thread.__init__(self)
        self.daq = daq
        self.ind = ind
        self.interval = interval
        self.started = False
        self.running = False
        self.paused = False
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def run(self):
        self.started = True
        self.running = True
        while self.running:
            with self.condition:

                while self.paused and self.running:
                    self.condition.wait()

                if not self.running:
                    break

                self.condition.wait(timeout=self.interval)

                if not self.running:
                    break

                if not self.paused and self.running:
                    self.daq.get_photon_counts(self.ind)

    def pause(self):
        with self.condition:
            self.paused = True

    def resume(self):
        with self.condition:
            self.paused = False
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.running = False
            self.paused = False
            self.condition.notify()
        self.join()

    def trigger(self):
        """Manually trigger an immediate count"""
        with self.condition:
            self.condition.notify()


class PhotonCountList:

    def __init__(self, n, max_length):
        self.data_lists = [deque(maxlen=max_length) for _ in range(n)]
        for data_list in self.data_lists:
            data_list.extend([0])
        self.count_lists = [deque(maxlen=max_length) for _ in range(n)]
        self.ind_lists = [deque(maxlen=max_length) for _ in range(n)]
        # Trace position j holds the counter latch at sample clock edge j minus the
        # previous latch, i.e. the photons of trigger sample j-1 (the analog PMT
        # value at edge j is stored at position j as well). The gate mask is
        # shifted by one sample to match (ImgRecon.point_scan_gate_mask).
        self.count_starts = [0 for _ in range(n)]
        self.count_ends = [0 for _ in range(n)]
        self.count_lens = [max_length for _ in range(n)]
        self.received = [0 for _ in range(n)]  # samples added since the last new_run
        self.callback = None
        self.request = None
        self.lock = threading.Lock()

    def add_element(self, elements: list, num: int, ind: int):
        with self.lock:
            d = np.asarray(elements, dtype=np.int64)
            self.received[ind] += int(num)
            self.count_starts[ind] = self.count_ends[ind] % self.count_lens[ind]
            self.count_ends[ind] = (self.count_ends[ind] + num) % self.count_lens[ind]
            # counter values are cumulative; uint32 wrap-around is undone by the cast
            counts = np.diff(np.insert(d, 0, self.data_lists[ind][-1])).astype(np.uint32)
            self.count_lists[ind].extend(counts.tolist())
            self.data_lists[ind].extend(d.tolist())
            if self.count_starts[ind] < self.count_ends[ind]:
                indices = np.arange(self.count_starts[ind], self.count_ends[ind])
            else:
                indices = np.concatenate(
                    (np.arange(self.count_starts[ind], self.count_lens[ind]), np.arange(self.count_ends[ind])))
            self.ind_lists[ind].extend(indices.tolist())
            if self.callback is not None:
                self.callback(counts, indices, ind)

    def new_run(self):
        """Call before (re)starting the counter tasks: a restarted counter counts
        from 0 again and its first sample is trace position 0."""
        with self.lock:
            for ind in range(len(self.data_lists)):
                self.data_lists[ind].append(0)
                self.count_ends[ind] = 0
                self.received[ind] = 0

    def snapshot(self, ind, n):
        """Copy of the last ``n`` counts of counter ``ind`` (safe while it is being filled)."""
        with self.lock:
            dq = self.count_lists[ind]
            k = min(n, len(dq))
            return np.fromiter(itertools.islice(dq, len(dq) - k, None), dtype=np.int64, count=k)

    def get_last_element(self, ind):
        c = self.data_lists[ind][-1] if self.data_lists[ind][-1] else None
        return c

    def get_elements(self, ind):
        r = np.array(self.data_lists[ind]) if self.data_lists[ind] else None
        d = self.count_lists[ind] if self.count_lists[ind] else None
        return r, d

    def on_update(self, callback):
        self.callback = callback


class PMTThread(threading.Thread):

    def __init__(self, daq, interval=0.001):
        threading.Thread.__init__(self)
        self.daq = daq
        self.interval = interval
        self.started = False
        self.running = False
        self.paused = False
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def run(self):
        self.started = True
        self.running = True
        while self.running:
            with self.condition:

                while self.paused and self.running:
                    self.condition.wait()

                if not self.running:
                    break

                self.condition.wait(timeout=self.interval)

                if not self.running:
                    break

                if not self.paused and self.running:
                    self.daq.get_pmt_voltages()

    def pause(self):
        with self.condition:
            self.paused = True

    def resume(self):
        with self.condition:
            self.paused = False
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.running = False
            self.paused = False
            self.condition.notify()
        self.join()

    def trigger(self):
        """Manually trigger an immediate count"""
        with self.condition:
            self.condition.notify()


class PMTList:

    def __init__(self, max_length, slot=1):
        self.slot = slot
        self.data_list = deque(maxlen=max_length)
        self.ind_list = deque(maxlen=max_length)
        self.read_start = 0
        self.read_end = 0
        self.read_len = max_length
        self.callback = None
        self.request = None
        self.lock = threading.Lock()

    def add_element(self, elements: list, num: int):
        with self.lock:
            d = np.asarray(elements, dtype=np.float64)
            self.read_start = self.read_end % self.read_len
            self.read_end = (self.read_end + num) % self.read_len
            self.data_list.extend(elements)
            if self.read_start < self.read_end:
                indices = np.arange(self.read_start, self.read_end)
            else:
                indices = np.concatenate((np.arange(self.read_start, self.read_len), np.arange(self.read_end)))
            self.ind_list.extend(indices.tolist())
            if self.callback is not None:
                self.callback(d, indices, self.slot)

    def new_run(self):
        """Call before (re)starting the analog input: the next sample is trace position 0."""
        with self.lock:
            self.read_end = 0

    def snapshot(self, n):
        """Copy of the last ``n`` voltages (safe while it is being filled)."""
        with self.lock:
            dq = self.data_list
            k = min(n, len(dq))
            return np.fromiter(itertools.islice(dq, len(dq) - k, None), dtype=np.float64, count=k)

    def get_elements(self):
        return np.array(self.data_list) if self.data_list else None

    def on_update(self, callback):
        self.callback = callback


class PSLiveWorker(QThread):
    psr_ready = pyqtSignal(object, object)
    psr_new = pyqtSignal()

    def __init__(self, reco, counter_dat=None, analog_pmt_dat=None, fps=10, parent=None):
        super().__init__(parent)
        self.counter_dat = counter_dat
        self.analog_pmt_dat = analog_pmt_dat
        self.reco = reco
        self.period_ms = max(1, int(1000 / max(float(fps), 0.1)))
        self.trace_len = 2 ** 16  # samples per trace update (the viewer shows at most 2**16)
        self._running = True
        self._lock = threading.Lock()

    def stop(self):
        """Stop worker thread gracefully"""
        self._running = False

        if not self.wait(1000):
            self.terminate()
            self.wait(1000)

        self.clear_data()

    def set_sources(self, counter_dat=None, analog_pmt_dat=None):
        """Point the worker at new data buffers (e.g. next acquisition repetition)."""
        with self._lock:
            self.counter_dat = counter_dat
            self.analog_pmt_dat = analog_pmt_dat

    def clear_data(self):
        """Release references to large data objects"""
        with self._lock:
            self.counter_dat = None
            self.analog_pmt_dat = None
            self.reco = None

    def run(self):
        try:
            while self._running:
                self.msleep(self.period_ms)
                with self._lock:
                    if self.reco is None:
                        break
                    # copies: the DAQ threads keep filling the buffers meanwhile
                    img_copy = [img.copy() for img in self.reco.live_rec]  # [APD image, PMT image]
                    _empty = np.zeros(1)
                    cnt = self.counter_dat
                    apd = cnt.snapshot(0, self.trace_len) if cnt is not None else _empty
                    if self.analog_pmt_dat is not None:
                        pmt = self.analog_pmt_dat.snapshot(self.trace_len)
                    elif cnt is not None and len(cnt.count_lists) > 1:
                        pmt = cnt.snapshot(1, self.trace_len)
                    else:
                        pmt = _empty

                self.psr_ready.emit(img_copy, [apd, pmt])
                self.psr_new.emit()
        except Exception as e:
            import logging
            logging.error(f"PSLiveWorker error: {e}")
        finally:
            self.clear_data()


class TaskWorker(QThread):
    error = pyqtSignal(tuple)

    def __init__(self, task=None, n=1, parent=None):
        super().__init__(parent)
        self.task = task if task is not None else self._do_nothing
        self.n = n

    def run(self):
        try:
            for i in range(self.n):
                self.task()
        except Exception as e:
            self.error.emit((e, traceback.format_exc()))

    @pyqtSlot()
    def _do(self):
        self.task()

    @staticmethod
    def _do_nothing():
        pass
