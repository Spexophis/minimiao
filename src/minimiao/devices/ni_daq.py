# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.


import time
import warnings

import nidaqmx
import numpy as np
from nidaqmx.constants import Signal, Edge, AcquisitionType, LineGrouping, WAIT_INFINITELY, WriteRelativeTo, \
    DataTransferActiveTransferMode, READ_ALL_AVAILABLE
from nidaqmx.error_codes import DAQmxWarnings
from nidaqmx.stream_readers import AnalogSingleChannelReader, AnalogMultiChannelReader, CounterReader
from nidaqmx.system import System

from minimiao import run_threads, logger

warnings.filterwarnings("error", category=nidaqmx.DaqWarning)


class NIDAQ:

    def __init__(self, logg=None):
        self.logg = logg or logger.setup_logging()
        self.devices = self._initialize()
        self.tasks = {}
        self._active = {}
        self._running = {}
        self.tasks, self._active, self._running, = self._configure()
        self.counter_data = None  # [0] APD, [1] digital PMT
        self.analog_pmt_data = None
        self.acq_threads = []
        self.sample_rate = 200e3
        self.duty_cycle = float(0.5)
        self.mode = None
        self.analog_output_channels = ["Dev1/ao0", "Dev1/ao1", "Dev1/ao2"]
        self.analog_input_channels = ["Dev1/ai0", "Dev1/ai1", "Dev1/ai2"]
        self.analog_reader = None
        self.analog_data = None
        self.galvo_channels = ["Dev1/ao0", "Dev1/ao1"]
        self.piezo_channels = ["Dev1/ao2"]
        self.piezo_index = 2  # index of the piezo in analog_output_channels
        self.piezo_v = None  # last piezo command (V)
        self._ao_seq = None  # waveform and channels of the analog output task
        self._ao_channels = []
        self.digital_output_channels = ["Dev1/port0/line0", "Dev1/port0/line1", "Dev1/port0/line2", "Dev1/port0/line3",
                                        "Dev1/port0/line4"]
        self.apd_counter = ("/Dev1/ctr0", "/Dev1/PFI0")  # (counter, input terminal)
        self.pmt_counter = ("/Dev1/ctr1", "/Dev1/PFI3")
        # Sample clock of the counters: the analog output clock, routed inside the card. The same
        # clock through the PFI1 -> PFI2 cable can ring; an edge seen twice within ns overflows the
        # counter memory (-200141).
        self.counter_clock = "/Dev1/ao/SampleClock"
        self.pmt_analog_input = 0  # index into analog_input_channels
        self.pmt_thread = None
        self.counter_readers = []
        self._read_failed = {}  # ("counter", i) / ("pmt", 0) -> True after a DAQmx read error
        self._photon_counter_length = int(2 ** 16)

    def close(self):
        self.reset_daq()

    def _initialize(self):
        try:
            local_system = System.local()
            driver_version = local_system.driver_version
            self.logg.info("DAQmx {0}.{1}.{2}".format(driver_version.major_version, driver_version.minor_version,
                                                      driver_version.update_version))
            self.logg.info("DAQ card: %s", ", ".join(f"{d.name} {d.product_type}" for d in local_system.devices))
            return local_system.devices
        except Exception as e:
            self.logg.error(f"Error initializing NIDAQ: {e}")

    def _configure(self):
        try:
            tasks = {"analog_out": None, "digital_out": None, "analog_in": None, "photon_counters": []}
            _active = {key: False for key in tasks.keys()}
            _running = {key: False for key in tasks.keys()}
            return tasks, _active, _running
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def reset_daq(self):
        for device in self.devices:
            device.reset_device()
        self.digital_lines_low()  # a reset leaves the lines undriven

    def digital_lines_low(self) -> bool:
        """Drive every digital output line (laser TTLs, APD gate) low.

        The card holds each line at its last value when a task stops. A live
        scan is stopped anywhere in its frame, so a laser TTL can be left high
        and the laser, in digital modulation, keeps emitting. Returns False
        (and logs an error) if the lines could not be written; not possible
        while a scan's own digital output task exists."""
        try:
            with nidaqmx.Task() as task:
                for line in self.digital_output_channels:
                    task.do_channels.add_do_chan(line, line_grouping=LineGrouping.CHAN_PER_LINE)
                task.write([False] * len(self.digital_output_channels), auto_start=True)
            return True
        except Exception as e:
            self.logg.error("Digital lines not set low (a laser TTL may still be high): %s", e)
            return False

    @property
    def photon_counter_length(self) -> int:
        return self._photon_counter_length

    @photon_counter_length.setter
    def photon_counter_length(self, value: int) -> None:
        self._photon_counter_length = int(value)

    def set_galvo_position(self, pos, indices=None):
        if indices is None:
            indices = [0, 1]
        if len(pos) != len(indices):
            self.logg.error("WARNING: Length of pos and indices differ, skipping galvo position update.")
            return
        try:
            with nidaqmx.Task() as task:
                for ind in indices:
                    task.ao_channels.add_ao_voltage_chan(self.analog_output_channels[ind], min_val=-10., max_val=10.)
                task.write(pos)
                task.wait_until_done(WAIT_INFINITELY)
                task.stop()
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def get_galvo_position(self):
        indices = [0, 1]
        try:
            with nidaqmx.Task() as task:
                for ind in indices:
                    task.ai_channels.add_ai_voltage_chan(self.analog_input_channels[ind], min_val=-10.0, max_val=10.0)
                task.timing.cfg_samp_clk_timing(rate=self.sample_rate, sample_mode=AcquisitionType.FINITE,
                                                samps_per_chan=16, active_edge=Edge.RISING)
                pos = task.read(number_of_samples_per_channel=16)
            return [sum(p) / len(p) for p in pos]
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def set_piezo_position(self, pos, indices=None):
        if indices is None:
            indices = [2]
        if len(pos) != len(indices):
            self.logg.error("WARNING: Length of pos and indices differ, skipping piezo position update.")
            return
        if self._piezo_live(pos, indices):
            return
        try:
            with nidaqmx.Task() as task:
                for ind in indices:
                    task.ao_channels.add_ao_voltage_chan(self.analog_output_channels[ind], min_val=0., max_val=10.)
                task.write(pos)
                if self.piezo_index in indices:
                    self.piezo_v = float(pos[list(indices).index(self.piezo_index)])
                task.wait_until_done(WAIT_INFINITELY)
                task.stop()
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def piezo_movable(self) -> bool:
        """True if the piezo can be moved now: no scan running, or a live scan
        that carries the piezo in its analog output (see _piezo_live)."""
        return not self.busy() or (self._running.get("analog_out", False)
                                   and self.mode == AcquisitionType.CONTINUOUS
                                   and self.piezo_index in self._ao_channels)

    def _piezo_live(self, pos, indices):
        """While a live (continuous) scan runs, its analog output task owns the
        card's analog outputs, so the piezo cannot get a task of its own
        (-50103). Live scans carry the piezo (ao2) in their waveform; a new
        piezo value rewrites that running buffer: the galvo rows stay the same
        (no glitch), the piezo row moves by the change (a constant row takes the
        new value; a PSF section's z sweep shifts with it). Takes effect within
        one frame. Returns True when done this way."""
        if not (self._running.get("analog_out", False) and self.mode == AcquisitionType.CONTINUOUS):
            return False
        if self.piezo_index not in indices or self.piezo_index not in self._ao_channels or self._ao_seq is None:
            return False
        new = float(pos[list(indices).index(self.piezo_index)])
        row = self._ao_channels.index(self.piezo_index)
        old = self.piezo_v if self.piezo_v is not None else float(np.median(self._ao_seq[row]))
        seq = np.array(self._ao_seq, dtype=np.float64, copy=True)
        seq[row] += new - old  # kept unclipped, so a move to the range end and back is reversible
        out = seq.copy()
        out[row] = np.clip(out[row], 0.0, 10.0)
        task = self.tasks["analog_out"]
        try:
            task.out_stream.relative_to = WriteRelativeTo.FIRST_SAMPLE
            task.out_stream.offset = 0
            task.write(np.ascontiguousarray(out), auto_start=False)
        except Exception as e:
            self.logg.error(f"Piezo not moved during the live scan ({e}); stop and restart the live view")
            return True
        self._ao_seq = seq
        self.piezo_v = new
        return True

    def get_piezo_position(self, indices=None):
        if indices is None:
            indices = [2]
        try:
            with nidaqmx.Task() as task:
                for ind in indices:
                    task.ai_channels.add_ai_voltage_chan(self.analog_input_channels[ind], min_val=-1.0, max_val=10.0)
                task.timing.cfg_samp_clk_timing(rate=self.sample_rate, sample_mode=AcquisitionType.FINITE,
                                                samps_per_chan=16, active_edge=Edge.RISING)
                pos = task.read(number_of_samples_per_channel=16)
            return sum(pos) / len(pos)
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def write_analog_sequences(self, analog_sequences, analog_channels, reader_channels=None):
        if analog_sequences.ndim > 1:
            n_channels, n_samples = analog_sequences.shape
        else:
            n_channels = 1
            n_samples = analog_sequences.shape[0]
        if n_channels != len(analog_channels):
            self.logg.error("WARNING: Length of n_channels and indices differ, skipping piezo sequences update.")
            return
        analog_channels = list(analog_channels)
        if (self.mode == AcquisitionType.CONTINUOUS and self.piezo_index not in analog_channels
                and self.piezo_v is not None):
            # live scans carry the piezo at its current value, so it can move during the scan
            seq = np.atleast_2d(np.asarray(analog_sequences, dtype=np.float64))
            analog_sequences = np.vstack((seq, np.full((1, n_samples), self.piezo_v)))
            analog_channels.append(self.piezo_index)
        self._ao_seq = np.atleast_2d(np.asarray(analog_sequences, dtype=np.float64))
        self._ao_channels = analog_channels
        try:
            self.tasks["analog_out"] = nidaqmx.Task("analog_out")
            for analog_channel in analog_channels:
                self.tasks["analog_out"].ao_channels.add_ao_voltage_chan(self.analog_output_channels[analog_channel],
                                                                         min_val=-10., max_val=10.)
            self.tasks["analog_out"].timing.cfg_samp_clk_timing(rate=self.sample_rate,
                                                                sample_mode=self.mode, samps_per_chan=n_samples)
            self.tasks["analog_out"].out_stream.regen_mode = nidaqmx.constants.RegenerationMode.ALLOW_REGENERATION
            self.tasks["analog_out"].export_signals.export_signal(Signal.SAMPLE_CLOCK, "/Dev1/PFI1")
            self.tasks["analog_out"].write(analog_sequences, auto_start=False)
            self._active["analog_out"] = True
            if reader_channels is not None:
                self.tasks["analog_in"] = nidaqmx.Task("analog_in")
                self.analog_data = np.zeros((len(reader_channels), n_samples))
                for reader_channel in reader_channels:
                    self.tasks["analog_in"].ai_channels.add_ai_voltage_chan(self.analog_input_channels[reader_channel],
                                                                            min_val=-10., max_val=10.)
                self.tasks["analog_in"].timing.cfg_samp_clk_timing(rate=self.sample_rate, source="/Dev1/PFI2",
                                                                   sample_mode=self.mode, samps_per_chan=n_samples)
                if self.mode == AcquisitionType.CONTINUOUS:
                    self.tasks["analog_in"].in_stream.input_buf_size = self._input_buffer(n_samples)
                if len(reader_channels) > 1:
                    self.analog_reader = AnalogMultiChannelReader(self.tasks["analog_in"].in_stream)
                else:
                    self.analog_reader = AnalogSingleChannelReader(self.tasks["analog_in"].in_stream)
                if self.pmt_analog_input in reader_channels:
                    self.analog_pmt_data = run_threads.PMTList(n_samples, slot=1)
                    if self.mode == nidaqmx.constants.AcquisitionType.CONTINUOUS:
                        self.pmt_thread = run_threads.PMTThread(self)
                else:
                    self.analog_pmt_data = None
                self._active["analog_in"] = True
            else:
                self.analog_pmt_data = None
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def write_digital_sequences(self, digital_sequences, digital_channels):
        if digital_sequences.ndim > 1:
            n_channels, n_samples = digital_sequences.shape
            if n_channels == 1:
                digital_sequences = digital_sequences[0]
        else:
            n_channels = 1
            n_samples = digital_sequences.shape[0]
        if n_channels != len(digital_channels):
            self.logg.error("WARNING: Length of n_channels and indices differ, skipping digital sequences update.")
            return
        try:
            self.tasks["digital_out"] = nidaqmx.Task("digital_out")
            for digital_channel in digital_channels:
                self.tasks["digital_out"].do_channels.add_do_chan(self.digital_output_channels[digital_channel],
                                                                  line_grouping=LineGrouping.CHAN_PER_LINE)
            self.tasks["digital_out"].timing.cfg_samp_clk_timing(rate=self.sample_rate, source="/Dev1/PFI2",
                                                                 sample_mode=self.mode, samps_per_chan=n_samples)
            self.tasks["digital_out"].timing.samp_clk_active_edge = Edge.RISING
            self.tasks["digital_out"].write(digital_sequences == 1.0, auto_start=False)
            self._active["digital_out"] = True
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def write_triggers(self, analog_sequences=None, analog_channels=None,
                       digital_sequences=None, digital_channels=None,
                       reader_channels=None, finite=True):
        if finite:
            self.mode = AcquisitionType.FINITE
        else:
            self.mode = AcquisitionType.CONTINUOUS
        try:
            if analog_sequences is not None:
                self.write_analog_sequences(analog_sequences, analog_channels, reader_channels)
            if digital_sequences is not None:
                self.write_digital_sequences(digital_sequences, digital_channels)
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    live_buffer_s = 2.0  # shortest input buffer of a live scan

    def _input_buffer(self, n_samples):
        """Input buffer (samples per channel): one run, or in live mode 4 frames
        and at least live_buffer_s, so a slow read does not lose data (short
        frames: 4 of them last only a few tenths of a second)."""
        if self.mode != AcquisitionType.CONTINUOUS:
            return int(n_samples)
        return int(max(4 * n_samples, self.live_buffer_s * self.sample_rate))

    def prepare_photon_counter(self, digital_pmt: bool):
        counters = [self.apd_counter] + ([self.pmt_counter] if digital_pmt else [])
        self.tasks["photon_counters"] = []
        self.counter_readers = []
        self.acq_threads = []
        for i in range(len(counters)):
            tsk_name = f"photon_counter_{i}"
            self.tasks["photon_counters"].append(nidaqmx.Task(tsk_name))
            self.acq_threads.append(run_threads.PhotonCountThread(self, i))
        self.counter_data = run_threads.PhotonCountList(len(counters), self.photon_counter_length)
        for tsk, (counter, terminal) in zip(self.tasks["photon_counters"], counters):
            c = tsk.ci_channels.add_ci_count_edges_chan(counter=counter, edge=Edge.RISING)
            c.ci_count_edges_term = terminal
            c.ci_data_xfer_mech = DataTransferActiveTransferMode.DMA
            tsk.timing.cfg_samp_clk_timing(rate=self.sample_rate, source=self.counter_clock,
                                           active_edge=Edge.RISING, sample_mode=self.mode,
                                           samps_per_chan=self.photon_counter_length)
            n_buf = self._input_buffer(self.photon_counter_length)
            tsk.in_stream.input_buf_size = n_buf
            self.counter_readers.append(CounterReader(tsk.in_stream))
        self._active["photon_counters"] = True

    def clear_photon_counter(self):
        self.acq_threads = []
        self.counter_data = None
        self._active["photon_counters"] = False

    def clear_detector_data(self):
        self.counter_data = None
        self.analog_pmt_data = None

    def start_photon_count(self):
        self._read_failed = {}
        for acq in self.acq_threads:
            if acq:
                if acq.started:
                    acq.resume()
                    self.logg.info("Photon counting resumed")
                else:
                    acq.start()
                    self.logg.info("Photon counting started")

    def pause_photon_count(self):
        for acq in self.acq_threads:
            if acq:
                acq.pause()
        self.logg.info("Photon counting paused")

    def resume_photon_count(self):
        for acq in self.acq_threads:
            if acq:
                acq.resume()
        self.logg.info("Photon counting resumed")

    def stop_photon_count(self):
        for acq in self.acq_threads:
            if acq:
                acq.stop()
                acq = None
        self.logg.info("Photon counting stopped")

    def wait_for_counts(self, timeout=2.0):
        """After a finite run: wait until the read threads have delivered every
        counter sample of the run (photon_counter_length per counter). Returns
        False (and logs) if samples are still missing after ``timeout`` s."""
        data = self.counter_data
        if data is None or not self._active["photon_counters"]:
            return True
        n = self.photon_counter_length
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if all(r >= n for r in data.received):
                return True
            if any(self._read_failed.get(("counter", i)) for i in range(len(data.received))):
                break
            time.sleep(0.001)
        self.logg.error("Photon counts incomplete: received %s of %d samples", data.received, n)
        return False

    def get_photon_counts(self, ind):
        if self._read_failed.get(("counter", ind)):
            return
        try:
            avail = self.tasks["photon_counters"][ind].in_stream.avail_samp_per_chan
            if avail > 0:
                counts = np.empty(avail, dtype=np.uint32)
                self.counter_readers[ind].read_many_sample_uint32(counts, number_of_samples_per_channel=avail,
                                                                  timeout=0.0)
                self.counter_data.add_element(counts, avail, ind)
        except nidaqmx.DaqWarning as e:
            self.logg.error("DAQ read error %s: %s", e.error_code, e)
        except nidaqmx.DaqError as e:
            # the task is in error (e.g. -200141): report it once and stop polling it
            self._read_failed[("counter", ind)] = True
            self.logg.error("Photon counter %s read error %s: %s", ind, e.error_code, e)

    def start_pmt_read(self):
        self._read_failed.pop(("pmt", 0), None)
        if self.pmt_thread:
            if self.pmt_thread.started:
                self.pmt_thread.resume()
                self.logg.info("PMT reading resumed")
            else:
                self.pmt_thread.start()
                self.logg.info("PMT reading started")

    def stop_pmt_read(self):
        if self.pmt_thread:
            self.pmt_thread.stop()
            self.pmt_thread = None
        self.logg.info("PMT reading stopped")

    def get_pmt_voltages(self):
        if self._read_failed.get(("pmt", 0)):
            return
        try:
            avail = self.tasks["analog_in"].in_stream.avail_samp_per_chan
            if avail > 0:
                if isinstance(self.analog_reader, AnalogMultiChannelReader):
                    tmp = np.empty((self.analog_data.shape[0], avail), dtype=np.float64)
                    self.analog_reader.read_many_sample(tmp, number_of_samples_per_channel=avail, timeout=0.)
                    pmt_ch = - tmp[0]
                else:
                    pmt_ch = np.empty(avail, dtype=np.float64)
                    self.analog_reader.read_many_sample(pmt_ch, number_of_samples_per_channel=avail, timeout=0.)
                    pmt_ch = - pmt_ch
                self.analog_pmt_data.add_element(pmt_ch.tolist(), avail)
        except nidaqmx.DaqWarning as e:
            self.logg.error("PMT read error %s: %s", e.error_code, e)
        except nidaqmx.DaqError as e:
            self._read_failed[("pmt", 0)] = True
            self.logg.error("PMT read error %s: %s", e.error_code, e)

    def start_triggers(self):
        try:
            if self._active["digital_out"]:
                self.tasks["digital_out"].start()
                self._running["digital_out"] = True
            if self._active["photon_counters"]:
                if self.counter_data is not None:
                    self.counter_data.new_run()
                for task in self.tasks["photon_counters"]:
                    task.start()
                self._running["photon_counters"] = True
                self.start_photon_count()
            if self._active["analog_in"]:
                if self.analog_pmt_data is not None:
                    self.analog_pmt_data.new_run()
                self.tasks["analog_in"].start()
                self._running["analog_in"] = True
                if self.pmt_thread is not None:
                    self.start_pmt_read()
            if self._active["analog_out"]:
                self.tasks["analog_out"].start()
                self._running["analog_out"] = True
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)

    def run_triggers(self):
        try:
            self.start_triggers()
            if self.mode == AcquisitionType.FINITE:
                try:
                    self.logg.info("Trigger is running")
                    if self._active["analog_out"] and self._running["analog_out"]:
                        self.tasks["analog_out"].wait_until_done(WAIT_INFINITELY)
                    if self._active["analog_in"] and self._running["analog_in"]:
                        self.tasks["analog_in"].wait_until_done(WAIT_INFINITELY)
                        # a single-channel reader needs a 1D array: read into the row (a view)
                        buf = (self.analog_data if isinstance(self.analog_reader, AnalogMultiChannelReader)
                               else self.analog_data[0])
                        self.analog_reader.read_many_sample(data=buf,
                                                            number_of_samples_per_channel=READ_ALL_AVAILABLE)
                        if self.analog_pmt_data is not None:
                            pmt_ch = -self.analog_data[0]
                            self.analog_pmt_data.add_element(pmt_ch.tolist(), pmt_ch.shape[0])
                    if self._active["photon_counters"] and self._running["photon_counters"]:
                        for task in self.tasks["photon_counters"]:
                            task.wait_until_done(WAIT_INFINITELY)
                    if self._active["digital_out"] and self._running["digital_out"]:
                        self.tasks["digital_out"].wait_until_done(WAIT_INFINITELY)
                    self.logg.info("Trigger finished")
                except nidaqmx.DaqWarning as e:
                    self.logg.warning("DaqWarning caught as exception: %s", e)
        except nidaqmx.DaqWarning as e:
            self.logg.warning("DaqWarning caught as exception: %s", e)
            try:
                assert e.error_code == DAQmxWarnings.STOPPED_BEFORE_DONE, "Unexpected error code: {}".format(
                    e.error_code)
            except AssertionError as ae:
                self.logg.error("Assertion Error: %s", ae)

    def busy(self) -> bool:
        """True while a scan / video runs its DAQ tasks (they reserve the analog output
        and input, so separate piezo / galvo tasks would fail with -50103)."""
        return any(self._running.values())

    def _each_task(self, action):
        """Run ``action(task)`` on every task, one by one. A DAQmx error on one task
        (e.g. -200141, data overwritten) is logged and does not stop the others,
        so a failed run can still be stopped and closed completely."""
        tasks = []
        for key in ("analog_out", "analog_in", "photon_counters", "digital_out"):
            t = self.tasks.get(key)
            tasks += [(key, x) for x in t] if isinstance(t, list) else [(key, t)]
        for key, task in tasks:
            if task is None:
                continue
            try:
                action(key, task)
            except (nidaqmx.DaqError, nidaqmx.DaqWarning) as e:
                self.logg.error("DAQ %s (%s): %s", key, getattr(task, "name", "?"), e)

    def stop_triggers(self, _close=True):
        def _stop(key, task):
            if self._active[key] and self._running[key]:
                task.stop()
        self._each_task(_stop)
        for key in self._running:
            self._running[key] = False
        if _close:
            self.close_triggers()

    def close_triggers(self):
        def _close(key, task):
            if self._active[key]:
                task.close()
        self._each_task(_close)
        if self._active["digital_out"]:
            self.digital_lines_low()  # at once: the lines keep the scan's last value
        for key in ("analog_out", "analog_in", "digital_out"):
            if self._active[key]:
                self.tasks[key] = None
        self._ao_seq, self._ao_channels = None, []
        if self._active["analog_in"]:
            self.analog_reader = None
        if self._active["photon_counters"]:
            self.tasks["photon_counters"] = []
        for key in self._active:
            self._active[key] = False
