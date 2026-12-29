# -*- coding: utf-8 -*-
# Copyright (c) 2025 Ruizhe Lin
# Licensed under the MIT License.

"""
ScannerMAX Saturn 9B (Saturn 9, 8 mm dual-axis) galvo waveform generator.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from minimiao import logger


@dataclass(frozen=True)
class MotorSpecs:
    """
    Raw mechanical & electrical specifications of the ScannerMAX Saturn 9B
    (Saturn 9, 8 mm dual-axis system) galvanometer.
    Source: ScannerMAX Saturn 9B datasheet SM-9B-9021 (specs at Tcase = 25 °C, ±10%).
    Values marked UNVERIFIED could not be confirmed against the datasheet and
    should be checked before relying on the related validation limits.
    """
    # --- Mechanical ---
    rotor_inertia_gcm2: float = 0.032  # gm·cm²
    rotor_inertia_kgm2: float = 3.20e-9  # kg·m²
    torque_constant_dyne_cm_per_A: float = 4.10e4  # dyne·cm/A
    torque_constant_Nm_per_A: float = 4.10e-3  # N·m/A  (SI)
    max_scan_angle_mech_deg: float = 27.5  # ±27.5° mechanical
    max_scan_angle_optical_deg: float = 55.0  # ±55° optical (110° full angle)
    recommended_aperture_mm: tuple = (8.0, 10.0)

    # --- Electrical ---
    coil_resistance_ohm: float = 1.65  # Ω
    coil_inductance_uH: float = 130.0  # μH
    back_emf_uV_per_deg_per_s: float = 71.6  # μV/°/s
    back_emf_Vs_per_rad: float = 4.10e-3  # V·s/rad  (= Kt, as expected)

    # --- Current ratings ---
    # UNVERIFIED: galvo RMS rating not confirmed; set to the Mach-DSP per-axis
    # RMS limit (5 A), which is the effective ceiling in this system.
    rms_current_max_A: float = 5.0  # A
    peak_current_max_A: float = 25.0  # A  absolute maximum

    # --- Thermal ---
    # UNVERIFIED: carried over from the 6215H; confirm against the Saturn 9B datasheet.
    thermal_resistance_rotor_to_case_C_per_W: float = 1.0  # °C/W  (max)
    max_rotor_temp_C: float = 110.0  # °C

    # --- Step response ---
    # Small optical step with a 10 mm-aperture mirror (datasheet: "as fast as 300 μs").
    step_response_small_step_us: float = 300.0

    # --- Position detector ---
    linearity_pct: float = 99.9  # %
    # UNVERIFIED: drift figures carried over from the 6215H.
    scale_drift_ppm_per_C: float = 50.0  # ppm/°C
    zero_drift_urad_per_C: float = 15.0  # μrad/°C
    repeatability_short_term_urad: float = 5.0  # μrad


@dataclass(frozen=True)
class DriverSpecs:
    """
    Raw specifications of the ScannerMAX Mach-DSP digital servo driver
    (per axis; the Saturn 9 dual-axis system uses two axes).
    Source: ScannerMAX Mach-DSP datasheet / user manual.
    """
    supply_voltage_min_V: float = 12.0  # V  (per rail, special-order range ±12 … ±30)
    supply_voltage_max_V: float = 30.0  # V  (per rail)
    supply_voltage_nominal_V: float = 24.0  # V  (standard ±24 V supply)
    peak_current_A: float = 10.0  # A  per axis
    rms_current_A: float = 5.0  # A  per axis

    # --- Analog I/O ---
    # The Mach-DSP input scale is software-adjustable (±1 V … ±10 V differential
    # for any scan angle). 0.5 V/° mechanical is kept as the default so existing
    # voltage-based scan parameters keep their meaning; this MUST match the
    # "Input Scale" configured in the Mach-DSP Servo Control software.
    command_scale_V_per_mech_deg: float = 0.5  # V/°
    command_range_V: float = 10.0  # ±10 V


@dataclass(frozen=True)
class GalvoMirror:
    """
    Effective system parameters once a real mirror is mounted.
    Default is an 8 mm-aperture mirror on one Saturn 9B axis.
    total_inertia_kgm2 is an ESTIMATE: rotor 3.2e-9 kg·m² plus ≈2.2e-9 kg·m²
    for a 1 mm silicon mirror (8 mm × 11.3 mm, 45° footprint of an 8 mm beam).
    Replace with the measured/datasheet value for your mirror when available.
    """
    total_inertia_kgm2: float = 5.40e-9  # kg·m²  (rotor + mirror, estimated)
    mirror_size_mm: float = 8.0  # mm aperture


@dataclass
class GalvoSystem:
    """
    Complete specification and derived control limits for the
    ScannerMAX Saturn 9B (Saturn 9, 8 mm dual-axis) galvanometer + Mach-DSP driver system.
    """

    motor: MotorSpecs = field(default_factory=MotorSpecs)
    driver: DriverSpecs = field(default_factory=DriverSpecs)
    mirror: GalvoMirror = field(default_factory=GalvoMirror)

    @property
    def deg_per_volt_mechanical(self) -> float:
        """Mechanical degrees per volt of command input."""
        return 1.0 / self.driver.command_scale_V_per_mech_deg

    @property
    def deg_per_volt_optical(self) -> float:
        """Optical degrees per volt of command input."""
        return self.deg_per_volt_mechanical * 2.0

    @property
    def max_command_voltage_v(self) -> float:
        """Maximum safe command voltage (±)."""
        return self.driver.command_range_V

    @property
    def full_optical_fov_deg(self) -> float:
        """Total full-angle optical field of view."""
        return self.motor.max_scan_angle_optical_deg * 2.0

    @property
    def electrical_time_constant_s(self) -> float:
        """τ_e = L / R  — coil electrical time constant [s]."""
        return (self.motor.coil_inductance_uH * 1e-6) / self.motor.coil_resistance_ohm

    @property
    def electrical_bandwidth_hz(self) -> float:
        """Upper electrical bandwidth ceiling: f_e = 1 / (2π τ_e)  [Hz]."""
        return 1.0 / (2.0 * math.pi * self.electrical_time_constant_s)

    @property
    def peak_torque_Nm(self) -> float:
        """
        Peak torque limited by the *driver* peak current (10 A),
        which is lower than the galvo's own 25 A rating.
        T_peak = Kt × I_peak_driver
        """
        return self.motor.torque_constant_Nm_per_A * self.driver.peak_current_A

    @property
    def max_angular_accel_rad_s2(self) -> float:
        """α_max = T_peak / J_total  [rad/s²]."""
        return self.peak_torque_Nm / self.mirror.total_inertia_kgm2

    @property
    def max_angular_accel_deg_s2(self) -> float:
        """α_max in °/s²."""
        return math.degrees(self.max_angular_accel_rad_s2)

    def min_step_time_s(self, angle_mech_deg: float) -> float:
        """
        Theoretical minimum transit time for a mechanical angle move
        using constant-acceleration / constant-deceleration profile.

        t_min = 2 × √(θ / α_max)   [s]

        Note: actual settling adds ~2–3× on top for PID stabilisation.
        """
        theta_rad = math.radians(angle_mech_deg)
        return 2.0 * math.sqrt(theta_rad / self.max_angular_accel_rad_s2)

    def min_step_time_us(self, angle_mech_deg: float) -> float:
        """min_step_time_s in microseconds."""
        return self.min_step_time_s(angle_mech_deg) * 1e6

    @property
    def available_drive_voltage_v(self) -> float:
        """
        Voltage remaining for acceleration after resistive drop at RMS current.
        V_avail = V_supply_nominal − I_rms × R_coil
        """
        return (self.driver.supply_voltage_nominal_V
                - self.driver.rms_current_A * self.motor.coil_resistance_ohm)

    @property
    def max_angular_velocity_rad_s(self) -> float:
        """
        ω_max = V_available / K_BEMF   [rad/s]
        Back-EMF limited peak angular velocity.
        """
        return self.available_drive_voltage_v / self.motor.back_emf_Vs_per_rad

    @property
    def max_angular_velocity_deg_s(self) -> float:
        """ω_max in °/s."""
        return math.degrees(self.max_angular_velocity_rad_s)

    @property
    def max_command_velocity_V_per_us(self) -> float:
        """
        Maximum rate of change of the command voltage [V/μs].

        This is the back-EMF speed limit expressed in DAC output units —
        i.e. the steepest slope your command waveform may have.

        Derivation:
            ω_max  [°/s]  ×  scale [V/°]  ×  1e-6 [s/μs]  =  V/μs

        Any voltage ramp steeper than this value will cause the servo to
        saturate (back-EMF > available drive voltage), meaning the mirror
        will lag behind the command and the scan will be distorted.
        """
        return (self.max_angular_velocity_deg_s
                * self.driver.command_scale_V_per_mech_deg
                * 1e-6)

    @property
    def max_command_accel_V_per_us2(self) -> float:
        """
        Maximum rate of change of command voltage slope [V/μs²].

        This is the torque-limited angular acceleration expressed in DAC
        output units — i.e. the maximum curvature your command waveform
        may have.

        Derivation:
            α_max  [°/s²]  ×  scale [V/°]  ×  1e-12 [(s/μs)²]  =  V/μs²

        Exceeding this in a flyback or ramp segment means the requested
        torque is beyond what the driver peak current (10 A) can deliver,
        and the mirror will fall behind the trajectory.

        Practical use — minimum time for a linear voltage ramp of ΔV:
            t_min [μs] = 2 × √( ΔV / max_command_accel_V_per_us2 )
        """
        return (self.max_angular_accel_deg_s2
                * self.driver.command_scale_V_per_mech_deg
                * 1e-12)

    def min_ramp_time_us(self, delta_V: float) -> float:
        """
        Minimum time [μs] to slew the command voltage by delta_V [V]
        without exceeding the torque-limited acceleration.

        Equivalent to min_step_time_us() but expressed in voltage units:
            t_min = 2 × √( ΔV / max_command_accel_V_per_us2 )

        Parameters
        ----------
        delta_V : float
            Voltage swing to cover, e.g. full FOV = 2 × fov_v.
        """
        return 2.0 * math.sqrt(abs(delta_V) / self.max_command_accel_V_per_us2)

    def max_sine_frequency_Hz(self, half_amplitude_optical_deg: float) -> float:
        """
        Maximum sinusoidal scan frequency for a given ±optical amplitude [Hz].
        Derived from: ω_peak = 2π·f·θ_peak_rad ≤ ω_max_rad_s
        θ_peak_mech = half_amplitude_optical_deg / 2
        """
        theta_mech_rad = math.radians(half_amplitude_optical_deg / 2.0)
        return self.max_angular_velocity_rad_s / (2.0 * math.pi * theta_mech_rad)

    @property
    def rotor_power_dissipation_W(self) -> float:
        """
        Worst-case rotor Joule heating at maximum rated RMS current.
        P = I_rms² × R_coil
        """
        return (self.motor.rms_current_max_A ** 2) * self.motor.coil_resistance_ohm

    @property
    def max_case_temp_at_rated_rms_C(self) -> float:
        """
        Maximum allowable case temperature when running at full RMS current.
        T_case_max = T_rotor_max − P × R_thermal
        """
        delta_T = (self.rotor_power_dissipation_W
                   * self.motor.thermal_resistance_rotor_to_case_C_per_W)
        return self.motor.max_rotor_temp_C - delta_T

    def max_case_temp_at_current_C(self, i_rms_A: float) -> float:
        """Max allowable case temperature at an arbitrary RMS current [A]."""
        p = (i_rms_A ** 2) * self.motor.coil_resistance_ohm
        delta_T = p * self.motor.thermal_resistance_rotor_to_case_C_per_W
        return self.motor.max_rotor_temp_C - delta_T

    # UNVERIFIED: assumed closed-loop BW for Saturn 9B + Mach-DSP (~1 kHz);
    # ScannerMAX demonstrates 650–1325 Hz scanning. Tune from measured response.
    closed_loop_bandwidth_Hz: float = 1000.0  # Hz

    def phase_lag_deg(self, scan_freq_Hz: float) -> float:
        """
        First-order phase lag approximation at a given scan frequency.
        φ = arctan(f / BW_CL)   [degrees]
        """
        return math.degrees(math.atan(scan_freq_Hz / self.closed_loop_bandwidth_Hz))

    @property
    def min_dac_bits(self) -> int:
        """
        Minimum DAC bit depth so that one LSB ≤ short-term repeatability (5 μrad).
        Full range = ±27.5° mechanical = 959,931 μrad.
        """
        full_range_urad = math.radians(2.0 * self.motor.max_scan_angle_mech_deg) * 1e6
        steps = full_range_urad / self.motor.repeatability_short_term_urad
        return math.ceil(math.log2(steps))

    @property
    def lsb_voltage_mV(self) -> float:
        """
        Command voltage corresponding to the 5 μrad repeatability floor.
        V_lsb = (5μrad in °) × 0.5 V/° × 1000
        """
        angle_deg = math.degrees(self.motor.repeatability_short_term_urad * 1e-6)
        return angle_deg * self.driver.command_scale_V_per_mech_deg * 1000.0

    def zero_drift_at_dT_urad(self, delta_T_C: float) -> float:
        """Angular zero drift for a given temperature change [μrad]."""
        return self.motor.zero_drift_urad_per_C * delta_T_C

    def scale_drift_at_dT_pct(self, delta_T_C: float) -> float:
        """Scale factor drift [% of reading] for a given temperature change."""
        return (self.motor.scale_drift_ppm_per_C * delta_T_C) / 1e4

    @property
    def hard_limits(self) -> dict:
        """
        Dictionary of hard limits — values that must never be exceeded.
        Violating any of these risks servo shutdown or hardware damage.
        """
        return {
            "max_command_voltage_v": f"±{self.max_command_voltage_v:.1f} V",
            "max_scan_angle_mechanical_deg": f"±{self.motor.max_scan_angle_mech_deg:.1f}°",
            "max_scan_angle_optical_deg": f"±{self.motor.max_scan_angle_optical_deg:.1f}°",
            "max_rms_current_galvo_A": f"{self.motor.rms_current_max_A:.1f} A",
            "max_peak_current_driver_A": f"{self.driver.peak_current_A:.1f} A  (galvo rated: {self.motor.peak_current_max_A:.0f} A)",
            "max_supply_voltage_V": f"±{self.driver.supply_voltage_max_V:.0f} V",
            "max_case_temp_at_rated_rms_C": f"{self.max_case_temp_at_rated_rms_C:.1f} °C",
            "max_rotor_temp_C": f"{self.motor.max_rotor_temp_C:.0f} °C",
            "electrical_bw_ceiling_Hz": f"{self.electrical_bandwidth_hz:.0f} Hz",
            "practical_closed_loop_bw_Hz": f"~{self.closed_loop_bandwidth_Hz:.0f} Hz",
            "max_command_velocity_V_per_us": f"{self.max_command_velocity_V_per_us:.6f} V/μs",
            "max_command_accel_V_per_us2": f"{self.max_command_accel_V_per_us2:.4e} V/μs²",
        }


class GalvoWaveform:
    """
    Waveform of one scan stroke on both axes: ramp, scan, flyback.

    Only the scan range and the scan time are given; the other times follow from them, for the slower axis:
      ramp     the mirror accelerates from rest to the scan velocity, so that it already moves at constant speed when
               the scan starts. At least one small step response, longer if the acceleration needs it.
      flyback  smooth return from the end of the scan to the start of the ramp. At least one small step response and
               FLYBACK_FACTOR times the fastest possible move, longer if the acceleration needs it.
      rest     what is left of the period; the mirror settles before the next ramp.
    """
    FLYBACK_FACTOR = 2.5  # on the bang-bang time of the move, for the servo to follow
    ACCEL_MARGIN = 0.5  # part of the torque-limited acceleration used for ramp and flyback

    def __init__(self, logg=None):
        self.logg = logg or logger.setup_logging()
        self.gs: GalvoSystem = GalvoSystem()
        self._reported = None

    def _samples(self, t_us, sample_rate_hz):
        return max(int(np.ceil(round(t_us * 1e-6 * sample_rate_hz, 6))), 2)

    def ramp_time_us(self, velocity):
        """velocity: scan velocity, V/us"""
        a_max = self.ACCEL_MARGIN * self.gs.max_command_accel_V_per_us2
        return max(self.gs.motor.step_response_small_step_us, abs(velocity) / a_max)

    def flyback_time_us(self, velocity, distance):
        """velocity: at the end of the scan, V/us; distance: from there back to the start of the ramp, V"""
        a_max = self.ACCEL_MARGIN * self.gs.max_command_accel_V_per_us2
        t = max(self.gs.motor.step_response_small_step_us, self.FLYBACK_FACTOR * self.gs.min_ramp_time_us(distance))
        while True:
            _, vel, acc = self.get_trajectory(np.linspace(0, t, 200), p0=distance, v0=velocity)
            if np.abs(vel).max() <= self.gs.max_command_velocity_V_per_us and np.abs(acc).max() <= a_max:
                return t
            t *= 1.1

    def build_scan(self, sample_rate_hz, starts, ranges, scan_samples, period_samples=None):
        """
        starts, ranges: (x, y) start and range of the scan, V. A range of 0 keeps the axis at its start.
        scan_samples: duration of the scan. period_samples: time from one scan to the next, for checking.
        Returns the (2, n) voltages and the number of ramp samples before the scan starts.
        Raises ValueError if the galvo cannot do this scan.
        """
        dt_us = 1e6 / sample_rate_hz
        scan_us = scan_samples * dt_us
        velocities = [r_ / scan_us for r_ in ranges]
        v_max = self.gs.max_command_velocity_V_per_us
        if max(np.abs(velocities)) > v_max:
            raise ValueError(f"Galvo scan too fast: {max(ranges):.3f} V in {scan_us:.0f} us, the limit is "
                             f"{v_max:.3f} V/us; reduce the scan range or make the DO#0 pulse longer")

        ramp_samples = self._samples(max(self.ramp_time_us(v) for v in velocities), sample_rate_hz)
        ramp_us = ramp_samples * dt_us
        # the ramp starts velocity * ramp / 2 before the scan
        distances = [r_ + v * ramp_us / 2 for r_, v in zip(ranges, velocities)]
        # one more sample: the trajectory lasts (samples - 1) * dt
        back_samples = self._samples(max(self.flyback_time_us(v, d) for v, d in zip(velocities, distances)),
                                     sample_rate_hz) + 1

        ramp_t = np.arange(ramp_samples) * dt_us
        scan_t = np.arange(scan_samples) * dt_us
        back_t = np.arange(back_samples) * dt_us
        waveforms = []
        for start, v, d in zip(starts, velocities, distances):
            rest = start - v * ramp_us / 2
            back, _, _ = self.get_trajectory(back_t, p0=d, v0=v)
            waveforms.append(np.hstack((rest + 0.5 * v / ramp_us * ramp_t ** 2, start + v * scan_t, rest + back)))
        waveforms = np.array(waveforms)
        self._check(waveforms, ranges, scan_us, ramp_us, (back_samples - 1) * dt_us, dt_us, period_samples)
        return waveforms, ramp_samples

    def _check(self, waveforms, ranges, scan_us, ramp_us, back_us, dt_us, period_samples):
        limit = min(self.gs.max_command_voltage_v,
                    self.gs.motor.max_scan_angle_mech_deg * self.gs.driver.command_scale_V_per_mech_deg)
        for axis, w in zip("XY", waveforms):
            if np.abs(w).max() > limit:
                raise ValueError(f"Galvo {axis} would go from {w.min():.2f} to {w.max():.2f} V including ramp and "
                                 f"flyback, the limit is +-{limit:.1f} V")
        rest_us = None
        if period_samples is not None:
            rest_us = (period_samples - waveforms.shape[1]) * dt_us
            if rest_us < 0:
                raise ValueError(f"Galvo scan does not fit: ramp, scan and flyback take "
                                 f"{waveforms.shape[1] * dt_us:.0f} us, the next scan starts after "
                                 f"{period_samples * dt_us:.0f} us; increase Interval or Transfer")
        params = (tuple(ranges), scan_us, ramp_us, back_us, rest_us)
        if params == self._reported:
            return
        self._reported = params
        self.logg.info(f"Galvo scan {ranges[0]:.3f} x {ranges[1]:.3f} V: ramp {ramp_us:.0f} us, scan {scan_us:.0f} us, "
                       f"flyback {back_us:.0f} us" + ("" if rest_us is None else f", rest {rest_us:.0f} us"))
        step_us = self.gs.motor.step_response_small_step_us
        if any(ranges) and scan_us < step_us:
            self.logg.warning(f"Galvo scan time {scan_us:.0f} us is shorter than the step response ({step_us:.0f} us): "
                              f"the mirror will not follow the whole range")
        if any(ranges) and rest_us is not None and rest_us < step_us:
            self.logg.warning(f"Galvo has only {rest_us:.0f} us to settle before the next scan")

    def get_trajectory(self,
                       t: np.ndarray,
                       p0: float = 0.0, v0: float = 0.0,
                       p1: float = 0.0, v1: float = 0.0, a1: float = 0.0):
        """
        Compute a minimum-jerk (5th-order polynomial) trajectory from
        (p0, v0, a=0) to (p1, v1, a1) over the time array t.

        Parameters
        ----------
        t     : 1-D ndarray, monotonically increasing.
        p0    : initial position.
        v0    : initial velocity  [position_unit / time_unit].
        p1    : end position      (default 0).
        v1    : end velocity      (default 0).
        a1    : end acceleration  (default 0).
        """
        T = t[-1] - t[0]
        tau = (t - t[0]) / T

        # Boundary values in normalised (tau) units
        V0 = v0 * T
        V1 = v1 * T
        A1 = a1 * T ** 2
        # a0 = 0 always → c2 = 0

        # Auxiliary quantities
        P = p1 - p0 - V0  # position residual after linear term
        V = V1 - V0  # velocity residual
        A = A1  # acceleration residual (A0=0)

        # Closed-form coefficients (unique solution to the 6 BCs)
        c0 = p0
        c1 = V0
        c2 = 0.0
        c3 = 10 * P - 4 * V + 0.5 * A
        c4 = -15 * P + 7 * V - A
        c5 = 6 * P - 3 * V + 0.5 * A

        pos = c0 + c1 * tau + c2 * tau ** 2 + c3 * tau ** 3 + c4 * tau ** 4 + c5 * tau ** 5
        vel = (c1 + 2 * c2 * tau + 3 * c3 * tau ** 2 + 4 * c4 * tau ** 3 + 5 * c5 * tau ** 4) / T
        acc = (2 * c2 + 6 * c3 * tau + 12 * c4 * tau ** 2 + 20 * c5 * tau ** 3) / T ** 2

        return pos, vel, acc
