"""Conservative 2-D kinematics for a *completed*, externally segmented cycle.

This module never infers contact, drag, load, successful attempts or stimulation
effect.  Input landmarks are H (hip), K (knee), A (ankle), T (toes), in original
image coordinates (x right, y down).  Linear output units are pixels, not mm.
The caller supplies touchdown -> liftoff -> touchdown indices.  Both endpoints
belong to each phase for measuring its shape; duration uses timestamps.

Extrema require complete valid observations AND no long timestamp gaps.  Means
are trapezoidal time averages over contiguous valid intervals and may tolerate
the explicitly reported missing fraction.  No missing point is filled here.
Derivatives are adjacent-sample secants with their own midpoint timestamps;
they never bridge an invalid point or a long timestamp gap.  No additional
filter is applied: velocity output is observational and noise-sensitive.
"""

from __future__ import annotations

from numbers import Integral
import numpy as np


H, K, A, T = range(4)
VERSION = "kinematic-cycle-v0.1"


def _bool_array(value, shape, name):
    arr = np.asarray(value)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if arr.dtype != np.bool_:
        if not np.issubdtype(arr.dtype, np.number) or not np.all(np.isin(arr, [0, 1])):
            raise ValueError(f"{name} must contain booleans or 0/1")
    return arr.astype(bool, copy=True)


def _angle(u, v):
    """Unsigned internal angle; coincident landmarks are invalid, not zero."""
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    good = (nu > 1e-12) & (nv > 1e-12)
    result = np.full(len(u), np.nan)
    dots = np.sum(u[good] * v[good], axis=1) / (nu[good] * nv[good])
    result[good] = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return result


def compute_cycle(t_s, xy, valid, td0, lo, td1, *, ground_y=None,
                  forward_sign=1, knee_imputed=None, min_coverage=0.90,
                  max_interval_s=None):
    """Return ``metrics``, per-metric ``quality``, ``profiles`` and ``metadata``.

    ``xy`` has shape (N, 4, 2); ``valid`` has shape (N, 4).  ``td1`` is an
    inclusive endpoint. ``ground_y`` may be a scalar horizontal belt coordinate
    or N values; absent/invalid ground gives no absolute clearance estimate.
    ``forward_sign`` is +1 for image-right and -1 for image-left forward.
    ``knee_imputed`` marks already repaired/estimated knee samples; this module
    does not repair any. Their fractions remain visible in knee-dependent
    metric quality and do not establish independent anatomical accuracy.

    Default maximum contiguous interval is 1.5 times the median input interval.
    Override ``max_interval_s`` with the acquisition-specific dropout limit for
    very irregular sampling.  A supplied cycle is not evidence of true contact
    or a successful step. All metrics remain conditional on those events.
    """
    t_all = np.asarray(t_s, dtype=float)
    q_all = np.asarray(xy, dtype=float)
    if t_all.ndim != 1 or len(t_all) < 3:
        raise ValueError("t_s must be a one-dimensional array with at least 3 samples")
    if not np.all(np.isfinite(t_all)) or not np.all(np.diff(t_all) > 0):
        raise ValueError("t_s must be finite and strictly increasing")
    if q_all.shape != (len(t_all), 4, 2):
        raise ValueError("xy must have shape (len(t_s), 4, 2), ordered H,K,A,T")
    v_all = _bool_array(valid, (len(t_all), 4), "valid")
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in (td0, lo, td1)):
        raise ValueError("td0, lo, td1 must be integer indices")
    if not (0 <= td0 < lo < td1 < len(t_all)):
        raise ValueError("indices must satisfy 0 <= td0 < lo < td1 < N")
    if forward_sign not in (-1, 1) or isinstance(forward_sign, bool):
        raise ValueError("forward_sign must be -1 or +1")
    if not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if max_interval_s is None:
        max_interval_s = 1.5 * float(np.median(np.diff(t_all)))
    if not np.isfinite(max_interval_s) or max_interval_s <= 0:
        raise ValueError("max_interval_s must be positive and finite")
    imputed_all = (np.zeros(len(t_all), dtype=bool) if knee_imputed is None
                   else _bool_array(knee_imputed, (len(t_all),), "knee_imputed"))
    if ground_y is None:
        ground_all = np.full(len(t_all), np.nan)
    else:
        ground_arr = np.asarray(ground_y, dtype=float)
        if ground_arr.ndim == 0:
            ground_all = np.full(len(t_all), float(ground_arr))
        elif ground_arr.shape == (len(t_all),):
            ground_all = ground_arr
        else:
            raise ValueError("ground_y must be scalar or have shape (len(t_s),)")

    sl = slice(td0, td1 + 1)
    t, q = t_all[sl].copy(), q_all[sl].copy()
    v = v_all[sl] & np.all(np.isfinite(q), axis=2)
    q[~v] = np.nan
    imputed = imputed_all[sl].copy()
    ground = ground_all[sl].copy()
    n, lift = len(t), lo - td0
    dt = np.diff(t)
    adjacent = dt <= max_interval_s * (1 + 1e-12)
    phases = {"cycle": (0, n - 1), "stance": (0, lift), "swing": (lift, n - 1)}
    metrics, quality = {}, {}

    def qinfo(mask, phase, *, knee=False):
        start, end = phases[phase]
        m = mask[start:end + 1]
        d = dt[start:end]
        intervals = m[:-1] & m[1:] & adjacent[start:end]
        cov_time = float(np.sum(d[intervals]) / (t[end] - t[start]))
        imp = imputed[start:end + 1] & m if knee else np.zeros(len(m), dtype=bool)
        return {
            "coverage": float(np.mean(m)), "time_coverage": cov_time,
            "n_samples": int(len(m)), "n_valid_samples": int(np.sum(m)),
            "n_intervals": int(len(d)), "n_valid_intervals": int(np.sum(intervals)),
            "imputed_fraction": float(np.sum(imp) / len(m)),
            "observed_coverage": float(np.sum(m & ~imp) / len(m)),
            "uses_imputed": bool(np.any(imp)), "phase": phase,
        }

    def emit(name, values, mask, unit, reducer, phase="cycle", *, knee=False,
             strict=True, extra=None):
        mask = mask & np.isfinite(values)
        start, end = phases[phase]
        info = qinfo(mask, phase, knee=knee)
        threshold = 1.0 if strict else min_coverage
        eligible = (info["coverage"] + 1e-12 >= threshold and
                    info["time_coverage"] + 1e-12 >= threshold and
                    info["n_valid_intervals"] > 0)
        val = None
        if eligible:
            vals, m = values[start:end + 1], mask[start:end + 1]
            if reducer == "mean":
                keep = m[:-1] & m[1:] & adjacent[start:end]
                d = dt[start:end][keep]
                val = float(np.sum(0.5 * (vals[:-1][keep] + vals[1:][keep]) * d) / np.sum(d))
            else:
                val = float(reducer(vals))
        info.update(valid=bool(eligible), unit=unit,
                    policy="complete_extremum" if strict else "time_weighted_mean",
                    reason=("complete" if eligible and info["time_coverage"] >= 1 - 1e-12
                            else "partial_observation" if eligible
                            else "incomplete_phase" if strict else "insufficient_coverage"))
        if extra:
            info.update(extra)
        metrics[name], quality[name] = val, info

    def point(name, values, mask, index, unit, *, knee=False):
        ok = bool(mask[index] and np.isfinite(values[index]))
        metrics[name] = float(values[index]) if ok else None
        quality[name] = dict(valid=ok, coverage=float(ok), time_coverage=None,
                             unit=unit, policy="event_sample", phase="event",
                             reason="observed_event_sample" if ok else "invalid_event_sample",
                             uses_imputed=bool(knee and imputed[index] and ok),
                             imputed_fraction=float(knee and imputed[index] and ok),
                             observed_coverage=float(ok and not (knee and imputed[index])))

    phase_u = (t - t[0]) / (t[-1] - t[0])
    r = q[:, T] - q[:, H]
    rx, rz = forward_sign * r[:, 0], -r[:, 1]
    toe_z = -q[:, T, 1]
    height = ground - q[:, T, 1]
    limb = np.linalg.norm(r, axis=1)
    knee_angle = _angle(q[:, H] - q[:, K], q[:, A] - q[:, K])
    ankle_angle = _angle(q[:, K] - q[:, A], q[:, T] - q[:, A])
    foot = q[:, T] - q[:, A]
    beta = np.degrees(np.arctan2(rx, r[:, 1]))  # signed angle from downward vertical
    foot_angle = np.degrees(np.arctan2(-foot[:, 1], forward_sign * foot[:, 0]))
    beta[limb <= 1e-12] = np.nan
    foot_angle[np.linalg.norm(foot, axis=1) <= 1e-12] = np.nan
    ht, hka, kat = v[:, H] & v[:, T], v[:, H] & v[:, K] & v[:, A], v[:, K] & v[:, A] & v[:, T]

    for name, val, unit in (
        ("cycle_duration_s", t[-1] - t[0], "s"),
        ("stance_duration_s", t[lift] - t[0], "s"),
        ("swing_duration_s", t[-1] - t[lift], "s"),
        ("duty_factor", (t[lift] - t[0]) / (t[-1] - t[0]), "fraction"),
    ):
        metrics[name] = float(val)
        quality[name] = dict(valid=True, coverage=1.0, time_coverage=1.0, unit=unit,
                             reason="conditional_on_supplied_events", policy="event_timestamps",
                             event_validation_required=True)

    for prefix, angle, mask in (("knee", knee_angle, hka), ("ankle", ankle_angle, kat)):
        for suffix, reducer in (("min", np.min), ("max", np.max), ("rom", np.ptp)):
            emit(f"{prefix}_angle_{suffix}_deg", angle, mask, "deg", reducer, knee=True)
        emit(f"{prefix}_swing_min_deg", angle, mask, "deg", np.min, "swing", knee=True)
        # Lower internal angle means greater flexion. Peak phase is within swing.
        emit(f"{prefix}_flexion_peak_swing_fraction", angle, mask, "fraction",
             lambda a: (t[lift + np.argmin(a)] - t[lift]) / (t[-1] - t[lift]),
             "swing", knee=True)

    emit("excursion_x_px", rx, ht, "px", np.ptp)
    point("toe_liftoff_x_rel_px", rx, ht, lift, "px")
    point("toe_touchdown_x_rel_px", rx, ht, n - 1, "px")
    emit("virtual_length_swing_min_px", limb, ht, "px", np.min, "swing")
    emit("virtual_length_stance_max_px", limb, ht, "px", np.max, "stance")
    emit("virtual_length_stance_mean_px", limb, ht, "px", "mean", "stance", strict=False)
    for event, index in (("liftoff", lift), ("touchdown", n - 1)):
        point(f"virtual_angle_{event}_deg", beta, ht, index, "deg")
        point(f"foot_angle_{event}_deg", foot_angle, v[:, A] & v[:, T], index, "deg")

    emit("toe_height_swing_max_px", height, v[:, T] & np.isfinite(ground), "px", np.max, "swing")
    if ground_y is None:
        quality["toe_height_swing_max_px"]["reason"] = "ground_not_calibrated"
    emit("toe_swing_z_max_px", toe_z, v[:, T], "px", np.max, "swing")
    emit("toe_stance_z_mean_px", toe_z, v[:, T], "px", "mean", "stance", strict=False)
    a, b = metrics["toe_swing_z_max_px"], metrics["toe_stance_z_mean_px"]
    metrics["toe_height_paper_px"] = None if a is None or b is None else float(a - b)
    qa, qb = quality["toe_swing_z_max_px"], quality["toe_stance_z_mean_px"]
    quality["toe_height_paper_px"] = dict(
        valid=metrics["toe_height_paper_px"] is not None,
        coverage=min(qa["coverage"], qb["coverage"]),
        time_coverage=min(qa["time_coverage"], qb["time_coverage"]),
        unit="px", policy="swing_max_minus_time_weighted_stance_mean",
        reason="valid_components" if a is not None and b is not None else "incomplete_components",
        note="Time-weighted stance mean is our sampling-aware definition; not a verified literal paper implementation.",
    )
    emit("toe_height_peak_swing_fraction", toe_z, v[:, T], "fraction",
         lambda a: (t[lift + np.argmax(a)] - t[lift]) / (t[-1] - t[lift]), "swing")
    emit("hip_vertical_excursion_px", -q[:, H, 1], v[:, H], "px", np.ptp)

    vel_ok = v[:-1, T] & v[1:, T] & adjacent
    vx = forward_sign * np.diff(q[:, T, 0]) / dt
    vz = -np.diff(q[:, T, 1]) / dt
    vx[~vel_ok], vz[~vel_ok] = np.nan, np.nan
    speed = np.hypot(vx, vz)
    derivative_meta = dict(noise_sensitive=True, suitable_for_control=False,
                           smoothing="none_added_here", method="adjacent_timestamp_secant")
    for name, vals, reducer in (
        ("toe_swing_upward_velocity_peak_px_s", vz, np.max),
        ("toe_swing_downward_velocity_peak_px_s", -vz, np.max),
        ("toe_swing_speed_peak_px_s", speed, np.max),
    ):
        keep, values, d = vel_ok[lift:], vals[lift:], dt[lift:]
        complete = bool(np.all(keep) and len(keep) > 0)
        metrics[name] = float(reducer(values)) if complete else None
        quality[name] = dict(valid=complete, coverage=float(np.mean(keep)),
                             time_coverage=float(np.sum(d[keep]) / np.sum(d)),
                             unit="px/s", policy="complete_interval_extremum", phase="swing",
                             reason="complete" if complete else "incomplete_phase", **derivative_meta)
    # Upward/downward maxima are signed. A negative value means no motion in that
    # direction was observed; clipping to zero would erase that information.

    profiles = dict(
        time_s=t, cycle_phase=phase_u, toe_rel_x_px=rx, toe_rel_z_px=rz,
        toe_abs_z_px=toe_z, toe_height_px=height, knee_angle_deg=knee_angle,
        ankle_angle_deg=ankle_angle, virtual_length_px=limb, virtual_angle_deg=beta,
        foot_angle_deg=foot_angle, hip_abs_z_px=-q[:, H, 1],
        toe_velocity_time_s=0.5 * (t[:-1] + t[1:]),
        toe_velocity_x_px_s=vx, toe_velocity_z_px_s=vz, toe_speed_px_s=speed,
        knee_imputed=imputed, landmark_valid=v,
    )
    return dict(metrics=metrics, quality=quality, profiles=profiles, metadata=dict(
        version=VERSION, input_landmarks=["hip", "knee", "ankle", "toes"],
        indices=dict(td0=int(td0), lo=int(lo), td1=int(td1)), local_liftoff_index=int(lift),
        units="pixels; seconds; degrees", coordinate_convention="x forward, z up; input y down",
        phase_endpoints="Both phases include their boundary samples; times are not double-counted.",
        forward_sign=int(forward_sign), min_coverage=float(min_coverage),
        max_interval_s=float(max_interval_s), long_interval_count=int(np.sum(~adjacent)),
        knee_imputed_fraction=float(np.mean(imputed)),
        ground_supplied=bool(ground_y is not None),
        ground_calibrated=bool(ground_y is not None and np.all(np.isfinite(ground))),
        beta_definition="atan2(toe_x_forward_minus_hip_x, toe_y_down_minus_hip_y), degrees",
        event_status="externally_supplied_unverified", derivative=derivative_meta,
        peak_ties="first observed maximum/minimum", missing_values="None in metrics; NaN in profiles",
        unavailable_outcomes=["true_drag", "successful_attempt_rate", "ground_reaction_force",
                              "stride_length_without_belt_speed_and_calibration", "3d_kinematics"],
    ))
