"""Stage 2: Direct Continuous-Time Yaw Acceleration (r_dot) 2-DOF Bicycle SINDy Library."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.features.base import CandidateLibrary, FeatureMatrix


class YawAccelLibrary(CandidateLibrary):
    """2-DOF bicycle model library for direct continuous-time yaw acceleration ``r_dot(t)``.

    Unlike :class:`PlanarForceLibrary` (which models algebraic ``r(t)`` without ``r``
    in the library), this library targets ``R_DOT`` [rad/s^2] directly and includes
    physical yaw-damping terms ``r``, ``r / v``, and ``r * |r|``.
    """

    name = "yaw_accel"
    REQUIRED_COLS: tuple[str, ...] = ("ROTY", "R_DOT", "G_LAT", "SPEED", "STEERANGLE")

    FEATURE_NAMES: list[str] = [
        "r",
        "r/v",
        "delta",
        "delta*v",
        "delta_dot",
        "ay/v",
        "ay_dot/v",
        "delta*|delta|",
        "ax*delta",
        "thr*delta",
        "brk*delta",
        "r*|r|",
    ]

    LATEX_NAMES: list[str] = [
        r"r",
        r"\frac{r}{v}",
        r"\delta",
        r"\delta v",
        r"\dot{\delta}",
        r"\frac{a_y}{v}",
        r"\frac{\dot{a}_y}{v}",
        r"\delta |\delta|",
        r"a_x \delta",
        r"\mathrm{thr}\cdot \delta",
        r"\mathrm{brk}\cdot \delta",
        r"r |r|",
    ]

    def build(self, df: pd.DataFrame) -> FeatureMatrix:
        """Build the 12-term 2-DOF yaw-acceleration library for ``R_DOT``."""
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for YawAccelLibrary: {missing}")
        if len(df) < 3:
            raise ValueError(f"YawAccelLibrary requires at least 3 rows, got {len(df)}.")

        ax_col = "AX_SPEED" if "AX_SPEED" in df.columns else "G_LON"
        if ax_col not in df.columns:
            raise ValueError("Missing longitudinal acceleration column ('AX_SPEED' or 'G_LON').")

        r = df["ROTY"].to_numpy(dtype=float)
        r_dot = df["R_DOT"].to_numpy(dtype=float)
        v = np.maximum(df["SPEED"].to_numpy(dtype=float), 5.0)
        ay = df["G_LAT"].to_numpy(dtype=float)
        ax = df[ax_col].to_numpy(dtype=float)
        delta = df["STEERANGLE"].to_numpy(dtype=float)
        delta_dot = df["STEER_DOT"].to_numpy(dtype=float) if "STEER_DOT" in df.columns else np.zeros(len(df), dtype=float)
        ay_dot = df["AY_DOT"].to_numpy(dtype=float) if "AY_DOT" in df.columns else np.zeros(len(df), dtype=float)
        thr = (df["THROTTLE"].to_numpy(dtype=float) / 100.0) if "THROTTLE" in df.columns else np.zeros(len(df), dtype=float)
        brk = (df["BRAKE"].to_numpy(dtype=float) / 100.0) if "BRAKE" in df.columns else np.zeros(len(df), dtype=float)

        theta = np.column_stack(
            [
                r,
                r / v,
                delta,
                delta * v,
                delta_dot,
                ay / v,
                ay_dot / v,
                delta * np.abs(delta),
                ax * delta,
                thr * delta,
                brk * delta,
                r * np.abs(r),
            ]
        )

        return FeatureMatrix(
            theta=theta,
            target=r_dot,
            feature_names=list(self.FEATURE_NAMES),
            latex_names=list(self.LATEX_NAMES),
            target_name="r_dot",
        )

    def build_weak_form(
        self,
        df: pd.DataFrame,
        window_frames: int = 10,
        test_power: int = 2,
        kerb_accel_percentile: float = 95.0,
        kerb_accel_threshold_mps2: float | None = None,
    ) -> tuple[FeatureMatrix, float]:
        """Build weak-form SINDy matrices using a smooth polynomial test function ``phi(tau) = tau^p (1-tau)^p``.

        Applies integration by parts over ``[t_i, t_{i+m}]`` with compactly supported
        ``phi(0)=phi(1)=0`` so boundary terms vanish:
        ``-integral phi_dot(t) * r(t) dt = (integral phi(t) * Theta(t) dt) @ xi``.
        Windows containing high-impact kerb strikes (``max |z_ddot| > threshold``) are excluded.
        """
        base = self.build(df)
        t = df["Time"].to_numpy(dtype=float) if "Time" in df.columns else np.arange(len(df), dtype=float) * 0.05
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
        r = df["ROTY"].to_numpy(dtype=float)

        sus_cols = [f"SUS_TRAVEL_{c}" for c in ("LF", "RF", "LR", "RR")]
        if all(col in df.columns for col in sus_cols) and len(df) >= 5:
            acc_list = [
                np.abs(savgol_filter(df[col].to_numpy(dtype=float) * 1e-3, window_length=5, polyorder=3, deriv=2, delta=dt))
                for col in sus_cols
            ]
            max_az = np.max(np.vstack(acc_list), axis=0)
            thr = (
                float(kerb_accel_threshold_mps2)
                if kerb_accel_threshold_mps2 is not None
                else float(np.percentile(max_az, kerb_accel_percentile))
            )
        else:
            max_az = np.zeros(len(df), dtype=float)
            thr = float("inf")

        m = max(4, int(window_frames))
        p = max(2, int(test_power))
        T = m * dt
        tau = np.linspace(0.0, 1.0, m + 1)
        phi = (tau**p) * ((1.0 - tau) ** p)
        phi_dot = (p / T) * (tau ** (p - 1)) * ((1.0 - tau) ** (p - 1)) * (1.0 - 2.0 * tau)
        # Normalize test function so target magnitude stays in physical rad/s scale
        norm_w = float(np.trapezoid(phi, dx=dt))
        phi = phi / norm_w
        phi_dot = phi_dot / norm_w

        n_win = len(df) - m
        if n_win < 1:
            raise ValueError(f"DataFrame too short ({len(df)}) for window_frames={m}.")

        theta_int = np.empty((n_win, base.theta.shape[1]), dtype=float)
        y_int = np.empty(n_win, dtype=float)
        keep = np.ones(n_win, dtype=bool)

        for i in range(n_win):
            if np.max(max_az[i : i + m + 1]) > thr:
                keep[i] = False
            else:
                theta_int[i] = np.trapezoid(phi[:, None] * base.theta[i : i + m + 1], dx=dt, axis=0)
                y_int[i] = -float(np.trapezoid(phi_dot * r[i : i + m + 1], dx=dt))

        return (
            FeatureMatrix(
                theta=theta_int[keep],
                target=y_int[keep],
                feature_names=list(self.FEATURE_NAMES),
                latex_names=list(self.LATEX_NAMES),
                target_name=f"weak_r_dot (poly p={p}, {T:.2f}s)",
            ),
            thr,
        )
