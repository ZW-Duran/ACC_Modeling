"""Stage 2: Zero-Autoregression 2-DOF Nonlinear Bicycle Model Yaw Dynamics Library."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import CandidateLibrary, FeatureMatrix


class PlanarForceLibrary(CandidateLibrary):
    """Zero-autoregression 2-DOF nonlinear bicycle model library for yaw rate ``r(t)``.

    Eliminates trivial ``r_{k} -> r_{k+1}`` persistence leakage by removing all
    autoregressive ``r`` terms from the candidate library and regressing ``ROTY``
    directly on causal steering inputs, vehicle speed, lateral/longitudinal
    accelerations, and throttle/brake coupling.
    """

    name = "planar_force"
    REQUIRED_COLS: tuple[str, ...] = ("ROTY", "G_LAT", "SPEED", "STEERANGLE")

    FEATURE_NAMES: list[str] = [
        "ay/v",
        "delta*v",
        "delta",
        "delta_dot",
        "ay_dot/v",
        "delta^3",
        "delta*|delta|",
        "ay^3/v",
        "ax*delta",
        "thr*delta",
        "brk*delta",
    ]

    LATEX_NAMES: list[str] = [
        r"\frac{a_y}{v}",
        r"\delta v",
        r"\delta",
        r"\dot{\delta}",
        r"\frac{\dot{a}_y}{v}",
        r"\delta^3",
        r"\delta |\delta|",
        r"\frac{a_y^3}{v}",
        r"a_x \delta",
        r"\mathrm{thr}\cdot \delta",
        r"\mathrm{brk}\cdot \delta",
    ]

    def build(self, df: pd.DataFrame) -> FeatureMatrix:
        """Build the 11-term zero-autoregression 2-DOF bicycle model library for ``r(t)``.

        Parameters
        ----------
        df : pd.DataFrame
            Curated SI telemetry DataFrame of length ``N >= 3`` containing:
            ``ROTY`` [rad/s], ``G_LAT`` [m/s^2], ``SPEED`` [m/s], ``STEERANGLE`` [rad],
            and optional ``STEER_DOT`` [rad/s], ``AY_DOT`` [m/s^3], ``AX_SPEED``/``G_LON`` [m/s^2],
            ``THROTTLE`` [%], ``BRAKE`` [%].

        Returns
        -------
        FeatureMatrix
            Design matrix ``theta`` of shape ``(N, 11)`` and target ``r(t)`` of shape ``(N,)``.
        """
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for PlanarForceLibrary: {missing}")
        if len(df) < 3:
            raise ValueError(f"PlanarForceLibrary requires at least 3 rows, got {len(df)}.")

        ax_col = "AX_SPEED" if "AX_SPEED" in df.columns else "G_LON"
        if ax_col not in df.columns:
            raise ValueError("Missing longitudinal acceleration column ('AX_SPEED' or 'G_LON').")

        r = df["ROTY"].to_numpy(dtype=float)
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
                ay / v,
                delta * v,
                delta,
                delta_dot,
                ay_dot / v,
                delta**3,
                delta * np.abs(delta),
                (ay**3) / v,
                ax * delta,
                thr * delta,
                brk * delta,
            ]
        )

        return FeatureMatrix(
            theta=theta,
            target=r,
            feature_names=list(self.FEATURE_NAMES),
            latex_names=list(self.LATEX_NAMES),
            target_name="r(t)",
        )
