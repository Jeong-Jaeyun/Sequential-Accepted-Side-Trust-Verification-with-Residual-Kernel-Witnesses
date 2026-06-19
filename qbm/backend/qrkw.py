from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from qbm.backend.forensic_features import (
    FORENSIC_DIRECTIONALITY_MODE,
    FORENSIC_EXPECTED_CONTEXT_MODE,
    FORENSIC_FEATURE_SCHEMA_VERSION,
    FORENSIC_REFERENCE_MODE,
    forensic_feature_schema,
)
from qbm.backend.qiskit_qbm import _ResidualForensicBase
from qbm.model import clamp01


def _as_float_matrix(values: object, *, cols: int) -> np.ndarray:
    if not isinstance(values, (list, tuple)):
        return np.empty((0, cols), dtype=float)
    rows: list[list[float]] = []
    for row in values:
        if not isinstance(row, (list, tuple)):
            continue
        coerced = [clamp01(float(v)) for v in list(row)[:cols]]
        if len(coerced) < cols:
            coerced.extend([0.5] * (cols - len(coerced)))
        rows.append(coerced[:cols])
    if not rows:
        return np.empty((0, cols), dtype=float)
    return np.asarray(rows, dtype=float)


class QuantumResidualKernelWitnessScorer(_ResidualForensicBase):
    """
    Quantum Residual Kernel Witness (QRKW).

    QRKW maps compatibility-aligned residual features into a shallow quantum
    feature state and scores a candidate by its top-k quantum-kernel similarity
    to calibrated benign prototype states. The implementation uses exact
    statevectors for the main backend and an optional finite-shot adjustment for
    stress tests.
    """

    def __init__(self, cfg: Mapping[str, float | int | Sequence[float]] | None = None, *, shots: int = 2048) -> None:
        super().__init__(cfg, shots=shots)
        qcfg = dict(cfg or {})
        mode = str(qcfg.get("qrkw_backend_mode", qcfg.get("qiskit_backend_mode", "exact_state"))).strip().lower()
        if mode in {"shot", "aer_shot", "sampled", "shot_noise", "shot_kernel"}:
            self.backend_mode = "shot_kernel"
        else:
            self.backend_mode = "exact_state"
        self.prototype_count = max(1, int(qcfg.get("qrkw_num_prototypes", 32)))
        self.top_k = max(1, int(qcfg.get("qrkw_top_k", 5)))
        self.kernel_power = float(max(0.25, qcfg.get("qrkw_kernel_power", 1.0)))
        self.shot_penalty = float(qcfg.get("qrkw_shot_penalty", qcfg.get("qiskit_shot_penalty", 0.18)))
        self.prototype_selection = str(qcfg.get("qrkw_prototype_selection", "farthest_point")).strip().lower()
        self.model_family = "quantum_residual_kernel_witness"
        self.model_note = "accepted_side_benign_residual_manifold_kernel"
        self.score_name = "quantum_residual_kernel_compatibility"
        self.qbm_backend_name = "qrkw_numpy_statevector_kernel"
        self.uncertainty_mode = "analytic_kernel" if self.backend_mode == "exact_state" else "finite_shot_kernel"
        self.prototype_visible = _as_float_matrix(qcfg.get("qrkw_prototypes"), cols=self.num_visible)
        self.prototype_weights = self._coerce_prototype_weights(qcfg.get("qrkw_prototype_weights"))
        self._prototype_states = self._states_from_visible_matrix(self.prototype_visible)

    def _coerce_prototype_weights(self, values: object) -> np.ndarray:
        n = int(self.prototype_visible.shape[0]) if hasattr(self, "prototype_visible") else 0
        if n <= 0:
            return np.empty((0,), dtype=float)
        if isinstance(values, (list, tuple)):
            out = np.asarray([max(0.0, float(v)) for v in list(values)[:n]], dtype=float)
        else:
            out = np.ones((n,), dtype=float)
        if out.size < n:
            out = np.concatenate([out, np.ones((n - out.size,), dtype=float)])
        out = out[:n]
        if float(out.sum()) <= 0.0:
            out = np.ones((n,), dtype=float)
        return out

    def export_calibration(self) -> dict[str, Any]:
        artifact = super().export_calibration()
        artifact.update(
            {
                "qrkw_backend_mode": self.backend_mode,
                "qrkw_num_prototypes": int(self.prototype_count),
                "qrkw_top_k": int(self.top_k),
                "qrkw_kernel_power": float(self.kernel_power),
                "qrkw_prototype_selection": self.prototype_selection,
                "qrkw_prototypes": self.prototype_visible.tolist(),
                "qrkw_prototype_weights": self.prototype_weights.tolist(),
                "qrkw_model_family": self.model_family,
            }
        )
        return artifact

    def apply_calibration(self, artifact: Mapping[str, Any]) -> None:
        super().apply_calibration(artifact)
        if "qrkw_num_prototypes" in artifact:
            self.prototype_count = max(1, int(artifact.get("qrkw_num_prototypes", self.prototype_count)))
        if "qrkw_top_k" in artifact:
            self.top_k = max(1, int(artifact.get("qrkw_top_k", self.top_k)))
        if "qrkw_kernel_power" in artifact:
            self.kernel_power = float(max(0.25, artifact.get("qrkw_kernel_power", self.kernel_power)))
        if "qrkw_prototype_selection" in artifact:
            self.prototype_selection = str(artifact.get("qrkw_prototype_selection", self.prototype_selection))
        if "qrkw_prototypes" in artifact:
            self.prototype_visible = _as_float_matrix(artifact.get("qrkw_prototypes"), cols=self.num_visible)
        if self.prototype_visible.size == 0:
            self.prototype_visible = self._default_prototype_visible()
        self.prototype_weights = self._coerce_prototype_weights(artifact.get("qrkw_prototype_weights"))
        self._prototype_states = self._states_from_visible_matrix(self.prototype_visible)

    def fit_prototypes_from_records(self, records: Any, *, stage: str = "accepted_only") -> dict[str, Any]:
        if records is None or getattr(records, "empty", False):
            return {
                "qrkw_prototypes": self._default_prototype_visible().tolist(),
                "qrkw_prototype_weights": [1.0],
                "qrkw_prototype_source": "default",
            }

        source = records
        try:
            malicious = source.get("malicious_visible", 0.0).astype(float).fillna(0.0)
            source = source.loc[malicious <= 0].copy()
            if stage == "accepted_only" and "base_accept" in source.columns:
                base_accept = source.get("base_accept", 0.0).astype(float).fillna(0.0)
                source = source.loc[base_accept > 0].copy()
        except Exception:
            source = records

        visible_rows: list[list[float]] = []
        for _, row in source.iterrows():
            signals = dict(row)
            if not self.can_score(signals):
                continue
            _features, visible_values = self.visible_values_from_signals(signals)
            visible_rows.append([clamp01(float(v)) for v in visible_values])

        if not visible_rows:
            prototypes = self._default_prototype_visible()
            weights = np.ones((prototypes.shape[0],), dtype=float)
        else:
            matrix = np.asarray(visible_rows, dtype=float)
            selected = self._select_prototypes(matrix, max_count=self.prototype_count)
            prototypes = matrix[selected, :]
            weights = np.ones((prototypes.shape[0],), dtype=float)

        return {
            "qrkw_prototypes": prototypes.tolist(),
            "qrkw_prototype_weights": weights.tolist(),
            "qrkw_prototype_source": "accepted_benign_calibration",
            "qrkw_prototype_count_fitted": int(prototypes.shape[0]),
            "qrkw_prototype_feature_dim": int(prototypes.shape[1]) if prototypes.ndim == 2 else int(self.num_visible),
        }

    def _default_prototype_visible(self) -> np.ndarray:
        values = []
        for key in self.feature_keys:
            if key == "r_trust_sim_prod":
                values.append(0.92)
            else:
                values.append(0.96)
        return np.asarray([values], dtype=float)

    def _select_prototypes(self, matrix: np.ndarray, *, max_count: int) -> list[int]:
        n = int(matrix.shape[0])
        if n <= max_count:
            return list(range(n))
        center = np.median(matrix, axis=0)
        first = int(np.argmin(np.linalg.norm(matrix - center, axis=1)))
        selected = [first]
        min_dist = np.linalg.norm(matrix - matrix[first], axis=1)
        while len(selected) < max_count:
            next_idx = int(np.argmax(min_dist))
            if next_idx in selected:
                break
            selected.append(next_idx)
            min_dist = np.minimum(min_dist, np.linalg.norm(matrix - matrix[next_idx], axis=1))
        return selected

    def _states_from_visible_matrix(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return np.empty((0, 1 << self.num_visible), dtype=np.complex128)
        return np.asarray([self._state_from_visible(row) for row in matrix], dtype=np.complex128)

    def _state_from_visible(self, visible_values: Sequence[float]) -> np.ndarray:
        values = np.asarray([clamp01(float(v)) for v in visible_values[: self.num_visible]], dtype=float)
        if values.size < self.num_visible:
            values = np.concatenate([values, np.full((self.num_visible - values.size,), 0.5, dtype=float)])

        weights = np.asarray(self.visible_weights, dtype=float)
        weight_scale = weights / max(float(np.mean(weights)), 1.0e-9)
        weight_scale = np.clip(weight_scale, 0.35, 2.50)
        theta = 2.0 * np.arcsin(np.sqrt(values))
        center = ((2.0 * values) - 1.0) * weight_scale
        phase = float(self.input_phase_scale) * math.pi * center

        dim = 1 << self.num_visible
        state = np.empty((dim,), dtype=np.complex128)
        cos_half = np.cos(theta / 2.0)
        sin_half = np.sin(theta / 2.0)
        exp_zero = np.exp(-0.5j * phase)
        exp_one = np.exp(0.5j * phase)

        pair_terms = tuple(self.visible_pair_couplings)
        for basis in range(dim):
            amp = 1.0 + 0.0j
            z_values = [1.0] * self.num_visible
            for idx in range(self.num_visible):
                bit = (basis >> idx) & 1
                if bit:
                    amp *= sin_half[idx] * exp_one[idx]
                    z_values[idx] = -1.0
                else:
                    amp *= cos_half[idx] * exp_zero[idx]
            diag_phase = 0.0
            for left, right, coupling in pair_terms:
                if 0 <= left < self.num_visible and 0 <= right < self.num_visible and left != right:
                    angle = float(coupling) * 0.5 * (center[left] + center[right])
                    diag_phase += -0.5 * angle * z_values[left] * z_values[right]
            if self.layers > 1:
                diag_phase *= float(self.layers)
            state[basis] = amp * np.exp(1.0j * diag_phase)

        norm = float(np.linalg.norm(state))
        if norm <= 0.0:
            state = np.zeros((dim,), dtype=np.complex128)
            state[0] = 1.0 + 0.0j
            return state
        return state / norm

    def _kernel_values(self, visible_values: Sequence[float]) -> np.ndarray:
        if self._prototype_states.size == 0:
            self.prototype_visible = self._default_prototype_visible()
            self.prototype_weights = np.ones((self.prototype_visible.shape[0],), dtype=float)
            self._prototype_states = self._states_from_visible_matrix(self.prototype_visible)
        state = self._state_from_visible(visible_values)
        overlaps = self._prototype_states.conj() @ state
        kernels = np.abs(overlaps) ** 2
        if self.kernel_power != 1.0:
            kernels = np.power(np.clip(kernels, 0.0, 1.0), self.kernel_power)
        return np.clip(kernels.astype(float), 0.0, 1.0)

    def _score_from_kernels(self, kernels: np.ndarray) -> tuple[float, float, float]:
        if kernels.size == 0:
            return 0.0, 0.0, 0.0
        k = min(max(1, int(self.top_k)), int(kernels.size))
        top_idx = np.argsort(kernels)[-k:]
        top_values = kernels[top_idx]
        weights = self.prototype_weights[top_idx] if self.prototype_weights.size >= kernels.size else np.ones((k,), dtype=float)
        if float(weights.sum()) <= 0.0:
            weights = np.ones((k,), dtype=float)
        score = float(np.average(top_values, weights=weights))
        return clamp01(score), float(np.max(kernels)), float(np.mean(kernels))

    def _build_score_map(
        self,
        *,
        features: Mapping[str, float],
        visible_values: Sequence[float],
        kernels: np.ndarray,
    ) -> dict[str, float | str]:
        score_raw, kernel_max, kernel_mean = self._score_from_kernels(kernels)
        shot_penalty_applied = 0.0
        if self.backend_mode == "shot_kernel":
            shot_penalty_applied = float(self.shot_penalty / math.sqrt(max(self.shots, 1)))
            score_adjusted = clamp01(score_raw - shot_penalty_applied)
            shot_std = math.sqrt((score_adjusted * (1.0 - score_adjusted)) / max(self.shots, 1))
            uncertainty_proxy = float(shot_std)
        else:
            score_adjusted = float(score_raw)
            shot_std = float("nan")
            uncertainty_proxy = 0.0

        scores: dict[str, float | str] = {
            "q_score": float(score_adjusted),
            "qbm_score_raw": float(score_raw),
            "qbm_score_adjusted": float(score_adjusted),
            "qbm_backend": self.qbm_backend_name,
            "qbm_backend_label": self.qbm_backend_name,
            "qbm_backend_mode": self.backend_mode,
            "qbm_uncertainty_mode": self.uncertainty_mode,
            "qbm_model_family": self.model_family,
            "qbm_model_note": self.model_note,
            "qbm_score_name": self.score_name,
            "qbm_energy": float(score_raw),
            "qbm_energy_raw": float(score_raw),
            "qbm_energy_adjusted": float(score_adjusted),
            "qbm_energy_std": float(0.0 if self.backend_mode == "exact_state" else shot_std),
            "qbm_uncertainty_proxy": float(uncertainty_proxy),
            "qbm_shot_penalty_applied": float(shot_penalty_applied),
            "qbm_shot_std": float(shot_std),
            "qbm_circuit_depth": float(1 + len(self.visible_pair_couplings) * max(self.layers, 1)),
            "qbm_circuit_size": float((2 * self.num_visible) + (len(self.visible_pair_couplings) * max(self.layers, 1))),
            "qbm_n_qubits": float(self.num_visible),
            "qbm_layers": float(self.layers),
            "qbm_hidden_count": 0.0,
            "qbm_feature_dim": float(len(visible_values)),
            "qbm_pair_coupling_count": float(len(self.visible_pair_couplings)),
            "qbm_visible_pair_weight_count": 0.0,
            "qbm_feature_keys": "|".join(self.feature_keys),
            "qbm_visible_values": "|".join(f"{value:.6f}" for value in visible_values),
            "qbm_required_signal_keys": "|".join(self.REQUIRED_SIGNAL_KEYS),
            "qbm_optional_signal_keys": "|".join(forensic_feature_schema().get("optional_signal_keys", [])),
            "qbm_feature_schema_version": FORENSIC_FEATURE_SCHEMA_VERSION,
            "qbm_feature_set_version": self.feature_set_version,
            "qbm_calibration_version": self.calibration_version,
            "qbm_feature_directionality_mode": FORENSIC_DIRECTIONALITY_MODE,
            "qbm_reference_mode": FORENSIC_REFERENCE_MODE,
            "qbm_expected_context_mode": FORENSIC_EXPECTED_CONTEXT_MODE,
            "qbm_noise_enabled": 1.0 if self.backend_mode == "shot_kernel" else 0.0,
            "qbm_measurement_shots": float(self.shots if self.backend_mode == "shot_kernel" else 0.0),
            "qbm_template_reused": 1.0,
            "qbm_batch_eval_enabled": 1.0,
            "qrkw_score": float(score_adjusted),
            "qrkw_score_raw": float(score_raw),
            "qrkw_kernel_topk_mean": float(score_raw),
            "qrkw_kernel_max": float(kernel_max),
            "qrkw_kernel_mean": float(kernel_mean),
            "qrkw_num_prototypes": float(self.prototype_visible.shape[0]),
            "qrkw_top_k": float(min(max(1, int(self.top_k)), max(int(self.prototype_visible.shape[0]), 1))),
            "qrkw_kernel_power": float(self.kernel_power),
            "qrkw_backend": self.qbm_backend_name,
        }
        for key, value in features.items():
            scores[f"qbm_{key}"] = float(value)
            scores[f"qrkw_{key}"] = float(value)
        return scores

    def score_many(self, signals_batch: Sequence[Mapping[str, Any]]) -> list[dict[str, float | str]]:
        out: list[dict[str, float | str]] = []
        for signals in signals_batch:
            features, visible_values = self.visible_values_from_signals(signals)
            kernels = self._kernel_values(visible_values)
            out.append(self._build_score_map(features=features, visible_values=visible_values, kernels=kernels))
        return out

    def score(self, signals: Mapping[str, Any]) -> dict[str, float | str]:
        return self.score_many([signals])[0]


QRKWScorer = QuantumResidualKernelWitnessScorer
