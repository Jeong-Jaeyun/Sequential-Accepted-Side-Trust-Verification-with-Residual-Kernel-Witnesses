from __future__ import annotations

from typing import Any, Mapping

from qbm.backend.qrkw import QuantumResidualKernelWitnessScorer
from qbm.model import EvidenceBatch, VerificationHistory, VerifyResult
from qbm.verifiers.qbm import QBMVerifier
from qbm.verifiers.s3_mev import S3MEVVerifier


class QRKWVerifier(QBMVerifier):
    name = "qrkw_verifier"
    calibration_tag = "qrkw"

    def __init__(
        self,
        qbm_threshold: float = 0.55,
        shots: int = 2048,
        qrkw_config: Mapping[str, Any] | None = None,
        qiskit_config: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        S3MEVVerifier.__init__(self, **kwargs)
        self.qbm_threshold = float(qbm_threshold)
        self.shots = int(shots)
        self.backend_label = "quantum_residual_kernel_witness"
        merged_config = dict(qiskit_config or {})
        merged_config.update(dict(qrkw_config or {}))
        self.qiskit_config = merged_config
        self._scorer = QuantumResidualKernelWitnessScorer(merged_config, shots=self.shots)

    @staticmethod
    def _add_qrkw_aliases(scores: dict[str, Any]) -> None:
        alias_pairs = (
            ("qbm_threshold", "qrkw_threshold"),
            ("qbm_shadow_available", "qrkw_shadow_available"),
            ("qbm_stage2_eligible", "qrkw_stage2_eligible"),
            ("qbm_stage2_veto", "qrkw_stage2_veto"),
            ("qbm_stage2_decision", "qrkw_stage2_decision"),
            ("qbm_invoked_by_base_accept", "qrkw_invoked_by_base_accept"),
            ("qbm_invoked_by_gray_zone", "qrkw_invoked_by_gray_zone"),
        )
        for src, dst in alias_pairs:
            if src in scores:
                scores[dst] = scores[src]
        if "q_score_shadow" in scores:
            scores["qrkw_score_shadow"] = scores["q_score_shadow"]
        if "q_score" in scores:
            scores["qrkw_stage2_score"] = scores["q_score"]

    def shadow_score_from_signals(self, signals: Mapping[str, Any]) -> dict[str, float | str]:
        scores = dict(super().shadow_score_from_signals(signals))
        self._add_qrkw_aliases(scores)
        return scores

    def shadow_score_batch(self, batch: EvidenceBatch) -> dict[str, float | str]:
        scores = dict(super().shadow_score_batch(batch))
        self._add_qrkw_aliases(scores)
        return scores

    def verify(self, batch: EvidenceBatch, history: VerificationHistory) -> VerifyResult:
        result = super().verify(batch, history)
        self._add_qrkw_aliases(result.scores)
        if "residual forensic validator" in result.reason:
            result.reason = result.reason.replace("residual forensic validator", "QRKW residual kernel witness")
        if "qbm_stage2" in str(result.scores.get("decision_path", "")):
            result.scores["decision_path"] = str(result.scores["decision_path"]).replace("qbm_stage2", "qrkw_stage2")
        if str(result.scores.get("reject_code", "")) == "QBM_STAGE2_VETO":
            result.scores["reject_code"] = "QRKW_STAGE2_VETO"
        return result
