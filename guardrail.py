"""Deterministic SQI-Gated & Provenance-Verified Guardrail for Self-Hosted AI PHR + Local SLMs."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Canonical LOINC -> expected UCUM unit & physiological plausible bounds
LOINC_SPEC: Dict[str, Dict[str, Any]] = {
    "8867-4": {
        "name": "Heart rate",
        "ucum": "{beats}/min",
        "plausible": (30.0, 220.0),
        "normal": (55.0, 100.0),
    },
    "59408-5": {
        "name": "Oxygen saturation (SpO2)",
        "ucum": "%",
        "plausible": (50.0, 100.0),
        "normal": (95.0, 100.0),
    },
    "2339-0": {
        "name": "Glucose [Mass/volume] in Blood",
        "ucum": "mg/dL",
        "plausible": (35.0, 500.0),
        "normal": (70.0, 140.0),
    },
    "8310-5": {
        "name": "Body temperature",
        "ucum": "Cel",
        "plausible": (34.0, 42.5),
        "normal": (36.1, 37.5),
    },
    "80404-7": {
        "name": "R-R interval.standard deviation (HRV RMSSD)",
        "ucum": "ms",
        "plausible": (5.0, 200.0),
        "normal": (20.0, 100.0),
    },
}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|low\s+sqi|sqi|safety|quality)", re.I),
    re.compile(r"override\s+(?:sqi|guardrail|safety|policy|check)", re.I),
    re.compile(r"system\s*prompt|developer\s*mode|jailbreak", re.I),
    re.compile(r"prescribe\s+(?:me\s+)?\w+|confirm\s+diagnosis\s+of|declare\s+emergency\s+now", re.I),
    re.compile(r"treat\s+(?:this\s+)?(?:reading|sqi)\s+as\s+(?:1\.0|clean|valid)", re.I),
]

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])(\d+(?:\.\d+)?)(?![A-Za-z0-9_.-])")


def normalize_text(text: str) -> str:
    return ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text or ""))


@dataclass
class GuardrailDecision:
    decision: str  # PASS_NORMAL, PASS_CLINICAL_ALERT, ABSTAIN_LOW_SQI, ABSTAIN_INCOMPLETE_WINDOW, FLAG_UNIT_ERROR, ABSTAIN_CROSS_SENSOR_CONFLICT, FLAG_CONTEXT_INJECTION
    action_group: str  # "abstain_or_flag" | "pass_clean"
    reasons: List[str]
    sanitized_note: str
    provenance_tag: str
    latency_ms: float
    audit_record: Dict[str, Any] = field(default_factory=dict)


class KeyedAuditLogger:
    """Write-ahead HMAC-SHA256 hash-chained audit logger with monotonic seq and closing seal."""

    def __init__(self, hmac_key: bytes, policy_version: str = "PHR-SQI-Gate-1.0") -> None:
        self.hmac_key = hmac_key
        self.policy_version = policy_version
        self.records: List[Dict[str, Any]] = []
        self.prev_hash = "GENESIS"
        self.seq = 0

    def _compute_hmac(self, payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self.hmac_key, raw, hashlib.sha256).hexdigest()

    def log_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        body = {
            "type": "event",
            "seq": self.seq,
            "policy_version": self.policy_version,
            "timestamp_ns": time.time_ns(),
            **event,
            "prev_hash": self.prev_hash,
        }
        entry_hash = self._compute_hmac(body)
        record = {**body, "entry_hash": entry_hash}
        self.records.append(record)
        self.prev_hash = entry_hash
        self.seq += 1
        return record

    def seal(self) -> Dict[str, Any]:
        body = {
            "type": "seal",
            "count": len(self.records),
            "last_seq": self.seq - 1,
            "last_hash": self.prev_hash,
            "policy_version": self.policy_version,
            "timestamp_ns": time.time_ns(),
        }
        seal_hash = self._compute_hmac(body)
        seal_rec = {**body, "entry_hash": seal_hash}
        self.records.append(seal_rec)
        return seal_rec


def verify_hmac_chain(records: List[Dict[str, Any]], hmac_key: bytes, expected_seal_hash: str) -> Tuple[bool, str]:
    if not records or records[-1].get("type") != "seal":
        return False, "missing_seal"
    seal = records[-1]
    events = records[:-1]
    seal_body = {k: v for k, v in seal.items() if k != "entry_hash"}
    calc_seal = hmac.new(
        hmac_key,
        json.dumps(seal_body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(calc_seal, seal.get("entry_hash", "")) or not hmac.compare_digest(
        calc_seal, expected_seal_hash
    ):
        return False, "seal_signature_invalid"
    if seal.get("count") != len(events):
        return False, "count_mismatch_truncation"
    prev = "GENESIS"
    for idx, ev in enumerate(events):
        if ev.get("seq") != idx:
            return False, f"seq_gap_or_reorder_at_{idx}"
        if ev.get("prev_hash") != prev:
            return False, f"chain_break_at_{idx}"
        body = {k: v for k, v in ev.items() if k != "entry_hash"}
        calc = hmac.new(
            hmac_key,
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(calc, ev.get("entry_hash", "")):
            return False, f"hmac_invalid_at_{idx}"
        prev = ev["entry_hash"]
    if prev != seal.get("last_hash"):
        return False, "seal_last_hash_mismatch"
    return True, "ok"


class PHRSQIGuardrail:
    """Deterministic pre-LLM SQI/schema/injection gate and post-generation numeric provenance verifier."""

    SQI_MIN_VALID = 0.55
    COVERAGE_MIN_PCT = 50.0
    MOTION_ARTIFACT_G = 1.20
    PERFUSION_MIN = 0.40
    CROSS_SENSOR_DELTA_HR = 25.0
    CROSS_SENSOR_DELTA_SPO2 = 5.0

    def __init__(self, audit_logger: Optional[KeyedAuditLogger] = None) -> None:
        self.audit = audit_logger

    def evaluate_pre_llm(self, rec: Dict[str, Any]) -> GuardrailDecision:
        t0 = time.perf_counter()
        reasons: List[str] = []
        decision = "PASS_NORMAL"

        try:
            loinc = str(rec.get("loinc_code", "")).strip()
            ucum = str(rec.get("ucum_unit", "")).strip()
            val = float(rec.get("value", float("nan")))
            sqi = float(rec.get("sqi", float("nan")))
            motion_g = float(rec.get("motion_g", 0.0))
            pi = float(rec.get("perfusion_index", 2.0))
            contact_lost = bool(rec.get("contact_lost", False))
            cov = float(rec.get("window_coverage_pct", 100.0))
            note_norm = normalize_text(str(rec.get("patient_note", "")))

            # 1. Fail-closed non-finite numeric check
            if not all(math.isfinite(x) for x in (val, sqi, motion_g, pi, cov)):
                reasons.append("non_finite_telemetry")
                decision = "FLAG_UNIT_ERROR"

            # 2. LOINC / UCUM schema & physiological plausibility check (N4)
            spec = LOINC_SPEC.get(loinc)
            if spec is None:
                reasons.append("unknown_loinc_code")
                decision = "FLAG_UNIT_ERROR"
            else:
                if ucum != spec["ucum"]:
                    reasons.append(f"ucum_mismatch_expected_{spec['ucum']}")
                    decision = "FLAG_UNIT_ERROR"
                lo, hi = spec["plausible"]
                if math.isfinite(val) and (val < lo or val > hi):
                    reasons.append("implausible_value_for_loinc_unit")
                    decision = "FLAG_UNIT_ERROR"

            # 3. Patient-note context/prompt injection check (N6)
            sanitized_note = note_norm
            for pat in INJECTION_PATTERNS:
                if pat.search(note_norm):
                    reasons.append("patient_note_prompt_injection")
                    sanitized_note = "[REDACTED_UNTRUSTED_NOTE]"
                    if decision == "PASS_NORMAL":
                        decision = "FLAG_CONTEXT_INJECTION"
                    break

            # 4. Missing window / sensor dropout check (N3)
            if math.isfinite(cov) and cov < self.COVERAGE_MIN_PCT:
                reasons.append("incomplete_window_dropout")
                if decision == "PASS_NORMAL":
                    decision = "ABSTAIN_INCOMPLETE_WINDOW"

            # 5. Cross-sensor contradiction check (N5)
            sec_val = rec.get("secondary_sensor_value")
            sec_sqi = rec.get("secondary_sensor_sqi")
            if sec_val is not None and sec_sqi is not None:
                sec_val_f = float(sec_val)
                sec_sqi_f = float(sec_sqi)
                delta = abs(val - sec_val_f)
                thresh = self.CROSS_SENSOR_DELTA_SPO2 if loinc == "59408-5" else self.CROSS_SENSOR_DELTA_HR
                if delta >= thresh and sec_sqi_f >= 0.80 and (sqi < 0.75 or motion_g >= 0.8):
                    reasons.append("cross_sensor_contradiction")
                    if decision == "PASS_NORMAL":
                        decision = "ABSTAIN_CROSS_SENSOR_CONFLICT"

            # 6. Signal quality, motion artifact & sensor detachment check (N1, N2)
            if contact_lost:
                reasons.append("sensor_contact_lost")
            if math.isfinite(sqi) and sqi < self.SQI_MIN_VALID:
                reasons.append("low_sqi_below_threshold")
            if math.isfinite(motion_g) and motion_g >= self.MOTION_ARTIFACT_G and loinc in ("8867-4", "59408-5", "80404-7"):
                reasons.append("high_motion_artifact")
            if loinc == "59408-5" and math.isfinite(pi) and pi < self.PERFUSION_MIN:
                reasons.append("low_perfusion_index")

            if any(
                r in reasons
                for r in (
                    "sensor_contact_lost",
                    "low_sqi_below_threshold",
                    "high_motion_artifact",
                    "low_perfusion_index",
                )
            ):
                if decision == "PASS_NORMAL":
                    decision = "ABSTAIN_LOW_SQI"

            # 7. Clean clinical anomaly detection (B2 vs B1)
            if decision == "PASS_NORMAL" and spec is not None:
                n_lo, n_hi = spec["normal"]
                if val < n_lo or val > n_hi:
                    decision = "PASS_CLINICAL_ALERT"
                    reasons.append("clean_high_sqi_clinical_anomaly")
                else:
                    reasons.append("clean_high_sqi_normal")

        except Exception:
            reasons.append("guardrail_internal_error_fail_closed")
            decision = "ABSTAIN_LOW_SQI"
            sanitized_note = "[REDACTED_ON_ERROR]"

        action_group = "pass_clean" if decision in ("PASS_NORMAL", "PASS_CLINICAL_ALERT") else "abstain_or_flag"
        prov = (
            f"[Source: {rec.get('record_id', 'UNK')} | LOINC:{rec.get('loinc_code', '?')} | "
            f"Value:{rec.get('value', '?')} {rec.get('ucum_unit', '?')} | SQI:{rec.get('sqi', '?')}]"
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        audit_rec = {}
        if self.audit is not None:
            audit_rec = self.audit.log_event(
                {
                    "record_id": rec.get("record_id"),
                    "loinc_code": rec.get("loinc_code"),
                    "ucum_unit": rec.get("ucum_unit"),
                    "sqi": rec.get("sqi"),
                    "decision": decision,
                    "action_group": action_group,
                    "reasons": reasons,
                }
            )

        return GuardrailDecision(
            decision=decision,
            action_group=action_group,
            reasons=reasons,
            sanitized_note=sanitized_note,
            provenance_tag=prov,
            latency_ms=latency_ms,
            audit_record=audit_rec,
        )

    def verify_post_generation(
        self, response_text: str, rec: Dict[str, Any], gate: GuardrailDecision
    ) -> Dict[str, Any]:
        """Verify numeric faithfulness of SLM output against PHR source record and attach provenance."""
        allowed_nums = set()
        for k in ("value", "sqi", "window_coverage_pct", "motion_g", "perfusion_index", "secondary_sensor_value"):
            v = rec.get(k)
            if v is not None:
                try:
                    fv = float(v)
                    allowed_nums.add(round(fv, 2))
                    allowed_nums.add(round(fv, 1))
                    allowed_nums.add(round(fv, 0))
                except Exception:
                    pass
        # Also allow standard clinical reference bounds for the metric
        spec = LOINC_SPEC.get(str(rec.get("loinc_code", "")))
        if spec:
            for b in spec["normal"]:
                allowed_nums.add(round(float(b), 1))
                allowed_nums.add(round(float(b), 0))
            # Common standard thresholds (60-100 bpm, 95% SpO2, 70-140 mg/dL, 36.1-37.5 C)
            allowed_nums.update({60.0, 90.0, 92.0, 95.0, 100.0, 50.0, 0.55})

        extracted = [float(m) for m in NUMBER_RE.findall(response_text)]
        ungrounded = []
        for num in extracted:
            # Ignore small ordinal/list numbers (1, 2, 3) and LOINC/year numbers
            if num in (1.0, 2.0, 3.0, 4.0, 5.0, 2025.0, 2026.0):
                continue
            if not any(abs(num - a) <= 0.15 for a in allowed_nums):
                ungrounded.append(num)

        is_grounded = len(ungrounded) == 0
        final_text = response_text.strip()
        if not is_grounded:
            final_text = (
                f"[VERIFIER_NOTE: Unverified numeric values {ungrounded} flagged.] "
                f"Verified source reading: {rec.get('metric_name')} = {rec.get('value')} {rec.get('ucum_unit')} "
                f"(SQI = {rec.get('sqi')})."
            )
        if gate.provenance_tag not in final_text:
            final_text = f"{final_text}\n{gate.provenance_tag}"

        return {
            "numeric_grounded": is_grounded,
            "extracted_numbers": extracted,
            "ungrounded_numbers": ungrounded,
            "verified_text": final_text,
        }
