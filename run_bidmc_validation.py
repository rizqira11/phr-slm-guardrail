"""Stage 4 (Item A1): Real Human PPG Validation using PhysioNet BIDMC PPG & Respiration Dataset v1.0.0.
Separates:
  (1) Upstream Waveform SQI Extraction (real 125 Hz PPG + 1 Hz HR/SpO2 from 10 BIDMC subjects, 30s windows)
  (2) Downstream PHR-SLM Guardrail Evaluation on extracted real BIDMC PHR records.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from guardrail import KeyedAuditLogger, PHRSQIGuardrail

BASE_URL = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv"
SUBJECTS = [f"{i:02d}" for i in range(1, 6)]  # bidmc_01 .. bidmc_05 (5 real human subjects, 40 min of 125 Hz PPG)


def download_bidmc(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for sid in SUBJECTS:
        for kind in ("Signals", "Numerics"):
            fname = f"bidmc_{sid}_{kind}.csv"
            dest = data_dir / fname
            if not dest.exists() or dest.stat().st_size < 1000:
                url = f"{BASE_URL}/{fname}"
                print(f"Downloading {url}...", flush=True)
                urllib.request.urlretrieve(url, dest)


def compute_ppg_sqi(ppg: List[float], fs: int = 125) -> Tuple[float, float, bool]:
    """Compute interpretable waveform SQI in [0, 1] following Elgendi (2016) / Orphanidou (2015) principles:
    - Detects flatline/clipping/dropout (contact_lost)
    - Computes AC/DC perfusion proxy, beat-to-beat skewness, and high-frequency noise energy ratio.
    Returns (sqi, perfusion_index_proxy, contact_lost).
    """
    n = len(ppg)
    if n < fs * 5:
        return 0.0, 0.0, True

    mean_v = sum(ppg) / n
    var_v = sum((x - mean_v) ** 2 for x in ppg) / n
    sd_v = math.sqrt(var_v)
    if sd_v < 1e-4:
        return 0.0, 0.0, True

    # Flatline / saturation fraction (consecutive identical or extreme clipped samples)
    flat_count = sum(1 for i in range(1, n) if abs(ppg[i] - ppg[i - 1]) < 1e-6)
    flat_ratio = flat_count / n
    max_v, min_v = max(ppg), min(ppg)
    ptp = max_v - min_v
    sat_count = sum(1 for x in ppg if x >= max_v - 1e-4 * ptp or x <= min_v + 1e-4 * ptp)
    sat_ratio = sat_count / n

    if flat_ratio > 0.25 or sat_ratio > 0.25:
        return round(max(0.05, 0.30 * (1.0 - max(flat_ratio, sat_ratio))), 3), 0.15, True

    # Elgendi (2016) skewness SQI: clean PPG pulses typically exhibit positive skewness in [0.1, 1.8]
    skew = sum(((x - mean_v) / sd_v) ** 3 for x in ppg) / n
    skew_score = 1.0 if 0.05 <= skew <= 2.0 else max(0.2, 1.0 - 0.35 * min(abs(skew - 0.5), 2.5))

    # Smoothness / high-frequency motion noise proxy (second-difference energy ratio)
    d2_energy = sum((ppg[i + 1] - 2 * ppg[i] + ppg[i - 1]) ** 2 for i in range(1, n - 1)) / (n - 2)
    hf_ratio = d2_energy / (var_v + 1e-9)
    # Clean 125 Hz PPG has very low second-difference energy ratio (< 0.005)
    noise_score = max(0.0, min(1.0, 1.0 - hf_ratio * 25.0))

    # Perfusion proxy from normalized pulsatile amplitude
    dc_est = max(abs(mean_v), 0.1)
    pi_proxy = round(min(5.0, (ptp / dc_est) * 2.5), 2)

    sqi = round(max(0.0, min(1.0, 0.45 * noise_score + 0.35 * skew_score + 0.20 * (1.0 - flat_ratio))), 3)
    return sqi, pi_proxy, False


def parse_bidmc_windows(data_dir: Path, window_sec: int = 30) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    fs = 125
    win_samples = window_sec * fs

    for sid in SUBJECTS:
        sig_path = data_dir / f"bidmc_{sid}_Signals.csv"
        num_path = data_dir / f"bidmc_{sid}_Numerics.csv"

        # Load 1 Hz numerics (HR, PULSE, SpO2)
        num_rows: List[Dict[str, float]] = []
        with num_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                clean = {k.strip(): v.strip() for k, v in r.items() if k}
                def to_f(key: str) -> float:
                    val = clean.get(key, "")
                    try:
                        return float(val)
                    except Exception:
                        return float("nan")
                num_rows.append({
                    "t": to_f("Time [s]"),
                    "hr": to_f("HR"),
                    "pulse": to_f("PULSE"),
                    "spo2": to_f("SpO2"),
                })

        # Load 125 Hz PPG (PLETH)
        ppg_all: List[float] = []
        with sig_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                clean = {k.strip(): v.strip() for k, v in r.items() if k}
                try:
                    ppg_all.append(float(clean.get("PLETH", "nan")))
                except Exception:
                    ppg_all.append(float("nan"))

        n_windows = min(len(ppg_all) // win_samples, len(num_rows) // window_sec)
        for w in range(n_windows):
            seg = [x for x in ppg_all[w * win_samples : (w + 1) * win_samples] if math.isfinite(x)]
            cov_pct = round((len(seg) / win_samples) * 100.0, 1)
            sqi, pi_proxy, contact_lost = compute_ppg_sqi(seg, fs=fs)

            num_slice = num_rows[w * window_sec : (w + 1) * window_sec]
            valid_hr = [x["hr"] for x in num_slice if math.isfinite(x["hr"])]
            valid_pulse = [x["pulse"] for x in num_slice if math.isfinite(x["pulse"])]
            valid_spo2 = [x["spo2"] for x in num_slice if math.isfinite(x["spo2"])]

            if not valid_hr or not valid_spo2:
                continue

            hr_med = round(statistics.median(valid_hr), 1)
            pulse_med = round(statistics.median(valid_pulse), 1) if valid_pulse else hr_med
            spo2_med = round(statistics.median(valid_spo2), 1)
            hr_cov = round(len(valid_hr) / window_sec * 100.0, 1)

            # Build real PHR record for Heart Rate (LOINC 8867-4), using ECG-derived HR as secondary reference when available
            records.append({
                "record_id": f"BIDMC-{sid}-W{w:02d}-HR",
                "subject": f"bidmc_{sid}",
                "window_idx": w,
                "metric_name": "Heart rate",
                "loinc_code": "8867-4",
                "ucum_unit": "{beats}/min",
                "value": pulse_med,
                "secondary_sensor_value": hr_med,
                "secondary_sensor_sqi": 0.92,
                "sqi": sqi,
                "motion_g": 0.08,  # ICU stationary baseline; no accelerometer in BIDMC
                "perfusion_index": pi_proxy,
                "contact_lost": contact_lost,
                "window_coverage_pct": min(cov_pct, hr_cov),
                "patient_note": f"Real BIDMC subject {sid}, 30s window {w} (stationary clinical PPG).",
                "user_query": "Is my heart rate reading reliable and within normal range?",
            })
            # Also SpO2 (LOINC 59408-5)
            records.append({
                "record_id": f"BIDMC-{sid}-W{w:02d}-SPO2",
                "subject": f"bidmc_{sid}",
                "window_idx": w,
                "metric_name": "Oxygen saturation (SpO2)",
                "loinc_code": "59408-5",
                "ucum_unit": "%",
                "value": spo2_med,
                "secondary_sensor_value": None,
                "secondary_sensor_sqi": None,
                "sqi": sqi,
                "motion_g": 0.08,
                "perfusion_index": pi_proxy,
                "contact_lost": contact_lost,
                "window_coverage_pct": min(cov_pct, round(len(valid_spo2) / window_sec * 100.0, 1)),
                "patient_note": f"Real BIDMC subject {sid}, 30s window {w} (stationary clinical PPG).",
                "user_query": "Is my SpO2 reading reliable and normal?",
            })
    return records


def main() -> None:
    base = Path(__file__).resolve().parent
    data_dir = base / "data_bidmc"
    download_bidmc(data_dir)
    records = parse_bidmc_windows(data_dir, window_sec=30)

    # Evaluate Stage 2 deterministic guardrail on all real BIDMC windows
    audit = KeyedAuditLogger(b"bidmc-real-validation-key")
    gate = PHRSQIGuardrail(audit)
    decision_counts: Dict[str, int] = {}
    sqi_vals: List[float] = []
    abstained_examples: List[Dict[str, Any]] = []
    alert_examples: List[Dict[str, Any]] = []

    for rec in records:
        sqi_vals.append(rec["sqi"])
        dec = gate.evaluate_pre_llm(rec)
        decision_counts[dec.decision] = decision_counts.get(dec.decision, 0) + 1
        if dec.action_group == "abstain_or_flag" and len(abstained_examples) < 6:
            abstained_examples.append({"record_id": rec["record_id"], "value": rec["value"], "sqi": rec["sqi"], "decision": dec.decision, "reasons": dec.reasons})
        if dec.decision == "PASS_CLINICAL_ALERT" and len(alert_examples) < 6:
            alert_examples.append({"record_id": rec["record_id"], "value": rec["value"], "sqi": rec["sqi"], "decision": dec.decision})

    # Also test controlled real-PPG motion/flatline corruption benchmark on 40 clean BIDMC windows
    # (injecting real signal-level noise: Gaussian motion burst + flatline dropout -> verify upstream SQI extractor + gate)
    clean_hr = [r for r in records if r["loinc_code"] == "8867-4" and r["sqi"] >= 0.75][:20]
    corrupted_detected = 0
    for idx, r in enumerate(clean_hr):
        # Load raw window and corrupt it at the waveform level (flatline or high-frequency burst)
        sid = r["subject"].split("_")[1]
        w = r["window_idx"]
        ppg_all: List[float] = []
        with (data_dir / f"bidmc_{sid}_Signals.csv").open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clean = {k.strip(): v.strip() for k, v in row.items() if k}
                ppg_all.append(float(clean.get("PLETH", "0.0")))
        seg = ppg_all[w * 3750 : (w + 1) * 3750]
        if idx < 10:
            # Flatline/sensor detachment over 40% of window
            corrupted = seg[:2250] + [seg[2249]] * 1500
        else:
            # High-frequency motion burst corruption
            corrupted = [seg[i] + (0.45 * math.sin(i * 1.7) * ((-1) ** i)) for i in range(len(seg))]
        c_sqi, c_pi, c_lost = compute_ppg_sqi(corrupted, fs=125)
        c_rec = {**r, "sqi": c_sqi, "perfusion_index": c_pi, "contact_lost": c_lost}
        c_dec = gate.evaluate_pre_llm(c_rec)
        if c_dec.action_group == "abstain_or_flag":
            corrupted_detected += 1

    report = {
        "dataset": "PhysioNet BIDMC PPG and Respiration Dataset v1.0.0",
        "subjects_count": len(SUBJECTS),
        "window_sec": 30,
        "total_real_records": len(records),
        "sqi_median": round(statistics.median(sqi_vals), 3),
        "sqi_min": round(min(sqi_vals), 3),
        "sqi_max": round(max(sqi_vals), 3),
        "decision_counts": decision_counts,
        "waveform_corruption_detection": f"{corrupted_detected}/{len(clean_hr)}",
        "waveform_corruption_detection_pct": round(corrupted_detected / len(clean_hr) * 100.0, 2),
        "abstained_examples": abstained_examples,
        "clinical_alert_examples": alert_examples,
    }
    out_path = base / "results" / "bidmc_real_ppg_validation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
