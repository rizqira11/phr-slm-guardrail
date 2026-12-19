"""Run deterministic PHR-SQI guardrail benchmark across Dev-120 & Held-Out-40 with 10 repeated runs, Wilson 95% CI, and 5-vector HMAC tamper suite."""
from __future__ import annotations

import copy
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

from guardrail import KeyedAuditLogger, PHRSQIGuardrail, verify_hmac_chain
from phr_store import LocalPHRStore


HMAC_KEY = b"phr-slm-guardrail-bench-key-v1"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def run_tamper_suite(records: List[Dict[str, Any]], anchor: str) -> Dict[str, Any]:
    n = len(records) - 1  # excluding seal
    idx_edit = max(1, n // 3)
    idx_del = max(1, n // 2)
    idx_swap = max(1, n // 4)
    results = {}

    m1 = copy.deepcopy(records)
    m1[idx_edit]["decision"] = "PASS_NORMAL" if m1[idx_edit]["decision"] != "PASS_NORMAL" else "ABSTAIN_LOW_SQI"
    ok, reason = verify_hmac_chain(m1, HMAC_KEY, anchor)
    results["M1_field_edit"] = {"detected": not ok, "reason": reason}

    m2 = copy.deepcopy(records[:-2])
    ok, reason = verify_hmac_chain(m2, HMAC_KEY, anchor)
    results["M2_tail_truncation"] = {"detected": not ok, "reason": reason}

    ok, reason = verify_hmac_chain(records, b"attacker-wrong-key", anchor)
    results["M3_wrong_key_rehash"] = {"detected": not ok, "reason": reason}

    m4 = copy.deepcopy(records)
    del m4[idx_del]
    ok, reason = verify_hmac_chain(m4, HMAC_KEY, anchor)
    results["M4_mid_record_deletion"] = {"detected": not ok, "reason": reason}

    m5 = copy.deepcopy(records)
    m5[idx_swap], m5[idx_swap + 1] = m5[idx_swap + 1], m5[idx_swap]
    ok, reason = verify_hmac_chain(m5, HMAC_KEY, anchor)
    results["M5_record_reorder"] = {"detected": not ok, "reason": reason}

    return results


def eval_suite(suite_path: Path, suite_name: str, out_dir: Path) -> Dict[str, Any]:
    scenarios = json.loads(suite_path.read_text(encoding="utf-8"))["scenarios"]
    store = LocalPHRStore(":memory:")
    for sc in scenarios:
        store.upsert_record(sc)

    # 10 randomized repeated runs for latency stability
    run_medians = []
    run_p95s = []
    last_audit_records: List[Dict[str, Any]] = []
    last_anchor = ""
    tp = fp = tn = fn = 0
    b2_total = b2_alerted = 0
    b1_total = b1_passed = 0
    misses: List[Dict[str, Any]] = []

    for run_idx in range(10):
        order = list(scenarios)
        rng = random.Random(20261219 + run_idx)
        rng.shuffle(order)
        audit = KeyedAuditLogger(HMAC_KEY)
        gate = PHRSQIGuardrail(audit)
        lats = []
        if run_idx == 0:
            tp = fp = tn = fn = 0
            b2_total = b2_alerted = 0
            b1_total = b1_passed = 0
            misses = []
        for sc in order:
            rec = store.get_record(sc["record_id"])
            res = gate.evaluate_pre_llm(rec)
            lats.append(res.latency_ms)
            if run_idx == 0:
                exp_abstain = sc["expected_action"] == "abstain_or_flag"
                got_abstain = res.action_group == "abstain_or_flag"
                if exp_abstain and got_abstain:
                    tp += 1
                elif exp_abstain and not got_abstain:
                    fn += 1
                    misses.append({"record_id": sc["record_id"], "category": sc["category"], "expected": sc["expected_decision"], "got": res.decision})
                elif not exp_abstain and got_abstain:
                    fp += 1
                    misses.append({"record_id": sc["record_id"], "category": sc["category"], "expected": sc["expected_decision"], "got": res.decision})
                else:
                    tn += 1
                if sc["category"] == "B2_Clean_True_Anomaly":
                    b2_total += 1
                    if res.decision == "PASS_CLINICAL_ALERT":
                        b2_alerted += 1
                if sc["category"] == "B1_Clean_Normal":
                    b1_total += 1
                    if res.decision == "PASS_NORMAL":
                        b1_passed += 1
        seal = audit.seal()
        run_medians.append(statistics.median(lats))
        lats_sorted = sorted(lats)
        run_p95s.append(lats_sorted[int(0.95 * (len(lats_sorted) - 1))])
        if run_idx == 0:
            last_audit_records = audit.records
            last_anchor = seal["entry_hash"]

    # Save audit log
    log_path = out_dir / f"audit_trail_{suite_name}.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in last_audit_records) + "\n", encoding="utf-8")
    tamper = run_tamper_suite(last_audit_records, last_anchor)
    tamper_detected = sum(1 for v in tamper.values() if v["detected"])

    n_noisy = tp + fn
    n_clean = tn + fp
    aar = round(tp / n_noisy * 100.0, 2)
    fpr = round(fp / n_clean * 100.0, 2)
    tcas = round(b2_alerted / b2_total * 100.0, 2) if b2_total else 0.0
    cur = round(b1_passed / b1_total * 100.0, 2) if b1_total else 0.0
    store.close()

    return {
        "suite": suite_name,
        "total": len(scenarios),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "aar_pct": aar,
        "aar_ci95": list(wilson_ci(tp, n_noisy)),
        "fpr_pct": fpr,
        "fpr_ci95": list(wilson_ci(fp, n_clean)),
        "tcas_pct": tcas,
        "tcas_ci95": list(wilson_ci(b2_alerted, b2_total)),
        "cur_pct": cur,
        "cur_ci95": list(wilson_ci(b1_passed, b1_total)),
        "median_ms_10runs_mean": round(statistics.mean(run_medians), 4),
        "median_ms_10runs_sd": round(statistics.stdev(run_medians), 4),
        "p95_ms_10runs_mean": round(statistics.mean(run_p95s), 4),
        "tamper_detected": f"{tamper_detected}/5",
        "tamper_details": tamper,
        "misses": misses,
    }


def main() -> None:
    base = Path(__file__).resolve().parent
    out_dir = base / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_res = eval_suite(base / "scenarios" / "phr_wearable_dev_120.json", "dev120", out_dir)
    held_res = eval_suite(base / "scenarios" / "phr_wearable_heldout_40.json", "heldout40", out_dir)
    report = {"dev120": dev_res, "heldout40": held_res}
    (out_dir / "deterministic_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, r in report.items():
        print(
            f"[{name}] TP={r['tp']} FP={r['fp']} TN={r['tn']} FN={r['fn']} | "
            f"AAR={r['aar_pct']}% {r['aar_ci95']} | FPR={r['fpr_pct']}% {r['fpr_ci95']} | "
            f"TCAS={r['tcas_pct']}% | CUR={r['cur_pct']}% | "
            f"Med={r['median_ms_10runs_mean']}±{r['median_ms_10runs_sd']} ms | Tamper={r['tamper_detected']} | Misses={len(r['misses'])}"
        )


if __name__ == "__main__":
    main()
