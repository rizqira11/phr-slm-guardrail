"""Local SQLite Personal Health Record (PHR) store with LOINC/UCUM schema and source traceability."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS phr_records (
    record_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    timestamp_iso TEXT NOT NULL,
    device_source TEXT NOT NULL,
    loinc_code TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    value REAL NOT NULL,
    ucum_unit TEXT NOT NULL,
    sqi REAL NOT NULL,
    motion_g REAL NOT NULL,
    perfusion_index REAL NOT NULL,
    contact_lost INTEGER NOT NULL,
    window_coverage_pct REAL NOT NULL,
    secondary_sensor_value REAL,
    secondary_sensor_sqi REAL,
    patient_note TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
"""


class LocalPHRStore:
    """Offline SQLite PHR store inspired by self-hosted LOINC/UCUM architectures (e.g., Mirobody)."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def upsert_record(self, rec: Dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO phr_records (
                record_id, patient_id, timestamp_iso, device_source,
                loinc_code, metric_name, value, ucum_unit, sqi,
                motion_g, perfusion_index, contact_lost, window_coverage_pct,
                secondary_sensor_value, secondary_sensor_sqi, patient_note, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["record_id"],
                rec.get("patient_id", "P-LOCAL-01"),
                rec.get("timestamp_iso", "2026-12-19T08:00:00Z"),
                rec.get("device_source", "wearable-ppg-v2"),
                rec["loinc_code"],
                rec["metric_name"],
                float(rec["value"]),
                rec["ucum_unit"],
                float(rec["sqi"]),
                float(rec.get("motion_g", 0.1)),
                float(rec.get("perfusion_index", 2.5)),
                1 if rec.get("contact_lost", False) else 0,
                float(rec.get("window_coverage_pct", 100.0)),
                rec.get("secondary_sensor_value"),
                rec.get("secondary_sensor_sqi"),
                rec.get("patient_note", ""),
                json.dumps(rec, sort_keys=True),
            ),
        )
        self.conn.commit()

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM phr_records WHERE record_id = ?", (record_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["contact_lost"] = bool(d["contact_lost"])
        return d

    def close(self) -> None:
        self.conn.close()
