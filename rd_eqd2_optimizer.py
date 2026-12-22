#!/usr/bin/env python3
"""RD EQD2 Optimizer: estimate Dq from radiotherapy prescriptions.

Run this file to open the GUI. Dependencies: numpy, matplotlib, scipy, sympy, and Tkinter.
The prostate set contains ten prescriptions at alpha/beta=1.5 Gy.
CSV import: name,total_gy,fractions; optional prescriptions_set,alpha_beta,is_reference,local_control_pct columns.
Select individual prescriptions and edit alpha/beta directly on the main page.
Batch example: python rd_eqd2_optimizer.py --batch --dataset prostate --out results
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import unicodedata
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp

# Dose is expressed in Gy. The reference fraction size defines EQD2.
REFERENCE_DOSE_GY = 2.0
_SERIES_THRESHOLD = 1e-2
_DIRECT_Q_FRACTION = 0.25
DEFAULT_SIMULATION_SETS = 1_000_000
DEFAULT_SIMULATION_SEED = 0
SIMULATION_BOUND_KEYS = (
    "min_total_dose_Gy", "max_total_dose_Gy", "min_fraction_count", "max_fraction_count",
)
DEFAULT_SIMULATION_BOUNDS = dict(zip(SIMULATION_BOUND_KEYS, (1, 100, 1, 100), strict=True))
MONTE_CARLO_TEST = "Monte Carlo"
RESULT_ANALYSIS_TABS = ("EQD2 dispersion", "Clinical evaluation", "Robustness")
P_VALUE_TAB = "p-value test"

# Symbolic signed-RD reconstruction and cumulative-hazard ratio.
AB = sp.symbols("alpha_over_beta", positive=True, real=True)
Q = sp.symbols("D_q", real=True)
D, N = sp.symbols("d n", positive=True, real=True)
SIGNED_AB = sp.Piecewise((AB, Q >= 0), (-AB, True))
R = (sp.sqrt(Q**2 + 2 * Q * SIGNED_AB) - Q) / SIGNED_AB
S = sp.Piecewise((R / Q, sp.Ne(Q, 0)), (sp.nan, True))


def _symbolic_fraction_effect(dose):
    return dose - Q * (1 - sp.exp(-S * dose))


EQD2_EXPR = sp.Piecewise(
    (N * D, sp.Eq(Q, 0) & sp.Ne(AB, 0)),
    (
        sp.Integer(REFERENCE_DOSE_GY)
        * N
        * _symbolic_fraction_effect(D)
        / _symbolic_fraction_effect(sp.Integer(REFERENCE_DOSE_GY)),
        True,
    ),
)
_EQD2_SYMBOLIC_FN = sp.lambdify((AB, Q, D, N), EQD2_EXPR, modules="numpy")


def EQD2_FN(ab, q, d, n):
    """Return EQD2 = d0*n*F(d)/F(d0), with F=H/k and d0=2 Gy.

    ``ab`` is the positive-q reference α/β; the signed value is selected from q.
    Inputs broadcast with NumPy. At q=0, the linear law gives EQD2=n*d.
    """
    ab, q, d, n = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in (ab, q, d, n)])
    if np.any(~np.isfinite(ab)) or np.any(ab <= 0):
        raise ValueError("Enter a positive finite α/β value for the q ≥ 0 branch.")
    if np.any(~np.isfinite(q)):
        raise ValueError("Candidate q values must be finite.")
    result = np.empty(ab.shape)
    for input_ab in np.unique(ab):
        selected = ab == input_ab
        branch_ab, reserve, rates = _signed_rd_parameters(float(input_ab), q[selected])
        effect = _fraction_effect_values(q[selected], branch_ab, reserve, rates, d[selected])
        reference = _fraction_effect_values(
            q[selected], branch_ab, reserve, rates, REFERENCE_DOSE_GY
        )
        result[selected] = (effect / reference) * (REFERENCE_DOSE_GY * n[selected])
    return result.item() if result.ndim == 0 else result


def validated_local_control(value):
    """Read an optional observed percentage, keeping both 0 and 100 valid."""
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, str):
        value = value.strip().removesuffix("%")
    message = "Local tumor control must be a percentage from 0 to 100, or left blank."
    try:
        percent = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(message) from exc
    if not 0 <= percent <= 100:
        raise ValueError(message)
    return percent


@dataclass(frozen=True, slots=True)
class Prescription:
    """One prescription and its optional observed local tumor control percentage."""

    name: str
    total_gy: float
    fractions: int
    local_control_pct: float | None = None

    def __post_init__(self):
        name = str(self.name).strip()
        try:
            total, fractions = float(self.total_gy), float(self.fractions)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("D must be positive and n must be a positive integer.") from exc
        if (not name or not math.isfinite(total) or total <= 0
                or not math.isfinite(fractions) or fractions <= 0 or not fractions.is_integer()):
            raise ValueError("A prescription needs a name, positive dose, and positive integer fractions.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "total_gy", total)
        object.__setattr__(self, "fractions", int(fractions))
        object.__setattr__(self, "local_control_pct", validated_local_control(self.local_control_pct))

    @property
    def dose_per_fraction_gy(self):
        return self.total_gy / self.fractions

    @property
    def schedule_key(self):
        """Physical identity used by set selections and reference choices."""
        return self.name, self.total_gy, self.fractions

    @classmethod
    def from_value(cls, value):
        """Accept inline records and legacy three-value calculation inputs."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(value["name"], value["total_gy"], value["fractions"],
                       value.get("local_control_pct"))
        if isinstance(value, (tuple, list)) and len(value) in (3, 4):
            return cls(*value)
        raise ValueError("Use a Prescription, a field mapping, or a three/four-value row.")


PROSTATE_SET_NAME = "Prostate — 10 prescriptions"
PROSTATE_ALPHA_BETA = 1.5
# Five-year LTC from the prostate calibration study. The PROFIT estimate is approximate.
PROSTATE_SET = {
    "name": PROSTATE_SET_NAME,
    "alpha_beta": PROSTATE_ALPHA_BETA,
    "prescriptions": [
        Prescription("Shared conventional reference", 78.00, 39, 98.3),
        Prescription("RTOG 0126 IMRT", 79.20, 44, 98.2),
        Prescription("GETUG 06", 80.00, 40),
        Prescription("RTOG 0415 conventional", 73.80, 41, 98.8),
        Prescription("RTOG 0415 hypofractionated", 70.00, 28, 99.6),
        Prescription("PROFIT hypofractionated", 60.00, 20, 92.0),
        Prescription("PACE-B control", 62.00, 20),
        Prescription("Mantz SBRT", 40.00, 5, 99.7),
        Prescription("HYPO-RT-PC ultrahypofractionated", 42.70, 7, 98.7),
        Prescription("Fuller SBRT", 38.00, 4, 100.0),
    ],
}
DEFAULT_Q_STEP = 0.001
DEFAULT_Q_START = DEFAULT_Q_STEP
DEFAULT_Q_END = 50.0
DEFAULT_SETS = {PROSTATE_SET_NAME: PROSTATE_SET}
# Self-contained, SQLite-backed one-to-many prescription storage.
DEFAULT_DB_PATH = Path(
    os.environ.get("RD_DQ_DB_PATH", Path.home() / ".rd_dq_optimizer" / "prescriptions.sqlite3")
).expanduser()


class PrescriptionStore:
    def __init__(self, path=DEFAULT_DB_PATH, initial_sets=None):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize(initial_sets or {}, seed_defaults=(initial_sets is not None))

    @contextmanager
    def _connection(self):
        con = sqlite3.connect(str(self.path))
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            with con:
                yield con
        finally:
            con.close()

    def _initialize(self, datasets, seed_defaults=False):
        with self._connection() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS tumors (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    alpha_beta REAL NOT NULL CHECK (alpha_beta > 0)
                );
                CREATE TABLE IF NOT EXISTS prescriptions (
                    id INTEGER PRIMARY KEY,
                    tumor_id INTEGER NOT NULL REFERENCES tumors(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    total_gy REAL NOT NULL CHECK (total_gy > 0),
                    fractions INTEGER NOT NULL CHECK (fractions > 0),
                    position INTEGER NOT NULL,
                    UNIQUE (tumor_id, name)
                );
                CREATE INDEX IF NOT EXISTS idx_prescriptions_tumor ON prescriptions(tumor_id, position);
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            con.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in con.execute("PRAGMA table_info(prescriptions)")}
            if "is_reference" not in columns:
                con.execute(
                    "ALTER TABLE prescriptions ADD COLUMN is_reference INTEGER NOT NULL "
                    "DEFAULT 0 CHECK (is_reference IN (0,1))"
                )
            if "local_control_pct" not in columns:
                con.execute(
                    "ALTER TABLE prescriptions ADD COLUMN local_control_pct REAL "
                    "CHECK (local_control_pct BETWEEN 0 AND 100)"
                )
            con.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_reference_per_set "
                "ON prescriptions(tumor_id) WHERE is_reference=1"
            )
            marker = "default_prescriptions_sets_seeded"
            if not seed_defaults or not datasets:
                return
            seeded = con.execute("SELECT value FROM metadata WHERE key=?", (marker,)).fetchone()
            if seeded is None:
                for name, dataset in datasets.items():
                    if con.execute("SELECT 1 FROM tumors WHERE name=?", (name,)).fetchone():
                        continue
                    self._seed_set(con, name, dataset)
                version = "2" if datasets is DEFAULT_SETS else "1"
                con.execute("INSERT INTO metadata(key,value) VALUES (?,?)", (marker, version))
            elif seeded["value"] == "1" and datasets is DEFAULT_SETS:
                self._upgrade_prostate_default(con)
                con.execute("UPDATE metadata SET value='2' WHERE key=?", (marker,))
            if datasets is DEFAULT_SETS:
                self._populate_prostate_local_control(con)

    def _populate_prostate_local_control(self, con):
        marker = "prostate_local_control_seeded"
        seeded = con.execute("SELECT value FROM metadata WHERE key=?", (marker,)).fetchone()
        version = seeded["value"] if seeded is not None else None
        if version not in (None, "1", "2"):
            return
        prostate = con.execute("SELECT id FROM tumors WHERE name=?", (PROSTATE_SET_NAME,)).fetchone()
        if prostate is not None:
            rows = {
                tuple(row)
                for row in con.execute(
                    "SELECT name,total_gy,fractions FROM prescriptions "
                    "WHERE tumor_id=?",
                    (prostate["id"],),
                )
            }
            prescriptions = PROSTATE_SET["prescriptions"]
            if rows == {p.schedule_key for p in prescriptions}:
                # Match previous preset values so that edits to observations are preserved.
                extended_follow_up = {
                    (78.0, 39): 91.6,
                    (79.2, 44): 96.0,
                    (73.8, 41): 95.3,
                    (70.0, 28): 99.4,
                    (40.0, 5): 96.4,
                    (38.0, 4): 99.0,
                }
                older = {(79.2, 44): 97.0, (60.0, 20): 100 * 113 / 130, (40.0, 5): None}
                updates = []
                for p in prescriptions:
                    if p.local_control_pct is None:
                        continue
                    schedule = (p.total_gy, p.fractions)
                    previous = {extended_follow_up.get(schedule)}
                    if version != "2" and schedule in older:
                        previous.add(older[schedule])
                    if version is None:
                        previous.add(None)
                    updates.extend(
                        (p.local_control_pct, prostate["id"], *p.schedule_key, value) for value in previous
                    )
                con.executemany(
                    "UPDATE prescriptions SET local_control_pct=? "
                    "WHERE tumor_id=? AND name=? AND total_gy=? AND fractions=? "
                    "AND local_control_pct IS ?",
                    updates,
                )
        con.execute(
            "INSERT INTO metadata(key,value) VALUES (?, '3') "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (marker,),
        )

    def _seed_set(self, con, name, dataset):
        cursor = con.execute(
            "INSERT INTO tumors (name,alpha_beta) VALUES (?,?)",
            (name, validated_alpha_beta(dataset["alpha_beta"])),
        )
        reference = dataset.get("reference_prescription")
        rows = validate_schedules(dataset["prescriptions"])
        reference_key = Prescription.from_value(reference).schedule_key if reference is not None else None
        con.executemany(
            "INSERT INTO prescriptions "
            "(tumor_id,name,total_gy,fractions,position,is_reference,local_control_pct) "
            "VALUES (?,?,?,?,?,?,?)",
            [
                (
                    cursor.lastrowid,
                    p.name,
                    p.total_gy,
                    p.fractions,
                    position,
                    int(p.schedule_key == reference_key),
                    p.local_control_pct,
                )
                for position, p in enumerate(rows)
            ],
        )

    def _upgrade_prostate_default(self, con):
        previous = con.execute(
            "SELECT id FROM tumors WHERE name=?", ("Prostate — 8 prescriptions",)
        ).fetchone()
        if previous is None or con.execute(
            "SELECT 1 FROM tumors WHERE name=?", (PROSTATE_SET_NAME,)
        ).fetchone():
            return

        previous_rows = [
            ("Shared conventional reference", 78.00, 39),
            ("RTOG 0126 IMRT", 79.20, 44),
            ("RTOG 0415 hypofractionated", 70.00, 28),
            ("PROFIT hypofractionated", 60.00, 20),
            ("PACE-B control", 62.00, 20),
            ("Mantz SBRT", 40.00, 5),
            ("HYPO-RT-PC ultrahypofractionated", 42.70, 7),
            ("Fuller SBRT", 38.00, 4),
        ]
        set_id = previous["id"]
        saved_rows = [
            tuple(row)
            for row in con.execute(
                "SELECT name,total_gy,fractions FROM prescriptions "
                "WHERE tumor_id=? ORDER BY position,id",
                (set_id,),
            )
        ]
        if saved_rows != previous_rows:
            self._seed_set(con, PROSTATE_SET_NAME, DEFAULT_SETS[PROSTATE_SET_NAME])
            return

        con.execute("UPDATE tumors SET name=? WHERE id=?", (PROSTATE_SET_NAME, set_id))
        con.executemany(
            "INSERT INTO prescriptions(tumor_id,name,total_gy,fractions,position) "
            "VALUES (?,?,?,?,?) "
            "ON CONFLICT(tumor_id,name) DO UPDATE SET position=excluded.position",
            [(set_id, *p.schedule_key, position) for position, p in enumerate(PROSTATE_SET["prescriptions"])],
        )

    def list_sets(self):
        with self._connection() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT id,name,alpha_beta FROM tumors ORDER BY name COLLATE NOCASE"
                )
            ]

    def get_set(self, set_id):
        with self._connection() as con:
            row = con.execute(
                "SELECT id,name,alpha_beta FROM tumors WHERE id=?", (set_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Prescription set {set_id} does not exist.")
            data = dict(row)
            prescriptions = con.execute(
                "SELECT name,total_gy,fractions,is_reference,local_control_pct FROM prescriptions "
                "WHERE tumor_id=? ORDER BY position,id",
                (set_id,),
            ).fetchall()
            data["prescriptions"] = [
                Prescription(r["name"], r["total_gy"], r["fractions"], r["local_control_pct"])
                for r in prescriptions
            ]
            data["reference_prescription"] = next(
                (
                    row
                    for row, saved in zip(data["prescriptions"], prescriptions, strict=True)
                    if saved["is_reference"]
                ),
                None,
            )
            return data

    def find_set(self, name):
        with self._connection() as con:
            row = con.execute("SELECT id FROM tumors WHERE name=?", (name,)).fetchone()
        return self.get_set(row["id"]) if row else None

    def save_set(
        self,
        name,
        alpha_beta,
        prescriptions,
        set_id=None,
        reference_prescription=None,
    ):
        name = str(name).strip()
        if not name:
            raise ValueError("Prescription set name is required.")
        if len(name) > 120:
            raise ValueError("Prescription set name must not exceed 120 characters.")
        ab = validated_alpha_beta(alpha_beta)
        rows = validate_schedules(prescriptions)
        if reference_prescription is not None:
            reference_key = Prescription.from_value(reference_prescription).schedule_key
            reference_prescription = next((p for p in rows if p.schedule_key == reference_key), None)
            if reference_prescription is None:
                raise ValueError("The reference prescription must belong to this prescription set.")
        labels = [p.name.casefold() for p in rows]
        if len(labels) != len(set(labels)):
            raise ValueError("Each prescription name must be unique within a prescription set.")
        with self._connection() as con:
            try:
                if set_id is None:
                    cur = con.execute(
                        "INSERT INTO tumors(name,alpha_beta) VALUES (?,?)", (name, ab)
                    )
                    set_id = cur.lastrowid
                else:
                    cur = con.execute(
                        "UPDATE tumors SET name=?,alpha_beta=? WHERE id=?", (name, ab, set_id)
                    )
                    if not cur.rowcount:
                        raise KeyError(f"Prescription set {set_id} does not exist.")
                    con.execute("DELETE FROM prescriptions WHERE tumor_id=?", (set_id,))
                con.executemany(
                    "INSERT INTO prescriptions "
                    "(tumor_id,name,total_gy,fractions,position,is_reference,local_control_pct) "
                    "VALUES (?,?,?,?,?,?,?)",
                    [
                        (set_id, *row.schedule_key, i, int(row == reference_prescription), row.local_control_pct)
                        for i, row in enumerate(rows)
                    ],
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "A prescription set with this name, or a duplicate prescription, already exists."
                ) from exc
        return set_id

    def delete_set(self, set_id):
        with self._connection() as con:
            cur = con.execute("DELETE FROM tumors WHERE id=?", (set_id,))
        return bool(cur.rowcount)

    def update_alpha_beta(self, set_id, alpha_beta):
        """Update a saved set's alpha/beta without replacing its prescriptions."""
        ab = validated_alpha_beta(alpha_beta)
        with self._connection() as con:
            cur = con.execute("UPDATE tumors SET alpha_beta=? WHERE id=?", (ab, set_id))
            if not cur.rowcount:
                raise KeyError(f"Prescription set {set_id} does not exist.")
        return ab


def validated_alpha_beta(value):
    try:
        ab = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("Enter a positive finite α/β value for the q ≥ 0 branch.") from exc
    if not math.isfinite(ab) or ab <= 0:
        raise ValueError("Enter a positive finite α/β value for the q ≥ 0 branch.")
    return ab


def reference_schedule(record):
    """Resolve the chosen reference by physical identity, including outside a fitted subset."""
    rows = [Prescription.from_value(row) for row in record["prescriptions"]]
    reference = record.get("reference_prescription")
    if reference is not None:
        reference = Prescription.from_value(reference)
        return next((p for p in rows if p.schedule_key == reference.schedule_key), reference)
    return next(
        (p for p in rows if math.isclose(p.dose_per_fraction_gy, REFERENCE_DOSE_GY,
                                       rel_tol=0, abs_tol=1e-10)),
        None,
    )


class PrescriptionsSelection:
    """Session selections and settings, kept separately for each saved set."""

    def __init__(self):
        self.included = {}
        self.alpha_beta_text = {}
        self.simulation_bound_overrides = {}
        self._saved_alpha_beta = {}

    def sync(self, records):
        keys = {str(record["id"]) for record in records}
        for mapping in (
            self.included, self.alpha_beta_text, self.simulation_bound_overrides, self._saved_alpha_beta,
        ):
            for key in set(mapping) - keys:
                del mapping[key]
        for record in records:
            key = str(record["id"])
            previous = self.included.get(key, {})
            self.included[key] = {
                Prescription.from_value(row).schedule_key:
                    previous.get(Prescription.from_value(row).schedule_key, True)
                for row in record["prescriptions"]
            }
            ab = record["alpha_beta"]
            if key not in self.alpha_beta_text or self._saved_alpha_beta.get(key) != ab:
                self.alpha_beta_text[key] = str(ab)
            self._saved_alpha_beta[key] = ab

    def is_included(self, record, index):
        return self.included[str(record["id"])][Prescription.from_value(record["prescriptions"][index]).schedule_key]

    def set_included(self, record, indices, value):
        for index in indices:
            self.included[str(record["id"])][Prescription.from_value(record["prescriptions"][index]).schedule_key] = bool(value)

    def selected_rows(self, record):
        return [
            row
            for index, row in enumerate(record["prescriptions"])
            if self.is_included(record, index)
        ]

    def configured_set(self, record):
        rows = self.selected_rows(record)
        if len(rows) < 2:
            raise ValueError(f'Select at least two prescriptions in "{record["name"]}".')
        try:
            ab = validated_alpha_beta(self.alpha_beta_text[str(record["id"])])
        except ValueError as exc:
            raise ValueError(f"{record['name']}: {exc}") from exc
        return dict(
            record,
            prescriptions=rows,
            alpha_beta=ab,
            reference_prescription=reference_schedule(record),
        )


def validate_schedules(schedules):
    rows = [Prescription.from_value(row) for row in schedules]
    if len(rows) < 2:
        raise ValueError("Select or enter at least two prescriptions.")
    return rows


def _branch_alpha_beta(ab, q):
    """Select a=ab for q>=0 and a=-ab for q<0.

    The q=0 value records the selected reference; the linear law has β=0,
    so its physical α/β is undefined and is not used in reconstruction.
    """
    return np.where(np.asarray(q) < 0, -ab, ab)


def _signed_rd_parameters(ab, qgrid):
    """Reconstruct signed a, r=(sqrt(q²+2qa)-q)/a, and s=r/q.

    For q>0, 0<r<1; for q<0, r<0. Both nonzero branches have s>0.
    At q=0, r=0 and s is undetermined (NaN). Rates have units Gy⁻¹.
    """
    ab = validated_alpha_beta(ab)
    qgrid = np.asarray(qgrid, dtype=float)
    if qgrid.size == 0 or np.any(~np.isfinite(qgrid)):
        raise ValueError("All candidate q values must be finite.")
    branch_ab = _branch_alpha_beta(ab, qgrid)
    reserve = np.zeros(qgrid.shape)
    rates = np.full(qgrid.shape, np.nan)
    active = qgrid != 0
    q, a = qgrid[active], branch_ab[active]
    root = np.hypot(q, np.sqrt(2.0) * np.sqrt(q * a))
    r = np.empty_like(q)
    positive = q > 0
    # For q>0, r=2q/(sqrt(q²+2qa)+q) avoids subtraction of close values.
    r[positive] = 2 * q[positive] / (root[positive] + q[positive])
    r[~positive] = (root[~positive] - q[~positive]) / a[~positive]
    reserve[active] = r
    rates[active] = r / q
    return branch_ab, reserve, rates


def rd_parameters(ab, qgrid):
    """Return r and s for the signed α/β and q values."""
    _, reserve, rates = _signed_rd_parameters(ab, qgrid)
    return reserve, rates


def _initial_hazard_factor(q, branch_ab, reserve, rates):
    """Return the positive normalization α/k=1-r.

    The identity 1-r=a*r*s/2 avoids cancellation when r approaches one.
    Negative r uses 1-r directly; the linear case has normalization one.
    """
    q, branch_ab, reserve, rates = np.broadcast_arrays(q, branch_ab, reserve, rates)
    factor = np.ones(q.shape)
    positive, negative = q > 0, q < 0
    factor[positive] = branch_ab[positive] * reserve[positive] * rates[positive] / 2
    factor[negative] = 1 - reserve[negative]
    return factor


def _shoulder_weight(t):
    """Evaluate g(t)=1-(1-exp(-t))/t, including g(0)=0.

    The small-t expansion through t⁵ avoids cancellation in expm1(-t)/t.
    """
    t = np.asarray(t, dtype=float)
    weight = np.empty_like(t)
    small = t < _SERIES_THRESHOLD
    x = t[small]
    weight[small] = x * (1 / 2 + x * (-1 / 6 + x * (1 / 24 + x * (-1 / 120 + x / 720))))
    x = t[~small]
    weight[~small] = 1 + np.expm1(-x) / x
    return weight


def _fraction_effect_values(q, branch_ab, reserve, rates, doses):
    """Return F(d)=H(d)/k=d-q*(1-exp(-s*d)), in Gy.

    Direct evaluation is stable for q<0 and for 0<q<=d/4. Otherwise use
    F(d)=(1-r)*d+r*d*g(s*d), whose positive terms avoid cancellation.
    At q=0, F(d)=d; the undetermined rate is never evaluated.
    """
    q, branch_ab, reserve, rates, doses = np.broadcast_arrays(q, branch_ab, reserve, rates, doses)
    effect = np.array(doses, dtype=float, copy=True)
    direct = (q < 0) | ((q > 0) & (q <= _DIRECT_Q_FRACTION * doses))
    effect[direct] = doses[direct] + q[direct] * np.expm1(-rates[direct] * doses[direct])
    stable = (q > 0) & ~direct
    if np.any(stable):
        d, r, s = doses[stable], reserve[stable], rates[stable]
        t = s * d
        weight = _shoulder_weight(t)
        factor = _initial_hazard_factor(q[stable], branch_ab[stable], r, s)
        effect[stable] = factor * d + r * d * weight
    return effect


def fraction_bed(ab, qgrid, doses):
    """Return BED per fraction, F(d)/(1-r), for each q and dose.

    Rows correspond to candidate q values and columns to fraction doses.
    Multiply by the fraction count for a treatment course. At q=0, BED=d.
    """
    qgrid = np.atleast_1d(np.asarray(qgrid, dtype=float))
    branch_ab, reserve, rates = _signed_rd_parameters(ab, qgrid)
    doses = np.atleast_1d(np.asarray(doses, dtype=float))
    effect = _fraction_effect_values(
        qgrid[:, None], branch_ab[:, None], reserve[:, None], rates[:, None], doses[None, :]
    )
    factor = _initial_hazard_factor(qgrid, branch_ab, reserve, rates)
    return effect / factor[:, None]


def evaluate(ab, qgrid, schedules):
    schedules = validate_schedules(schedules)
    qgrid = np.atleast_1d(np.asarray(qgrid, dtype=float))
    d = np.array([p.dose_per_fraction_gy for p in schedules], dtype=float)
    n = np.array([p.fractions for p in schedules], dtype=float)
    return EQD2_FN(ab, qgrid[:, None], d[None, :], n[None, :])


def grid_values(start, stop, step):
    start = float(start)
    stop = float(stop)
    step = float(step)
    if not all(np.isfinite(x) for x in (start, stop, step)) or step <= 0 or stop < start:
        raise ValueError("Use finite start <= end and a positive step.")
    intervals = (stop - start) / step
    if not math.isfinite(intervals) or intervals > 200000:
        raise ValueError("Over 200,000 grid points; increase step.")
    count = math.floor(intervals) + 1
    a = start + step * np.arange(count)
    rounding = 8 * np.finfo(float).eps * max(abs(start), abs(stop), abs(step))
    a[np.abs(a - stop) <= rounding] = stop
    if start <= 0 <= stop:
        a[np.abs(a) <= rounding] = 0.0
    endpoints = [start, stop, 0.0] if start <= 0 <= stop else [start, stop]
    a = np.unique(np.concatenate((a[(a >= start) & (a <= stop)], endpoints)))
    a[a == 0] = 0.0
    if len(a) > 200001:
        raise ValueError("Over 200,000 grid points; increase step.")
    return a


OBJECTIVES = {
    "sse": "EQD2 sum of squared deviations (SSE)",
    "range": "EQD2 range (max − min)",
}

DEFAULT_PLOT_TITLES = {
    "sse": "RD EQD2 minimization profile (sum of squared deviations)",
    "range": "RD EQD2 minimization profile (range)",
}


PLOT_FONTS = (
    "Computer Modern", "DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif",
    "monospace",
)
PLOT_LINE_STYLES = ("-", "--", ":", "-.")
PLOT_LINE_STYLE_LABELS = {
    "Default": "Plot default", "-": "Solid", "--": "Dashed", ":": "Dotted", "-.": "Dash-dot",
}
PLOT_POSITIONS = {
    "upper left": "Top left", "upper center": "Top center", "upper right": "Top right",
    "center left": "Center left", "center": "Center", "center right": "Center right",
    "lower left": "Bottom left", "lower center": "Bottom center", "lower right": "Bottom right",
}
PLOT_POSITION_CHOICES = {"best": "Best", **PLOT_POSITIONS}
PLOT_POSITION_KEYS = ("legend_location", "stats_location")


def _plot_position(value):
    position = str(value).strip().lower()
    return next((name for name, label in PLOT_POSITION_CHOICES.items()
                 if label.lower() == position), position)


def _set_plot_position(positions, key, value):
    """Move the other annotation to the vacated position on a fixed-position collision."""
    other = "stats_location" if key == "legend_location" else "legend_location"
    target = _plot_position(value)
    if target in PLOT_POSITIONS and target == _plot_position(positions[other]):
        positions[other] = positions[key]
    positions[key] = value

# These are presentation settings only: no influence on RD or optimization.
# Blank titles and labels mean automatic RD-specific text for the chosen method.
DEFAULT_PLOT_SETTINGS = {
    "title": "",
    "x_label": "",
    "y_label": "",
    "show_title": False,
    "bold_title": True,
    "bold_axis_labels": False,
    "show_legend": True,
    "show_grid": True,
    "show_curves": True,
    "show_bounds": True,
    "show_minimum": True,
    "show_summary": True,
    "tight_crop": False,
    "width_in": 7.0,
    "height_in": 5.3,
    "font_family": "Computer Modern",
    "title_font": 11.0,
    "axis_font": 10.0,
    "tick_font": 8.5,
    "legend_font": 8.5,
    "point_label_font": 8.0,
    "summary_font": 8.5,
    "line_width": 2.0,
    "minimum_size": 5.0,
    "bounds_alpha": 0.12,
    "bounds_width": 0.9,
    "grid_alpha": 0.25,
    "grid_style": ":",
    "line_style": "-",
    "legend_location": "lower right",
    "stats_location": "upper left",
    "curve_color": "#1f77b4",
    "bounds_color": "",
    "y_min": "",
    "y_max": "",
}

PLOT_Y_LABELS = {
    "sse": r"Sum of squared deviations (Gy$^2$)",
    "range": "EQD2 range (Gy)",
}
PLOT_Q_LABEL = r"Search parameter $q$ (Gy)"
DISPERSION_X_LABEL = r"Dose per fraction, $d$ (Gy)"
DISPERSION_Y_LABEL = "EQD2 (Gy)"
CLINICAL_TITLE = "Observed local tumor control versus RD EQD2"
CLINICAL_X_LABEL = "RD EQD2 (Gy)"
CLINICAL_Y_LABEL = "Local tumor control (%)"
DEFAULT_PLOT_FORMAT = "PDF"
DEFAULT_PLOT_PPI = 600
DEFAULT_PLOT_SIZE = (DEFAULT_PLOT_SETTINGS["width_in"], DEFAULT_PLOT_SETTINGS["height_in"])
PLOT_NUMBER_LIMITS = {
    "width_in": (3, 24), "height_in": (2.5, 18),
    "title_font": (6, 36), "axis_font": (6, 30), "tick_font": (5, 25),
    "legend_font": (5, 25), "summary_font": (5, 25), "point_label_font": (5, 25),
    "line_width": (0.2, 8), "minimum_size": (1, 18), "bounds_width": (0.2, 5),
    "bounds_alpha": (0, 0.8), "grid_alpha": (0, 1),
}


def normalized_plot_settings(values=None):
    """Return a validated plotting configuration, independent of the model."""
    from matplotlib.colors import to_rgba

    cfg = dict(DEFAULT_PLOT_SETTINGS)
    if values:
        cfg.update({k: v for k, v in values.items() if k in cfg})
    for key in ("title", "x_label", "y_label"):
        cfg[key] = str(cfg[key]).strip()
        if len(cfg[key]) > 160:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} cannot exceed 160 characters.")
    for key in (
        "show_title",
        "bold_title",
        "bold_axis_labels",
        "show_legend",
        "show_grid",
        "show_curves",
        "show_bounds",
        "show_minimum",
        "show_summary",
        "tight_crop",
    ):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be enabled or disabled.")
    cfg["font_family"] = str(cfg["font_family"]).strip()
    if cfg["font_family"] not in PLOT_FONTS:
        raise ValueError("Select a valid plot font family.")
    for key, (lo, hi) in PLOT_NUMBER_LIMITS.items():
        if key == "line_width" and cfg[key] == "":
            continue
        try:
            num = float(cfg[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be numeric.") from exc
        if not math.isfinite(num) or not lo <= num <= hi:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be between {lo} and {hi}.")
        cfg[key] = num
    if cfg["grid_style"] not in PLOT_LINE_STYLES:
        raise ValueError("Invalid grid line style.")
    if cfg["line_style"] not in ("Default", *PLOT_LINE_STYLES):
        raise ValueError("Invalid data line style.")
    for key, label in (("legend_location", "legend"), ("stats_location", "statistics")):
        # Accept both the current display names and saved Matplotlib positions.
        position = _plot_position(cfg[key])
        if position not in PLOT_POSITION_CHOICES:
            raise ValueError(f"Invalid {label} location.")
        cfg[key] = position
    for key in ("curve_color", "bounds_color"):
        cfg[key] = str(cfg[key]).strip()
        if cfg[key]:
            try:
                to_rgba(cfg[key])
            except ValueError as exc:
                raise ValueError(
                    f"{key.replace('_', ' ').capitalize()} must be a valid Matplotlib color (e.g., #1f77b4)."
                ) from exc
    for key in ("y_min", "y_max"):
        if cfg[key] is None or str(cfg[key]).strip() == "":
            cfg[key] = ""
            continue
        try:
            value = float(cfg[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{key.replace('_', ' ').capitalize()} must be a number or blank (automatic)."
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be finite.")
        cfg[key] = value
    if cfg["y_min"] != "" and cfg["y_max"] != "" and cfg["y_min"] >= cfg["y_max"]:
        raise ValueError("Y-axis minimum must be smaller than maximum.")
    return cfg


def _plot_font(settings, size, *, bold=False):
    from matplotlib.font_manager import FontProperties

    family = settings["font_family"]
    weight = "bold" if bold else "normal"
    if family == "Computer Modern":
        # Matplotlib ships the Roman faces under separate family names.
        family = ["cmb10" if bold else "cmr10", "DejaVu Serif"]
        return FontProperties(family=family, weight=weight, size=size, math_fontfamily="cm")
    return FontProperties(family=family, weight=weight, size=size)


def _style_plot_ticks(ax, settings):
    font = _plot_font(settings, settings["tick_font"])
    ax.tick_params(axis="both", labelsize=settings["tick_font"])
    for axis in (ax.xaxis, ax.yaxis):
        for label in (*axis.get_ticklabels(), axis.get_offset_text()):
            label.set_fontproperties(font)


def plot_title_for(result):
    """Resolve a custom title or the selected method's RD EQD2 default."""
    settings = result.get("plot_settings") or {}
    return (
        str(settings.get("title") or result.get("plot_title") or "").strip()
        or DEFAULT_PLOT_TITLES[result["method"]]
    )


def write_plot_settings(path, settings):
    """Save only visualization preferences, separate from prescription storage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(normalized_plot_settings(settings), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_plot_settings(path):
    try:
        return normalized_plot_settings(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, KeyError):
        return normalized_plot_settings()


class CalculationCancelled(Exception):
    """A calculation was stopped before its result could be committed."""


def _report_progress(progress, fraction, message):
    if progress is not None:
        progress(fraction, message)


def _progress_span(progress, start, end, message=None):
    if progress is None:
        return None
    completed = 0.0

    def report(fraction, detail):
        nonlocal completed
        completed = max(completed, min(1.0, max(0.0, fraction)))
        progress(start + (end - start) * completed, message or detail)

    return report


def _evaluate_with_progress(ab, q, schedules, progress=None):
    """Bound the work between cancellation checks without changing grid values."""
    if progress is None:
        return evaluate(ab, q, schedules)
    chunks = []
    chunk_size = max(1, min(1024, 16384 // len(schedules)))
    for offset in range(0, len(q), chunk_size):
        _report_progress(progress, offset / len(q), "Evaluating candidate doses")
        chunks.append(evaluate(ab, q[offset:offset + chunk_size], schedules))
    _report_progress(progress, 1, "Candidate doses evaluated")
    return np.concatenate(chunks)


SOLVERS = {"grid": "Full grid search", "hybrid": "Grid + Brent", "brent": "Bounded Brent"}
COORDINATES = {"dq": "Dq (Gy)", "r": "r (dimensionless)"}


def _as_q(ab, x, coordinate):
    """Change only the search coordinate. The signed reference magnitude stays fixed."""
    x = np.asarray(x, dtype=float)
    if coordinate == "dq":
        return x
    if coordinate != "r" or np.any(~np.isfinite(x)) or np.any(x >= 1):
        raise ValueError("Use finite r values below 1.")
    q = .5 * ab * x * (np.abs(x) / (1 - x))
    if np.any(~np.isfinite(q)) or np.any((q == 0) & (x != 0)):
        raise ValueError("These r values map outside the numerical range for Dq.")
    return q


def _search_nodes(ab, start, stop, step, coordinate, solver):
    if solver not in SOLVERS or coordinate not in COORDINATES:
        raise ValueError("Choose a valid search coordinate and optimization method.")
    start, stop = float(start), float(stop)
    if not math.isfinite(start) or not math.isfinite(stop) or start > stop:
        raise ValueError("Use finite search bounds with start ≤ end.")
    _as_q(ab, [start,stop], coordinate)
    if solver == "brent":
        # Independent display mesh. Only the endpoints and zero participate in fitting.
        x = np.linspace(start,stop,401)
        if start < 0 < stop:
            x = np.append(x,0.)
        return np.unique(x)
    return grid_values(start, stop, step)


def _bounded_minimum(objective, left, right, iterations=150, progress=None):
    """Bounded Brent search, retaining the endpoints for monotone objectives."""
    from scipy.optimize import minimize_scalar
    if left == right:
        return left

    def value(x):
        _report_progress(progress, 0, "Refining the minimum")
        return objective(float(x))

    result = minimize_scalar(value, bounds=(left,right), method="bounded",
                             options={"xatol": 1e-12, "maxiter": iterations})
    if not result.success:
        raise ValueError(f"Brent refinement failed. {result.message}")
    _report_progress(progress, 1, "Minimum refined")
    return min((left,float(result.x),right), key=value)


def _fit_profile(ab, start, stop, step, schedules, method, coordinate, solver, progress):
    x = _search_nodes(ab, start, stop, step, coordinate, solver)
    q = _as_q(ab, x, coordinate)
    z = _evaluate_with_progress(ab, q, schedules, _progress_span(progress, .02, .40))
    statistics = _profile_statistics(z)
    key = "spread" if method == "range" else "sse"
    scores = statistics[key]
    idx = int(np.argmin(scores))
    if solver == "grid" or len(x) == 1:
        return x, q, z, statistics, idx

    def objective(value):
        _report_progress(progress, .45, "Minimizing by bounded Brent search")
        eq = evaluate(ab, _as_q(ab, [value], coordinate), schedules)[0]
        return _dispersion_value(eq, method)

    if solver == "brent":
        # The two signs select distinct branches. Always test their common endpoint.
        cuts = [x[0], x[-1]]
        if x[0] < 0 < x[-1]:
            cuts.insert(1, 0.)
        brackets = list(zip(cuts[:-1], cuts[1:], strict=True))
        candidates = list(cuts)
    else:
        middle = scores[1:-1]
        left, right = scores[:-2], scores[2:]
        minima = np.flatnonzero((middle <= left) & (middle <= right)
                                & ((middle < left) | (middle < right))) + 1
        brackets = [(x[j-1], x[j+1]) for j in minima]
        # A coarse grid may put the best node at an endpoint.
        if scores[0] < scores[1]:
            brackets.append((x[0], x[1]))
        if scores[-1] < scores[-2]:
            brackets.append((x[-2], x[-1]))
        candidates = [x[idx]]
    for j,(lo,hi) in enumerate(brackets):
        _report_progress(progress, .45+.30*j/len(brackets), "Refining candidate minima")
        candidates.append(_bounded_minimum(objective,float(lo),float(hi)))
    best = min(candidates, key=objective)
    if not np.any(x == best):
        pos = int(np.searchsorted(x, best))
        x = np.insert(x, pos, best)
        q = _as_q(ab, x, coordinate)
        z = np.insert(z, pos, evaluate(ab, [q[pos]], schedules)[0], axis=0)
        statistics = _profile_statistics(z)
    return x, q, z, statistics, int(np.searchsorted(x,best))


def _profile_bounds(
    ab,
    optimum,
    schedules,
    minimum_value,
    fraction=0.05,
    criterion="sd",
    lower=1e-4,
    upper=1e3,
    profile=None,
    progress=None,
):
    """Find the profile's tolerance crossings on signed intervals, including zero.

    SSE uses sample-SD bounds. range uses range-profile bounds.
    None indicates no crossing before the search boundary.
    """
    if criterion not in ("sd", "range"):
        raise ValueError("Unknown profile criterion.")
    target = minimum_value * (1.0 + fraction)
    _report_progress(progress, 0, "Calculating profile bounds")

    def residual(q):
        _report_progress(progress, 0, "Calculating profile bounds")
        vals = evaluate(ab, np.array([q]), schedules)[0]
        val = float(np.ptp(vals)) if criterion == "range" else float(np.std(vals, ddof=1))
        return val - target

    def solve(lo, hi):
        flo, fhi = residual(lo), residual(hi)
        if flo == 0:
            return lo
        if fhi == 0:
            return hi
        if flo * fhi > 0:
            return None
        for _ in range(90):
            middle = lo + (hi - lo) / 2
            fm = residual(middle)
            if (flo <= 0) == (fm <= 0):
                lo, flo = middle, fm
            else:
                hi, fhi = middle, fm
            if hi - lo < 1e-12 * max(1, abs(lo), abs(hi)):
                break
        return lo + (hi - lo) / 2

    if profile is None:
        left = solve(lower, optimum) if optimum > lower else None
        right = solve(optimum, upper) if optimum < upper else None
        return left, right

    points, measures = profile

    def connected_crossing(indices, begin):
        previous = optimum
        for position, index in enumerate(indices):
            if position % 256 == 0:
                _report_progress(progress, begin + .5 * position / max(1, len(indices)),
                                 "Calculating profile bounds")
            point = float(points[index])
            if measures[index] > target:
                return solve(min(point, previous), max(point, previous))
            previous = point
        return None

    left = connected_crossing(np.flatnonzero(points < optimum)[::-1], 0)
    right = connected_crossing(np.flatnonzero(points > optimum), .5)
    _report_progress(progress, 1, "Profile bounds calculated")
    return left, right


def _profile_statistics(eqd2):
    """Summarize each candidate's equivalent-dose distribution."""
    mean = np.mean(eqd2, axis=1)
    return {
        "spread": np.ptp(eqd2, axis=1),
        "sd": np.std(eqd2, axis=1),
        "sample_sd": np.std(eqd2, axis=1, ddof=1),
        "mean": mean,
        "sse": np.sum((eqd2 - mean[:, None]) ** 2, axis=1),
    }


def _dispersion_value(eqd2, method):
    """Evaluate the selected minimization criterion for one candidate."""
    if method == "range":
        return float(np.ptp(eqd2))
    return float(np.sum((eqd2 - np.mean(eqd2)) ** 2))


def analyze(ab, start, stop, step, schedules, method="sse", bound_pct=5.0, progress=None,
            *, coordinate="dq", solver="hybrid"):
    """Fit one descriptor at fixed |α/β|. Preserve refined fits for existing API calls."""
    _report_progress(progress, 0, "Validating optimization inputs")
    bound_pct = float(bound_pct)
    if not math.isfinite(bound_pct) or bound_pct <= 0:
        raise ValueError(
            "Near-optimal profile tolerance must be a positive, finite percentage (e.g., 5)."
        )
    if method not in OBJECTIVES:
        raise ValueError(f"Unknown objective: {method!r}")
    schedules = validate_schedules(schedules)
    ab = validated_alpha_beta(ab)
    x, q, z, statistics, idx = _fit_profile(
        ab, start, stop, step, schedules, method, coordinate, solver, progress)
    dq = float(q[idx])
    profile_measure = "range" if method == "range" else "sd"
    mean = statistics["mean"]
    sample_sd = statistics["sample_sd"]
    minimum_measure = (
        float(statistics["spread"][idx]) if method == "range" else float(sample_sd[idx])
    )
    bounds = _profile_bounds(
        ab,
        dq,
        schedules,
        minimum_measure,
        fraction=bound_pct / 100.0,
        criterion=profile_measure,
        lower=float(q[0]),
        upper=float(q[-1]),
        profile=(q, statistics["spread"] if method == "range" else sample_sd),
        progress=_progress_span(progress, .82, .96),
    )
    fraction_doses = np.array([p.dose_per_fraction_gy for p in schedules])
    centered_doses = fraction_doses - fraction_doses.mean()
    dose_variation = float(np.sum(centered_doses**2))
    slope = (
        (z - mean[:, None]) @ centered_doses / dose_variation
        if dose_variation > 0
        else np.full(len(q), np.nan)
    )
    rsd = 100.0 * sample_sd / mean
    eta = 100.0 * np.abs(slope) * np.ptp(fraction_doses) / mean
    _report_progress(progress, 1, "Optimization complete")
    return dict(
        q=q,
        coordinate=coordinate, solver=solver, search_nodes=x,
        eqd2=z,
        profile_bounds=bounds,
        profile_measure=profile_measure,
        bound_pct=bound_pct,
        search_step=float(step),
        search_start=float(start),
        search_end=float(stop),
        rsd=rsd,
        eta=eta,
        slope=slope,
        idx=idx,
        ab=float(ab),
        signed_ab=float(_branch_alpha_beta(ab, dq)),
        method=method,
        schedules=schedules,
        **statistics,
    )


def analyze_selected(selections, start, stop, step, method="sse", bound_pct=5.0, progress=None,
                     *, coordinate="dq", solver="hybrid"):
    """Optimize each configured prescription set independently at its own α/β.

    ``selections`` contain names, alpha_beta values, and selected prescriptions.
    Prescriptions from different sets are never pooled into one dispersion estimate.
    """
    if not selections:
        raise ValueError("Select at least one prescription set to optimize and plot.")
    result_sets = []
    for index, record in enumerate(selections):
        res = analyze(
            record["alpha_beta"],
            start,
            stop,
            step,
            record["prescriptions"],
            method=method,
            coordinate=coordinate, solver=solver,
            bound_pct=bound_pct,
            progress=_progress_span(progress, index / len(selections),
                                    (index + 1) / len(selections),
                                    f"Minimizing {record['name']}"),
        )
        res["reference_prescription"] = reference_schedule(record)
        result_sets.append({"name": record["name"], "id": record.get("id"), "result": res})
    return {"coordinate": coordinate, "solver": solver, "method": method, "bound_pct": float(bound_pct), "sets": result_sets}


def export(result, folder):
    """Export optimization grids, calibrated prescriptions, and the profile plot."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    multi = "sets" in result
    datasets = result["sets"] if multi else [{"name": None, "result": result}]
    if not datasets:
        raise ValueError("No optimization results to export.")
    with (folder / "OptimizationGridResults.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        if not multi or len(datasets) == 1:
            r = datasets[0]["result"]
            names = [p.name for p in r["schedules"]]
            w.writerow(
                ["Dq_Gy", "mean_EQD2_Gy", "population_SD_Gy", "range_Gy"]
                + [f"EQD2_{name}_Gy" for name in names]
                + ["sample_SD_Gy", "SSE_Gy2", "alpha_beta_Gy", "r"]
            )
            scanned_r = rd_parameters(r["ab"], r["q"])[0]
            for j, q in enumerate(r["q"]):
                w.writerow(
                    [q, r["mean"][j], r["sd"][j], r["spread"][j]]
                    + list(r["eqd2"][j])
                    + [r["sample_sd"][j], r["sse"][j], float(_branch_alpha_beta(r["ab"], q)), scanned_r[j]]
                )
        else:
            header = ["Dq_Gy"]
            for dataset in datasets:
                name = dataset["name"]
                header += [
                    f"{name}: mean_EQD2_Gy",
                    f"{name}: population_SD_Gy",
                    f"{name}: sample_SD_Gy",
                    f"{name}: SSE_Gy2",
                    f"{name}: range_Gy",
                ]
                header += [f"{name}: EQD2_{row.name}_Gy" for row in dataset["result"]["schedules"]]
            w.writerow(header)
            # Each set has its own refined minimum. Evaluate all curves on the
            # union of candidate grids, rather than pairing unequal row indices.
            common_q = np.unique(np.concatenate([dataset["result"]["q"] for dataset in datasets]))
            aligned = []
            for dataset in datasets:
                r = dataset["result"]
                eqd2 = evaluate(r["ab"], common_q, r["schedules"])
                means = eqd2.mean(axis=1)
                aligned.append(
                    (
                        eqd2,
                        means,
                        eqd2.std(axis=1),
                        eqd2.std(axis=1, ddof=1),
                        np.sum((eqd2 - means[:, None]) ** 2, axis=1),
                        np.ptp(eqd2, axis=1),
                    )
                )
            for i, q in enumerate(common_q):
                values = [q]
                for eqd2, means, sd, sample_sd, sse, spread in aligned:
                    values += [means[i], sd[i], sample_sd[i], sse[i], spread[i]]
                    values += list(eqd2[i])
                w.writerow([value if np.isfinite(value) else None for value in values])
    with (folder / "OptimizedPrescriptionEQD2.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        if multi and len(datasets) > 1:
            w.writerow(
                [
                    "prescriptions_set",
                    "alpha_beta_Gy",
                    "optimization_method",
                    "optimal_Dq_Gy",
                    "schedule",
                    "total_Gy",
                    "fractions",
                    "dose_per_fraction_Gy",
                    "optimal_EQD2_Gy",
                    "local_control_pct",
                ]
            )
        else:
            w.writerow(
                ["schedule", "total_Gy", "fractions", "dose_per_fraction_Gy", "optimal_EQD2_Gy", "local_control_pct"]
            )
        for dataset in datasets:
            r = dataset["result"]
            i = r["idx"]
            for p, value in zip(r["schedules"], r["eqd2"][i], strict=True):
                values = [p.name, p.total_gy, p.fractions, p.dose_per_fraction_gy, value, p.local_control_pct]
                if multi and len(datasets) > 1:
                    values = [dataset["name"], r["signed_ab"], r["method"], r["q"][i]] + values
                w.writerow(values)
    export_image(result, folder / _plot_filename("profile", result, IMAGE_FORMATS[DEFAULT_PLOT_FORMAT]))


IMAGE_FORMATS = {"PDF": ".pdf", "JPG": ".jpg", "PNG": ".png", "EPS": ".eps", "SVG": ".svg"}
IMAGE_EXTENSIONS = {*IMAGE_FORMATS.values(), ".jpeg"}


def _validated_ppi(value):
    try:
        ppi = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Raster resolution must be an integer between 1 and 1200 ppi.") from exc
    if not math.isfinite(ppi) or not ppi.is_integer() or not 1 <= ppi <= 1200:
        raise ValueError("Raster resolution must be an integer between 1 and 1200 ppi.")
    return int(ppi)


def export_image(result, filename, ppi=DEFAULT_PLOT_PPI):
    """Save the current optimization plot in PDF, JPEG, PNG, EPS, or SVG format.

    PDF, EPS and SVG preserve vector linework and lettering. PPI controls
    raster output resolution and any rasterized artists in a vector file.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if result is None or ("sets" in result and not result["sets"]):
        raise ValueError("Run optimization before exporting an image.")
    destination = Path(filename)
    ext = destination.suffix.casefold()
    if ext not in IMAGE_EXTENSIONS:
        raise ValueError("Image format must be PDF, JPG, PNG, EPS, or SVG.")
    ppi = _validated_ppi(ppi)
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Output folder does not exist: {destination.parent}")
    settings = normalized_plot_settings(result.get("plot_settings"))
    fig = Figure(figsize=(settings["width_in"], settings["height_in"]), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    draw_range_plot(ax, result)
    if ext == ".eps":
        # PostScript cannot represent transparency. Composite translucent
        # figure elements onto white before exporting the vector graphic.
        from matplotlib.colors import to_rgb

        def opaque_on_white(artist, color):
            alpha = artist.get_alpha()
            if alpha is not None and alpha < 1:
                rgb = to_rgb(color)
                artist.set_color(tuple(alpha * c + (1 - alpha) for c in rgb))
                artist.set_alpha(1)

        legend = ax.get_legend()
        legend_patches = legend.get_patches() if legend is not None else []
        for patch in (*ax.patches, *legend_patches):
            alpha = patch.get_alpha()
            if alpha is not None and alpha < 1:
                rgb = to_rgb(patch.get_facecolor())
                patch.set_facecolor(tuple(alpha * c + (1 - alpha) for c in rgb))
                patch.set_alpha(1)
        for line in ax.get_lines():
            opaque_on_white(line, line.get_color())
        for gridline in ax.get_xgridlines() + ax.get_ygridlines():
            opaque_on_white(gridline, gridline.get_color())
        for t in ax.texts:
            box = t.get_bbox_patch()
            if box is not None and box.get_alpha() is not None and box.get_alpha() < 1:
                a = box.get_alpha()
                rgb = to_rgb(box.get_facecolor())
                box.set_facecolor(tuple(a * c + (1 - a) for c in rgb))
                box.set_alpha(1)
        if legend is not None:
            legend.get_frame().set_alpha(1.0)
    # Preserve the profile margins unless the user selects tight cropping.
    ext_format = "jpeg" if ext in (".jpg", ".jpeg") else ext[1:]
    fig.savefig(
        destination,
        format=ext_format,
        dpi=ppi,
        facecolor="white",
        bbox_inches="tight" if settings["tight_crop"] else None,
        pad_inches=0.07,
    )
    return destination


def read_prescriptions_set_csv(path):
    """Read one prescription set without changing the database.

    Required columns: name,total_gy,fractions (also accepts prescription,D,n).
    Optional prescriptions_set and alpha_beta columns describe one consistent set.
    An is_reference column may mark one prescription as the reference.
    The optional local_control_pct column holds observed percentages.
    The tumor header is also accepted. Plain CSVs use the filename as set name
    and leave alpha/beta blank for the import editor. UTF-8 BOM and comma/semicolon/tab delimiters are accepted.
    """
    aliases = {
        "name": "name",
        "prescription": "name",
        "prescription_name": "name",
        "schedule": "name",
        "schedule_name": "name",
        "total_gy": "total_gy",
        "d": "total_gy",
        "d_gy": "total_gy",
        "total_dose": "total_gy",
        "total_dose_gy": "total_gy",
        "fractions": "fractions",
        "n": "fractions",
        "n_fractions": "fractions",
        "tumor": "prescriptions_set",
        "tumour": "prescriptions_set",
        "tumor_name": "prescriptions_set",
        "tumour_name": "prescriptions_set",
        "prescriptions_set": "prescriptions_set",
        "prescription_set": "prescriptions_set",
        "prescriptions_set_name": "prescriptions_set",
        "prescription_set_name": "prescriptions_set",
        "set": "prescriptions_set",
        "set_name": "prescriptions_set",
        "alpha_beta": "alpha_beta",
        "alpha_over_beta": "alpha_beta",
        "alpha_beta_gy": "alpha_beta",
        "ab": "alpha_beta",
        "is_reference": "is_reference",
        "reference": "is_reference",
        "local_control_pct": "local_control_pct",
        "local_tumor_control_pct": "local_control_pct",
        "local_tumor_control": "local_control_pct",
    }

    def column_name(value):
        value = str(value).strip().casefold().replace("α", "alpha").replace("β", "beta")
        value = value.replace("%", "pct")
        return aliases.get(re.sub(r"[\s/()\-]+", "_", value).strip("_"), value)

    schedules, set_names, alpha_betas, references = [], [], [], []
    try:
        with open(path, encoding="utf-8-sig", newline="") as fp:
            sample = fp.read(8192)
            fp.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(fp, dialect=dialect, strict=True)
            headers = [column_name(value) for value in (reader.fieldnames or [])]
            if len(headers) != len(set(headers)):
                raise ValueError("CSV has duplicate column headings.")
            if not {"name", "total_gy", "fractions"}.issubset(headers):
                raise ValueError(
                    "CSV requires name,total_gy,fractions columns (or prescription,D,n). "
                    "Optional columns: prescriptions_set,alpha_beta,is_reference,local_control_pct."
                )
            reader.fieldnames = headers
            for row in reader:
                line = reader.line_num
                if None in row:
                    raise ValueError(
                        f"CSV line {line}: too many fields; quote names containing the delimiter."
                    )
                if not any(str(value or "").strip() for value in row.values()):
                    continue
                if any(
                    row.get(key) is None or not row[key].strip()
                    for key in ("name", "total_gy", "fractions")
                ):
                    raise ValueError(
                        f"CSV line {line}: prescription name, total dose, and fractions are required."
                    )
                label = row["name"].strip()
                try:
                    total, fx = float(row["total_gy"]), float(row["fractions"])
                except ValueError as exc:
                    raise ValueError(
                        f"CSV line {line}: total dose and fractions must be numeric."
                    ) from exc
                if (
                    not math.isfinite(total)
                    or total <= 0
                    or not math.isfinite(fx)
                    or fx <= 0
                    or not fx.is_integer()
                ):
                    raise ValueError(
                        f"CSV line {line}: total dose must be positive and fractions a positive integer."
                    )
                try:
                    prescription = Prescription(label, total, int(fx), row.get("local_control_pct"))
                except ValueError as exc:
                    raise ValueError(f"CSV line {line}: {exc}") from exc
                schedules.append(prescription)
                flag = (row.get("is_reference") or "").strip().casefold()
                if flag not in ("", "0", "false", "no", "1", "true", "yes"):
                    raise ValueError(f"CSV line {line}: is_reference must be 0 or 1.")
                if flag in ("1", "true", "yes"):
                    references.append(schedules[-1])
                set_name = (row.get("prescriptions_set") or "").strip()
                if set_name:
                    set_names.append(set_name)
                ab = (row.get("alpha_beta") or "").strip()
                if ab:
                    try:
                        ab = float(ab)
                    except ValueError as exc:
                        raise ValueError(
                            f"CSV line {line}: enter a positive finite alpha_beta for q >= 0."
                        ) from exc
                    if not math.isfinite(ab) or ab <= 0:
                        raise ValueError(
                            f"CSV line {line}: enter a positive finite alpha_beta for q >= 0."
                        )
                    alpha_betas.append(validated_alpha_beta(ab))
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"Cannot read CSV. Use UTF-8 text with a header row: {exc}") from exc
    schedules = validate_schedules(schedules)
    if len({p.name.casefold() for p in schedules}) != len(schedules):
        raise ValueError("CSV prescription names must be unique within the prescription set.")
    if len(references) > 1:
        raise ValueError("Choose only one reference prescription per prescription set.")
    if len({name.casefold() for name in set_names}) > 1:
        raise ValueError(
            "Import one prescription set per CSV: the set column contains different names."
        )
    if alpha_betas and any(
        not math.isclose(value, alpha_betas[0], rel_tol=1e-12) for value in alpha_betas
    ):
        raise ValueError(
            "Import one alpha/beta value per prescription set: values differ between rows."
        )
    return {
        "name": set_names[0] if set_names else Path(path).stem,
        "alpha_beta": alpha_betas[0] if alpha_betas else None,
        "prescriptions": schedules,
        "reference_prescription": references[0] if references else None,
    }


def export_prescriptions_set(record, filename):
    """Export a configured prescription set as CSV, Excel, or JSON."""
    name = str(record["name"]).strip()
    if not name:
        raise ValueError("Prescription set name is required.")
    ab = validated_alpha_beta(record["alpha_beta"])
    rows = validate_schedules(record["prescriptions"])
    path = Path(filename)
    reference = record.get("reference_prescription")
    reference_key = Prescription.from_value(reference).schedule_key if reference is not None else None
    table = [
        {
            "name": p.name,
            "total_gy": p.total_gy,
            "fractions": p.fractions,
            "prescriptions_set": name,
            "alpha_beta": ab,
            "is_reference": int(p.schedule_key == reference_key),
            "local_control_pct": p.local_control_pct,
        }
        for p in rows
    ]
    if path.suffix.lower() == ".xlsx":
        write_excel_tables(path, {"prescriptions": table})
    elif path.suffix.lower() == ".json":
        path.write_text(json.dumps(table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return path


def draw_range_plot(ax, result):
    """Draw the chosen RD EQD2 criterion using the shared GUI/export settings."""
    from textwrap import fill

    from matplotlib import rcParams
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax.clear()
    datasets = result["sets"] if "sets" in result else [{"name": None, "result": result}]
    if not datasets:
        return
    settings = normalized_plot_settings(result.get("plot_settings"))
    method = result["method"]
    coordinate = datasets[0]["result"].get("coordinate","dq")
    x_label = r"Search parameter $r$" if coordinate == "r" else PLOT_Q_LABEL
    metric = {"sse": "sse", "range": "spread"}[method]
    cycle = rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4", "#ff7f0e"])
    first_color = settings["curve_color"] or cycle[0]
    palette = [first_color] + [color for color in cycle if to_rgba(color) != to_rgba(first_color)]
    legend_handles = []
    minimum_handle = bounds_handle = None
    summaries = []
    minima = []
    minimum_label = {"sse": "Min. SSE", "range": "Min EQD2 range"}[method]
    objective_unit = r"Gy$^2$" if method == "sse" else "Gy"
    for pos, dataset in enumerate(datasets):
        r = dataset["result"]
        values = r[metric]
        i = r["idx"]
        name = dataset["name"]
        label = fill(name, width=42, break_long_words=False, break_on_hyphens=False) if name else "RD EQD2"
        # Explicit colours prevent the second curve from reusing the first
        # cycle colour when a custom first-curve colour is supplied.
        color_arg = {"color": palette[pos % len(palette)]}
        (line,) = ax.plot(
            r.get("search_nodes", r["q"]),
            values,
            label=label,
            linewidth=settings["line_width"] or DEFAULT_PLOT_SETTINGS["line_width"],
            linestyle=(DEFAULT_PLOT_SETTINGS["line_style"] if settings["line_style"] == "Default"
                       else settings["line_style"]),
            visible=settings["show_curves"],
            **color_arg,
        )
        color = line.get_color()
        bounds_color = settings["bounds_color"] or color
        dq = float(r["q"][i])
        xfit = float(r.get("search_nodes",r["q"])[i])
        if settings["show_curves"]:
            legend_handles.append(line)
        if settings["show_minimum"]:
            (marker,) = ax.plot(
                [xfit],
                [values[i]],
                marker="o",
                linestyle="None",
                zorder=5,
                markersize=settings["minimum_size"],
                color=color,
            )
            minima.append((xfit, values[i]))
            if settings["show_curves"] and minimum_handle is None:
                marker.set_label("Minimum")
                minimum_handle = marker
            elif not settings["show_curves"]:
                marker.set_label(label)
                legend_handles.append(marker)
        lower, upper = r["profile_bounds"]
        if coordinate == "r" and lower is not None and upper is not None:
            lower, upper = rd_parameters(r["ab"], [lower, upper])[0]
        if lower is not None and upper is not None and settings["show_bounds"]:
            band = ax.axvspan(lower, upper, alpha=settings["bounds_alpha"], color=bounds_color, zorder=0)
            if bounds_handle is None:
                band.set_label("Profile bounds")
                bounds_handle = band
            for edge in (lower, upper):
                ax.axvline(edge, ls="--", lw=settings["bounds_width"],
                           alpha=0.7, color=bounds_color, zorder=1)
        if settings["show_summary"]:
            interval = (
                f"{lower:.3f}–{upper:.3f}" + (" Gy" if coordinate=="dq" else " (r)")
                if lower is not None and upper is not None
                else "Outside search interval"
            )
            lines = [f"{label}:"] if len(datasets) > 1 else []
            lines.extend([
                rf"$\alpha/\beta$: {r['signed_ab']:g} Gy",
                rf"$D_q$: {dq:.4f} Gy",
                f"{minimum_label}: {values[i]:.3f} {objective_unit}",
                f"Profile bounds ({r['bound_pct']:g}%): {interval}",
            ])
            if coordinate == "r":
                lines.insert(1, f"r: {xfit:.6g}")
            summaries.append("\n".join(lines))
    axis_font = _plot_font(settings, settings["axis_font"], bold=settings["bold_axis_labels"])
    ax.set_xlabel(settings["x_label"] or x_label, fontproperties=axis_font)
    ax.set_ylabel(settings["y_label"] or PLOT_Y_LABELS[method], fontproperties=axis_font)
    if settings["show_title"]:
        ax.set_title(
            plot_title_for(result),
            fontproperties=_plot_font(settings, settings["title_font"], bold=settings["bold_title"]),
        )
    else:
        ax.set_title("")
    if settings["show_grid"]:
        ax.grid(True, alpha=settings["grid_alpha"], linestyle=settings["grid_style"])
    start = min(
        float(ds["result"].get("search_start", ds["result"]["q"][0])) for ds in datasets
    )
    stop = max(float(ds["result"].get("search_end", ds["result"]["q"][-1])) for ds in datasets)
    if start == stop:
        padding = max(1.0, abs(start)) * 0.05
        ax.set_xlim(start - padding, stop + padding)
    else:
        ax.set_xlim(start, stop)
    low, high = settings["y_min"], settings["y_max"]
    if low != "" or high != "":
        current = ax.get_ylim()
        ax.set_ylim(
            bottom=low if low != "" else current[0], top=high if high != "" else current[1]
        )
    _style_plot_ticks(ax, settings)
    ax.xaxis.labelpad = 10
    bottom = max(0.15, (ax.xaxis.labelpad + settings["tick_font"] +
                        settings["axis_font"] + 12) / (72 * max(1, ax.figure.get_figheight())))
    if not settings["show_title"]:
        top = 0.965
    else:
        top = (
            0.85
            if settings["title_font"] >= 22
            else (0.88 if settings["title_font"] >= 15 else 0.91)
        )
    ax.figure.subplots_adjust(left=0.14, right=0.975, top=top, bottom=min(0.48, bottom))
    legend = None
    if settings["show_legend"]:
        # In a multi-set profile the shared overlays follow each curve's color.
        if len(datasets) > 1:
            if minimum_handle is not None:
                minimum_handle = Line2D([], [], marker="o", linestyle="None", color="0.35",
                                        markersize=settings["minimum_size"], label="Minimum")
            if bounds_handle is not None and not settings["bounds_color"]:
                bounds_handle = Patch(color="0.35", alpha=settings["bounds_alpha"], label="Profile bounds")
        legend_handles.extend(handle for handle in (minimum_handle, bounds_handle) if handle is not None)
        if legend_handles:
            legend = _place_profile_legend(ax, legend_handles, minima, settings)
    if summaries:
        _place_plot_stats(ax, "\n\n".join(summaries), minima, legend, settings)


# Detailed post-optimization analysis, shared by the GUI and exports.
@lru_cache(maxsize=256)
def _t95(df):
    """Two-sided Student-t 95% critical value (mpmath ships with SymPy)."""
    import mpmath as mp

    lo, hi = 0.0, 128.0
    for _ in range(65):
        t = (lo + hi) / 2
        tail = float(mp.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True)) / 2
        if tail > 0.025:
            lo = t
        else:
            hi = t
    return (lo + hi) / 2


def _distribution(values, doses):
    values, doses = np.asarray(values, float), np.asarray(doses, float)
    if not np.all(np.isfinite(values)):
        return dict(
            N=len(values),
            **dict.fromkeys(
                (
                    "mean",
                    "SD",
                    "RSD",
                    "minimum",
                    "maximum",
                    "full_range",
                    "SSE",
                    "intercept",
                    "slope",
                    "delta_trend",
                    "eta",
                    "CI95_lower",
                    "CI95_upper",
                )
            ),
        )
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    x = doses - doses.mean()
    denominator = float(x @ x)
    slope = float(x @ (values - mean) / denominator) if denominator > 0 else None
    intercept = mean - slope * float(doses.mean()) if slope is not None else None
    delta = abs(slope) * float(np.ptp(doses)) if slope is not None else None
    half = _t95(len(values) - 1) * sd / math.sqrt(len(values))
    return {
        "N": len(values),
        "mean": mean,
        "SD": sd,
        "RSD": 100 * sd / abs(mean) if mean != 0 else None,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "full_range": float(np.ptp(values)),
        "SSE": float(np.sum((values - mean) ** 2)),
        "intercept": intercept,
        "slope": slope,
        "delta_trend": delta,
        "eta": 100 * delta / abs(mean) if delta is not None and mean != 0 else None,
        "CI95_lower": mean - half,
        "CI95_upper": mean + half,
    }


def build_analysis(dataset, progress=None, *, include_clinical=True):
    """Calculate per-prescription BED, EQD2, and descriptive statistics."""
    _report_progress(progress, 0, "Calculating prescription values")
    r = dataset["result"]
    i, ab = r["idx"], r["ab"]
    dq = float(r["q"][i])
    input_ab = ab
    ab = float(_branch_alpha_beta(input_ab, dq))
    reserves, rates = rd_parameters(input_ab, np.array([dq]))
    reserve = float(reserves[0])
    s = float(rates[0]) if dq != 0 else None
    beds = fraction_bed(input_ab, [dq], [p.dose_per_fraction_gy for p in r["schedules"]])[0]
    prescriptions = []
    for index, (p, eqd2, per_fraction_bed) in enumerate(
        zip(r["schedules"], r["eqd2"][i], beds, strict=True)
    ):
        _report_progress(progress, .2 * index / len(beds), "Calculating prescription values")
        name, total, n = p.schedule_key
        d = p.dose_per_fraction_gy
        bed = n * per_fraction_bed
        lq_bed = total * (1 + d / ab)
        lq_eqd2 = total * (ab + d) / (ab + REFERENCE_DOSE_GY) if ab != -REFERENCE_DOSE_GY else None
        prescriptions.append(
            {
                "prescription": name,
                "D_Gy": total,
                "n": n,
                "d_Gy": d,
                "RD_BED_Gy": bed,
                "RD_EQD2_Gy": float(eqd2),
                "LQ_BED_Gy": lq_bed,
                "LQ_EQD2_Gy": lq_eqd2,
                "local_control_pct": p.local_control_pct,
                "RD_deviation_Gy": float(eqd2 - r["mean"][i]),
                "RD_minus_LQ_Gy": float(eqd2 - lq_eqd2) if lq_eqd2 is not None else None,
            }
        )
    doses = [p["d_Gy"] for p in prescriptions]
    models = {
        model: _distribution([p[model + "_EQD2_Gy"] for p in prescriptions], doses)
        for model in ("RD", "LQ")
    }
    lo, hi = r["profile_bounds"]
    reference_row = reference_schedule(
        {
            "prescriptions": r["schedules"],
            "reference_prescription": dataset.get(
                "reference_prescription", r.get("reference_prescription")
            ),
        }
    )
    reference = None
    if reference_row is not None:
        reference = float(EQD2_FN(input_ab, dq, reference_row.dose_per_fraction_gy,
                                   reference_row.fractions))
    analysis = {
        "name": dataset.get("name") or "Prescription set",
        "alpha_beta": ab,
        "input_alpha_beta": input_ab,
        "D_q": dq,
        "s": s,
        "r": reserve,
        "method": r["method"],
        "prescriptions": prescriptions,
        "models": models,
        "bed_stats": {
            model: _distribution([p[model + "_BED_Gy"] for p in prescriptions], doses)
            for model in ("RD", "LQ")
        },
        "bounds": (lo, hi),
        "bound_pct": r["bound_pct"],
        "profile_measure": r["profile_measure"],
        "reference": reference,
        "reference_prescription": reference_row,
        "boundary": i in (0, len(r["q"]) - 1),
        "source_result": r,
        "robustness": None,
        "simulation": None,
    }
    analysis["clinical"] = (clinical_evaluation(analysis, _progress_span(progress, .3, 1))
                            if include_clinical else None)
    _report_progress(progress, 1, "Analysis complete")
    return analysis


def _compact_clinical_group(points, minimum, widths, progress, *, require_gap=True):
    """Find the largest compact interval on either axis."""
    count = len(points)
    best = None
    best_score = None
    for axis in (0, 1):
        other = 1 - axis
        order = np.argsort(points[:, axis], kind="stable")
        ordered = points[order]
        for left in range(count - minimum + 1):
            _report_progress(progress, (axis + left / max(1, count - minimum + 1)) / 2,
                             "Finding the prescription cluster")
            for right in range(left + minimum, count + 1):
                if right % 256 == 0:
                    _report_progress(progress, 0, "Finding the prescription cluster")
                gaps = []
                if left:
                    gaps.append(ordered[left, axis] - ordered[left - 1, axis])
                if right < count:
                    gaps.append(ordered[right, axis] - ordered[right - 1, axis])
                axis_span = ordered[right - 1, axis] - ordered[left, axis]
                if require_gap and (not gaps or min(gaps) <= axis_span):
                    continue
                span = np.ptp(ordered[left:right], axis=0)
                if require_gap and span[other] > 0.75 * widths[other]:
                    continue
                if not require_gap and np.any(span > 0.5 * widths):
                    continue
                relative_span = np.divide(span, widths, out=np.zeros(2), where=widths > 0)
                score = (-(right - left), np.prod(relative_span), np.sum(relative_span))
                if best_score is None or score < best_score:
                    best, best_score = order[left:right], score
    return best


def _clinical_cluster(points, progress=None):
    """Find a compact group while retaining a strict majority of all points."""
    count = len(points)
    minimum = max(3, count // 2 + 1)
    cluster = None
    if count > minimum:
        widths = np.ptp(points, axis=0)
        cluster = _compact_clinical_group(
            points, minimum, widths, _progress_span(progress, 0, .5)
        )
        if cluster is None and np.all(widths > 0):
            cluster = _compact_clinical_group(
                points, minimum, widths, _progress_span(progress, .5, 1), require_gap=False
            )
        elif cluster is not None and len(cluster) > minimum:
            refined = _compact_clinical_group(
                points[cluster], minimum, widths, _progress_span(progress, .5, 1)
            )
            if refined is not None:
                cluster = cluster[refined]
    _report_progress(progress, 1, "Prescription cluster evaluated")
    return cluster


def _fit_control_logistic(bed, control, progress=None):
    """Fit an increasing curve by equal-weight fractional logistic regression."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    _report_progress(progress, 0, "Fitting the logistic regression curve")
    if len(bed) < 2 or math.isclose(float(bed.min()), float(bed.max()), rel_tol=1e-12):
        return None, "The logistic regression fit requires observations at distinct RD BED values."

    y = control / 100
    center = float(bed.mean())
    scale = float(np.max(np.abs(bed - center)))
    x = (bed - center) / scale
    if np.ptp(y) == 0 or x @ (y - y.mean()) <= 0:
        return None, "The observed outcomes do not support an increasing logistic regression curve."
    if bed[y < 1].max() <= bed[y > 0].min():
        return None, "Perfect separation of the outcomes prevents a finite logistic regression fit."

    def objective(params):
        _report_progress(progress, 0, "Fitting the logistic regression curve")
        log_odds = params[0] + params[1] * x
        loss = y * np.logaddexp(0, -log_odds) + (1 - y) * np.logaddexp(0, log_odds)
        residual = (1 - y) * expit(log_odds) - y * expit(-log_odds)
        return loss.mean(), np.array([residual.mean(), (x * residual).mean()])

    fit = minimize(objective, [logit(y.mean()), 0.0], jac=True, method="BFGS",
                   options={"gtol": 1e-10})
    intercept, scaled_slope = map(float, fit.x)
    slope = scaled_slope / scale
    score_norm = float(np.linalg.norm(fit.jac, ord=np.inf))
    if (not math.isfinite(fit.fun) or not math.isfinite(slope) or slope <= 0
            or not math.isfinite(score_norm) or score_norm > 1e-8):
        return None, "The outcomes do not support a stable logistic regression fit."

    bed50 = center - intercept / slope
    if not math.isfinite(bed50) or bed50 <= 0:
        bed50 = None

    covariance = None
    if len(y) > 2:
        design = np.column_stack((np.ones_like(x), x))
        log_odds = intercept + scaled_slope * x
        probability, complement = expit(log_odds), expit(-log_odds)
        residual = (1 - y) * probability - y * complement
        information = (design.T * (probability * complement)) @ design
        try:
            influence = np.linalg.solve(information, design.T * residual)
        except np.linalg.LinAlgError:
            pass
        else:
            # HC1 sandwich covariance for equal-weight fractional outcomes.
            influence[1] /= scale
            estimate = (len(y) / (len(y) - 2)) * (influence @ influence.T)
            if np.all(np.isfinite(estimate)):
                covariance = estimate
    return {
        "center_Gy": center,
        "intercept": intercept,
        "slope_per_Gy": slope,
        "coefficient_covariance": covariance,
        "bed_range_Gy": (float(bed.min()), float(bed.max())),
        "bed50_Gy": bed50,
        "gamma50": bed50 * (slope / 4) if bed50 is not None else None,
    }, ""


def _logistic_control_prediction(fit, bed):
    """Return the fitted control percentage at the supplied RD BED values."""
    from scipy.special import expit

    return 100 * expit(fit["intercept"] + fit["slope_per_Gy"] * (np.asarray(bed) - fit["center_Gy"]))


def _logistic_control_interval(fit, bed):
    """Return pointwise 95% confidence limits for the fitted mean, when estimable."""
    from scipy.special import expit, ndtri

    covariance = fit.get("coefficient_covariance")
    if covariance is None:
        return None
    offset = np.asarray(bed) - fit["center_Gy"]
    log_odds = fit["intercept"] + fit["slope_per_Gy"] * offset
    variance = covariance[0, 0] + offset * (2 * covariance[0, 1] + offset * covariance[1, 1])
    margin = ndtri(0.975) * np.sqrt(np.maximum(variance, 0))
    return 100 * expit(log_odds - margin), 100 * expit(log_odds + margin)


def _clinical_eqd2_spans(points, rows):
    """Compare the EQD2 spans for the same recorded outcomes."""
    rd = float(np.ptp(points[:, 0]))
    lq_values = [row["LQ_EQD2_Gy"] for row in rows]
    lq = (max(lq_values) - min(lq_values)
          if all(x is not None and math.isfinite(x) for x in lq_values) else None)
    return {"rd_span": rd, "lq_span": lq,
            "lq_rd_span_ratio": lq / rd if lq is not None and rd > 0 else None}


def _fractionation_pair(total_gy, fractions):
    return f"({total_gy:.12g}, {fractions})"


def clinical_comparison(clinical, indices):
    """Compare any selected observations on the displayed full-set calibration."""
    selected = list(indices)
    if not clinical or len(selected) < 2:
        return []
    rows = [clinical["observations"][i] for i in selected]
    points = clinical["points"][selected]
    values = _clinical_eqd2_spans(points, rows)
    count = len(rows)
    doses = [row["d_Gy"] for row in rows]
    low, high = points[:, 1].min(), points[:, 1].max()
    return [
        ("Selected observations", f"{count} of {len(clinical['observations'])} "
         f"({100 * count / len(clinical['observations']):.1f}%)"),
        ("Dose per fraction", f"{min(doses):.2f}–{max(doses):.2f} Gy ({max(doses)/min(doses):.2f}×)"),
        ("LTC", f"{low:.1f}–{high:.1f}% (difference {high-low:.2f} percentage points)"),
        ("RD EQD2", f"{min(points[:, 0]):.2f}–{max(points[:, 0]):.2f} Gy"),
        ("RD EQD2 span", f"{values['rd_span']:.2f} Gy"),
        ("LQ EQD2 span", f"{values['lq_span']:.2f} Gy" if values["lq_span"] is not None else "N/A"),
        ("LQ/RD span ratio", f"{values['lq_rd_span_ratio']:.1f}×"
         if values["lq_rd_span_ratio"] is not None else "N/A"),
    ]


def _clinical_observation_rows(clinical):
    if clinical is None:
        return []
    return [
        {
            "prescription": row["prescription"],
            "fractionation": _fractionation_pair(row["D_Gy"], row["n"]),
            "d_Gy": row["d_Gy"],
            "LQ_EQD2_Gy": row["LQ_EQD2_Gy"],
            "RD_BED_Gy": row["RD_BED_Gy"],
            "LQ_BED_Gy": row["LQ_BED_Gy"],
            "RD_EQD2_Gy": row["RD_EQD2_Gy"],
            "local_control_pct": row["local_control_pct"],
        }
        for row in clinical["observations"]
    ]


def clinical_evaluation(analysis, progress=None):
    """Describe observed local control against RD EQD2 at the calibrated parameters."""
    _report_progress(progress, 0, "Summarizing observed local control")
    observations = [row for row in analysis["prescriptions"] if row["local_control_pct"] is not None]
    if not observations:
        _report_progress(progress, 1, "No observed outcomes supplied")
        return None
    points = np.array([(r["RD_EQD2_Gy"], r["local_control_pct"]) for r in observations])
    eqd2, control = points.T
    mean = points.mean(axis=0)
    trend = None
    varying_dose = not math.isclose(float(eqd2.min()), float(eqd2.max()), rel_tol=1e-12)
    if varying_dose:
        dx, dy = eqd2 - mean[0], control - mean[1]
        slope = float(dx @ dy / (dx @ dx))
        sst = float(dy @ dy)
        trend = {
            "slope": slope,
            "intercept": float(mean[1] - slope * mean[0]),
            "r_squared": (
                float(np.clip(1 - np.sum((dy - slope * dx) ** 2) / sst, 0, 1)) if sst > 0 else None
            ),
        }

    selected = _clinical_cluster(points, _progress_span(progress, .15, .60))
    cluster = None
    if selected is not None:
        subgroup = points[selected]
        cluster = {
            "minimum": subgroup.min(axis=0),
            "maximum": subgroup.max(axis=0),
            "indices": selected,
            **_clinical_eqd2_spans(subgroup, [observations[i] for i in selected]),
        }
    bed = np.array([row["RD_BED_Gy"] for row in observations])
    try:
        logistic, logistic_status = _fit_control_logistic(bed, control, _progress_span(progress, .60, .98))
    except (ArithmeticError, ImportError, RuntimeError, ValueError) as exc:
        logistic, logistic_status = None, f"The logistic regression curve could not be fitted. {exc}"
    if logistic is not None:
        logistic["bed_per_eqd2"] = float(bed[0] / eqd2[0])
    _report_progress(progress, 1, "Clinical evaluation complete")
    return {
        "name": analysis["name"],
        "observations": observations,
        "points": points,
        "mean": mean,
        "minimum": points.min(axis=0),
        "maximum": points.max(axis=0),
        "linear": trend,
        "cluster": cluster,
        **_clinical_eqd2_spans(points, observations),
        "logistic": logistic,
        "logistic_status": logistic_status,
    }


def clinical_basic_summary(clinical):
    def spans(stats, prefix=""):
        rows = [(f"{prefix}RD EQD2 span", f"{stats['rd_span']:.2f} Gy")]
        if stats["lq_span"] is not None:
            rows.append((f"{prefix}LQ EQD2 span", f"{stats['lq_span']:.2f} Gy"))
        if stats["lq_rd_span_ratio"] is not None:
            rows.append((f"{prefix}LQ-to-RD EQD2 span ratio", f"{stats['lq_rd_span_ratio']:.1f}×"))
        return rows

    mean, low, high = (clinical[key] for key in ("mean", "minimum", "maximum"))
    trend = clinical["linear"]
    rows = [
        ("Prescriptions with recorded local control", str(len(clinical["observations"]))),
        ("Mean RD EQD2", f"{mean[0]:.2f} Gy"),
        ("Mean local tumor control", f"{mean[1]:.2f}%"),
        ("RD EQD2 minimum–maximum", f"{low[0]:.2f}–{high[0]:.2f} Gy"),
        ("Local tumor control minimum–maximum", f"{low[1]:.2f}–{high[1]:.2f}%"),
        *spans(clinical),
        (
            "Linear regression equation",
            f"{mean[1]:.2f} {trend['slope']:+.3g} × (EQD2 − {mean[0]:.2f})"
            if trend else "Unavailable at constant EQD2",
        ),
    ]
    if trend and trend["r_squared"] is not None:
        rows.append(("Coefficient of determination (R²)", f"{trend['r_squared']:.3f}"))
    cluster = clinical["cluster"]
    if cluster is not None:
        low, high = cluster["minimum"], cluster["maximum"]
        rows.append(("Cluster", f"{len(cluster['indices'])} prescriptions"))
        rows.append(("Cluster prescriptions (D, n)", ", ".join(
            _fractionation_pair(clinical["observations"][i]["D_Gy"], clinical["observations"][i]["n"])
            for i in cluster["indices"])))
        rows.append(("Cluster LTC span", f"{high[1] - low[1]:.2f} percentage points"))
        rows.append(("Cluster RD EQD2 minimum–maximum", f"{low[0]:.2f}–{high[0]:.2f} Gy"))
        rows.append(("Cluster local control range", f"{low[1]:.2f}–{high[1]:.2f}%"))
        rows.extend(spans(cluster, "Cluster "))
    return rows


def clinical_logistic_summary(clinical):
    fit = clinical["logistic"]
    if fit is None:
        return clinical["logistic_status"]
    low, high = fit["bed_range_Gy"]
    bed50 = fit["bed50_Gy"]
    lines = [
        "Fractional logistic regression with equal weight per prescription.",
        f"Observed RD BED: {low:.2f}–{high:.2f} Gy.",
    ]
    if bed50 is None:
        lines.append("The fitted curve does not reach 50% at a positive BED.")
    else:
        extrapolated = " (extrapolated beyond the observed dose range)" if not low <= bed50 <= high else ""
        lines.append(f"BED50: {bed50:.2f} Gy · EQD2 at 50%: {bed50 / fit['bed_per_eqd2']:.2f} Gy · "
                     f"γ50: {fit['gamma50']:.3g}{extrapolated}")
    return "\n".join(lines)


def profile_summary(a):
    """Signed secants with q increasing, from each crossing to/from the fitted minimum."""
    fit = a["source_result"]
    q = a["D_q"]
    lower, upper = a["bounds"]
    use_range = a["profile_measure"] == "range"
    label = "EQD2 range" if use_range else "Sample SD"
    profile = fit["spread" if use_range else "sample_sd"]
    minimum = float(profile[fit["idx"]])
    rise = minimum * a["bound_pct"] / 100
    # Count contiguous minimum regions rather than counting points on a flat bottom.
    at_min = np.isclose(profile, minimum, rtol=1e-12, atol=1e-12)
    minima = int(at_min[0]) + int(np.count_nonzero(~at_min[:-1] & at_min[1:]))
    return [
        ("Optimal Dq (Gy)", q),
        ("Lower Dq bound (Gy)", lower),
        ("Upper Dq bound (Gy)", upper),
        ("Calibration span (Gy)", upper - lower if None not in (lower, upper) else None),
        ("Profile tolerance (%)", a["bound_pct"]),
        (f"{label} at optimum (Gy)", minimum),
        (f"{label} at tolerance (Gy)", minimum + rise),
        ("Mean gradient, lower bound to optimum (Gy/Gy)",
         rise / (lower - q) if lower is not None and lower < q else None),
        ("Mean gradient, optimum to upper bound (Gy/Gy)",
         rise / (upper - q) if upper is not None and upper > q else None),
        ("Minimum regions on the sampled profile", minima),
        ("Points tied at the minimum", int(at_min.sum())),
        ("Parameterization", COORDINATES[fit["coordinate"]]),
        ("Optimization method", SOLVERS[fit["solver"]]),
        ("Search start" + (" (Gy)" if fit["coordinate"] == "dq" else ""), fit["search_start"]),
        ("Search end" + (" (Gy)" if fit["coordinate"] == "dq" else ""), fit["search_end"]),
        ("Search step" + (" (Gy)" if fit["coordinate"] == "dq" else ""),
         fit["search_step"] if fit["solver"] != "brent" else "N/A"),
    ]


def analysis_summary(a):
    rd = a["models"]["RD"]
    rows = [
        ("Prescription set", a["name"]),
        ("Prescriptions (N)", rd["N"]),
        (
            "Reference prescription",
            a["reference_prescription"].name if a["reference_prescription"] else "N/A",
        ),
        ("Reference EQD2 (Gy)", a["reference"]),
        ("α/β at the optimum (Gy)", a["alpha_beta"]),
        ("Input α/β (Gy, q ≥ 0)", a["input_alpha_beta"]),
        ("Dq (Gy)", a["D_q"]),
        ("s (Gy⁻¹)", a["s"]),
        ("r", a["r"]),
        ("Objective function", OBJECTIVES[a["method"]]),
        ("Minimum location", "Search boundary" if a["boundary"] else "Interior"),
        ("Minimum dose per fraction (Gy)", min(p["d_Gy"] for p in a["prescriptions"])),
        ("Maximum dose per fraction (Gy)", max(p["d_Gy"] for p in a["prescriptions"])),
    ]
    names = [
        ("Mean EQD2 (Gy)", "mean"),
        ("Sample SD (Gy)", "SD"),
        ("RSD (%)", "RSD"),
        ("Minimum EQD2 (Gy)", "minimum"),
        ("Maximum EQD2 (Gy)", "maximum"),
        ("EQD2 span (Gy)", "full_range"),
        ("SSE (Gy²)", "SSE"),
        ("Trend intercept (Gy)", "intercept"),
        ("Trend slope", "slope"),
        ("Absolute trend excursion (Gy)", "delta_trend"),
        ("η (%)", "eta"),
        ("Lower 95% CI limit for the mean (Gy)", "CI95_lower"),
        ("Upper 95% CI limit for the mean (Gy)", "CI95_upper"),
    ]
    for model in ("RD", "LQ"):
        rows.extend((model + " " + label, a["models"][model][key]) for label, key in names)
    rows.extend(
        [
            (
                f"{a['bound_pct']:g}% {a['profile_measure'].upper()} profile lower (Gy)",
                a["bounds"][0],
            ),
            (
                f"{a['bound_pct']:g}% {a['profile_measure'].upper()} profile upper (Gy)",
                a["bounds"][1],
            ),
        ]
    )
    for model, stats in a["bed_stats"].items():
        for label, key in (("mean (Gy)", "mean"), ("sample SD (Gy)", "SD"),
                           ("span (Gy)", "full_range"), ("RSD (%)", "RSD")):
            rows.append((f"{model} BED {label}", stats[key]))
    rows.extend(profile_summary(a)[3:])
    return rows


def comparison_summary(a):
    """Align the common RD and LQ measures while retaining all fit details."""
    shared = {}
    fit = []
    for label, value in analysis_summary(a):
        prefix, _, name = label.partition(" ")
        if prefix in ("RD", "LQ"):
            shared.setdefault(name, {"metric": name})[prefix.lower()] = value
        else:
            fit.append({"metric": label, "rd": value, "lq": ""})
    for model in ("RD", "LQ"):
        stats = a["models"][model]
        trend = ("N/A" if stats["slope"] is None else
                 f"{stats['intercept']:.4f} {stats['slope']:+.5f} d")
        shared.setdefault("trend", {"metric": "Fitted EQD2 (Gy)"})[model.lower()] = trend
    return [*shared.values(), *fit]


def _prescription_set_bounds(schedules):
    """Return the observed total-dose and fraction-count ranges."""
    return {
        "min_total_dose_Gy": min(p.total_gy for p in schedules),
        "max_total_dose_Gy": max(p.total_gy for p in schedules),
        "min_fraction_count": min(p.fractions for p in schedules),
        "max_fraction_count": max(p.fractions for p in schedules),
    }


def _validated_simulation_bounds(bounds):
    try:
        min_total, max_total = (float(bounds[key]) for key in SIMULATION_BOUND_KEYS[:2])
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Enter numeric minimum and maximum total doses in Gy.") from exc
    if not all(math.isfinite(dose) and dose > 0 for dose in (min_total, max_total)):
        raise ValueError("Both total-dose bounds must be finite and greater than zero.")
    if min_total > max_total:
        raise ValueError("Minimum total dose must be at or below maximum total dose.")

    try:
        min_count, max_count = (int(str(bounds[key])) for key in SIMULATION_BOUND_KEYS[2:])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Enter whole numbers for the minimum and maximum fraction counts.") from exc
    if not 1 <= min_count <= max_count <= np.iinfo(np.int64).max:
        raise ValueError("Fraction counts must be positive and the minimum must not exceed the maximum.")

    return dict(zip(SIMULATION_BOUND_KEYS, (min_total, max_total, min_count, max_count), strict=True))


def _random_prescription_generator(schedules, seed, bounds=None):
    """Draw continuous total doses and inclusive integer counts within the sampling bounds."""
    bounds = _validated_simulation_bounds(_prescription_set_bounds(schedules) if bounds is None else bounds)
    min_total, max_total, min_count, max_count = (bounds[key] for key in SIMULATION_BOUND_KEYS)
    rng = np.random.default_rng(seed)
    return _random_draws(len(schedules), rng, (min_total, max_total, min_count, max_count)), bounds


def _random_draws(size, rng, limits):
    min_total, max_total, min_count, max_count = limits

    def generate():
        totals = rng.uniform(min_total, max_total, size=size)
        counts = rng.integers(min_count, max_count, size=size, endpoint=True)
        return totals, counts

    return generate


def _simulation_screen(ab, grid, threshold, method):
    """Certify ranks from grid witnesses and conservative bounds between trials."""
    targets = np.sinh(np.linspace(np.arcsinh(grid[0]), np.arcsinh(grid[-1]), 4097))
    indices = np.searchsorted(grid, targets).clip(0, len(grid) - 1)
    q = grid[np.unique(np.r_[0, indices, len(grid) - 1])]
    padding = threshold * 1e-10 + 1e-9
    upper_threshold = threshold + padding
    lower_threshold = threshold - padding
    admits_grid_witness = method == "sse"

    @lru_cache(maxsize=8192)
    def parameters(value):
        branch, reserve, rate = _signed_rd_parameters(ab, [value])
        a, r, s = branch[0], reserve[0], rate[0]
        reference = _fraction_effect_values(value, a, r, s, REFERENCE_DOSE_GY)
        return a, r, s, float(reference)

    def classify(totals, counts):
        # Equal totals all have the same EQD2 at q=0. Identical schedules
        # also have the same EQD2 across the entire search interval.
        if np.all(totals == totals[0, 0]) and (
            grid[0] <= 0 <= grid[-1] or np.all(counts == counts[0, 0])
        ):
            return len(totals), np.empty(0, dtype=int)
        confirmed = np.zeros(len(totals), dtype=bool)
        unresolved = np.zeros(len(totals), dtype=bool)
        doses = totals / counts
        multiplier = REFERENCE_DOSE_GY * counts

        def effect(value, rows):
            a, r, s, ref = parameters(float(value))
            return multiplier[rows] * _fraction_effect_values(value, a, r, s, doses[rows]), ref

        def inspect(rows, numerator, ref, on_grid):
            eqd2 = numerator / ref
            sse = np.sum((eqd2 - eqd2.mean(axis=1, keepdims=True))**2, axis=1)
            # The optimizer's global grid minimum is at most the value at
            # any grid point when the objective is SSE or sample SD.
            if on_grid and admits_grid_witness:
                confirmed[rows] |= sse < lower_threshold
            unresolved[rows] |= ~confirmed[rows] & (sse <= upper_threshold)

        def possible(rows, left_effect, ref_left, right_effect, ref_right):
            # F(d) decreases with q, so opposite endpoints bound each EQD2.
            lower = right_effect / ref_left
            upper = left_effect / ref_right
            lower -= 1e-11 * np.abs(lower)
            upper += 1e-11 * np.abs(upper)
            # For zero-mean z, SSE(E) >= 2*z·E - z·z. Minimize this
            # linear bound over the EQD2 intervals. Widen them for rounding.
            center = (lower.mean(axis=1, keepdims=True) + upper.mean(axis=1, keepdims=True)) / 2
            z = np.clip(center, lower, upper) - center
            z -= z.mean(axis=1, keepdims=True)
            extreme = np.where(z > 0, lower, upper) - center
            bound = np.sum(z * (2 * extreme - z), axis=1)
            return ~(confirmed[rows] | unresolved[rows] | (bound > upper_threshold))

        def narrow(left, right, rows, left_effect, ref_left, right_effect, ref_right, depth):
            if not len(rows):
                return
            keep = possible(rows, left_effect, ref_left, right_effect, ref_right)
            rows = rows[keep]
            if not len(rows):
                return
            middle = left / 2 + right / 2
            if depth == 0 or not left < middle < right:
                unresolved[rows] = True
                return
            left_effect, right_effect = left_effect[keep], right_effect[keep]
            middle_effect, ref_middle = effect(middle, rows)
            # Off-grid points can guide screening. A full fit decides
            # whether refinement actually reaches the observed SD.
            inspect(rows, middle_effect, ref_middle, on_grid=False)
            narrow(left, middle, rows, left_effect, ref_left, middle_effect, ref_middle, depth - 1)
            narrow(middle, right, rows, middle_effect, ref_middle, right_effect, ref_right, depth - 1)

        def search(left, right, rows, left_effect, ref_left, right_effect, ref_right):
            if not len(rows):
                return
            if right - left <= 1:
                narrow(q[left], q[right], rows, left_effect, ref_left, right_effect, ref_right, 10)
                return
            keep = possible(rows, left_effect, ref_left, right_effect, ref_right)
            rows = rows[keep]
            if not len(rows):
                return
            left_effect, right_effect = left_effect[keep], right_effect[keep]
            middle = (left + right) // 2
            middle_effect, ref_middle = effect(q[middle], rows)
            inspect(rows, middle_effect, ref_middle, on_grid=True)
            search(left, middle, rows, left_effect, ref_left, middle_effect, ref_middle)
            search(middle, right, rows, middle_effect, ref_middle, right_effect, ref_right)

        rows = np.arange(len(totals))
        last = len(q) - 1
        left, ref_left = effect(q[0], rows)
        right, ref_right = effect(q[last], rows)
        inspect(rows, left, ref_left, on_grid=True)
        inspect(rows, right, ref_right, on_grid=True)
        search(0, last, rows, left, ref_left, right, ref_right)
        return int(np.count_nonzero(confirmed)), np.flatnonzero(unresolved & ~confirmed)

    return classify


def run_prescription_simulation(
    analysis, samples=DEFAULT_SIMULATION_SETS, *,
    seed=DEFAULT_SIMULATION_SEED, bounds=None, full_distribution=False, progress=None,
):
    """Rank the observed sample SD among M sets, including the observed set."""
    fitted = analysis["source_result"]
    return run_monte_carlo(
        len(fitted["schedules"]), float(fitted["sample_sd"][fitted["idx"]]), fitted["ab"],
        fitted["search_start"], fitted["search_end"], fitted["search_step"], fitted["method"],
        samples, seed=seed, bounds=(_prescription_set_bounds(fitted["schedules"])
                                    if bounds is None else bounds),
        full_distribution=full_distribution, progress=progress,
        coordinate=fitted["coordinate"], solver=fitted["solver"],
        observed_scale=float(np.max(np.abs(fitted["eqd2"][fitted["idx"]]))),
    )


def run_monte_carlo(size, observed_sd, ab, start, stop, step, method="sse",
                    samples=DEFAULT_SIMULATION_SETS, *, seed=DEFAULT_SIMULATION_SEED,
                    bounds=None, full_distribution=False, progress=None, observed_scale=None,
                    coordinate="dq", solver="hybrid"):
    """Rank a supplied sample SD without requiring a prescription list or fitted result."""
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("Enter at least two prescriptions per generated set (N).")
    size = int(size)
    observed = float(observed_sd)
    if not math.isfinite(observed) or observed < 0:
        raise ValueError("Enter a finite, nonnegative reference sample SD in Gy.")
    ab = validated_alpha_beta(ab)
    if method not in OBJECTIVES:
        raise ValueError("Select a valid optimization criterion.")
    grid = _as_q(ab, _search_nodes(ab, start, stop, step, coordinate, solver), coordinate)
    bounds = _validated_simulation_bounds(DEFAULT_SIMULATION_BOUNDS if bounds is None else bounds)
    if (isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer))
            or samples < 2):
        raise ValueError("M must be a whole number of at least 2, including the observed set.")
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or seed < 0):
        raise ValueError("Seed must be a nonnegative whole number.")
    total, seed = int(samples), int(seed)
    generated = total - 1
    tolerance = 64 * np.finfo(float).eps * (observed_scale if observed_scale is not None else observed)
    limits = tuple(bounds[key] for key in SIMULATION_BOUND_KEYS)
    generate = _random_draws(size, np.random.default_rng(seed), limits)
    threshold = (size - 1) * (observed + tolerance)**2
    screen = None if full_distribution or solver == "brent" else _simulation_screen(
        ab, grid, threshold, method
    )
    batch_size = min(2048, max(1, 32768 // size))
    hits = 0
    certified_hits = 0
    minimum = math.inf
    sample_sd = [] if full_distribution else None

    _report_progress(progress, 0, "Preparing the random prescription generator")
    for first in range(0, generated, batch_size):
        count = min(generated - first, batch_size)
        _report_progress(progress, first / generated,
                         f"Comparing generated sets {first + 1:,} to {first + count:,} of {generated:,}")
        totals, counts = np.empty((count, size)), np.empty((count, size), dtype=np.int64)
        for j in range(count):
            totals[j], counts[j] = generate()
        if screen is None:
            candidates = range(count)
        else:
            batch_hits, candidates = screen(totals, counts)
            certified_hits += batch_hits
        for j in candidates:
            _report_progress(progress, (first + j) / generated,
                             f"Fitting generated set {first + j + 1:,} of {generated:,}")
            rows = [(f"Simulated {i}", float(D), int(n))
                    for i, (D, n) in enumerate(zip(totals[j], counts[j], strict=True), 1)]
            _, _, _, stats, i = _fit_profile(ab, start, stop, step, validate_schedules(rows),
                                              method, coordinate, solver,
                                              _progress_span(progress,(first+j)/generated,(first+j+1)/generated))
            sd = float(stats["sample_sd"][i])
            hits += int(sd <= observed + tolerance)
            minimum = min(minimum, sd)
            if full_distribution:
                sample_sd.append(sd)

    hits += certified_hits
    _report_progress(progress, 1, "Random prescription simulation complete")
    return {
        "input_alpha_beta_Gy": ab,
        "coordinate": coordinate, "solver": solver,
        "search_start": float(start), "search_end": float(stop),
        "search_step": float(step) if solver != "brent" else None,
        "criterion": method,
        "generated_sets": generated,
        "total_sets": total,
        "prescriptions_per_set": size,
        "qualifying_generated_sets": hits,
        "qualifying_sets": hits + 1,
        "observed_SD_Gy": observed,
        "minimum_simulated_SD_Gy": minimum if full_distribution or (hits and not certified_hits) else None,
        "median_simulated_SD_Gy": float(np.median(sample_sd)) if full_distribution else None,
        "p_value": (hits + 1) / total,
        "seed": seed,
        **bounds,
        "simulated_SDs_Gy": sample_sd,
    }


def _simulation_summary(result):
    return {key: value for key, value in result.items() if key != "simulated_SDs_Gy"}


def export_simulation_csv(path, result):
    """Save the test settings and rank even if no optimization has been run."""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        summary = _simulation_summary(result)
        writer.writerow(summary)
        writer.writerow(summary.values())
        if result["simulated_SDs_Gy"] is not None:
            writer.writerow([])
            writer.writerow(["generated_set", "SD_Gy"])
            writer.writerows(enumerate(result["simulated_SDs_Gy"], 1))


def _prescription_p_text(result):
    return np.format_float_positional(result["p_value"], precision=8, fractional=False, trim="-")


def run_robustness(a, alpha_beta_values=None, progress=None):
    _report_progress(progress, 0, "Preparing robustness analysis")
    r = a["source_result"]
    start = float(r.get("search_start", r["q"][0]))
    stop = float(r.get("search_end", r["q"][-1]))
    step = float(r["search_step"]) if "search_step" in r else float(np.median(np.diff(r["q"])))
    search = {"coordinate": r["coordinate"], "solver": r["solver"]}
    rows = r["schedules"]
    sensitivity_values = [validated_alpha_beta(value) for value in (alpha_beta_values or [
        a["input_alpha_beta"] * 2 / 3, a["input_alpha_beta"], a["input_alpha_beta"] * 4 / 3
    ])]
    loo_count = len(rows) if len(rows) >= 3 else 0
    tasks = loo_count + len(sensitivity_values) + 1
    held_out = []
    if len(rows) >= 3:
        for omitted in range(len(rows)):
            subset = rows[:omitted] + rows[omitted + 1 :]
            fitted = analyze(
                a["input_alpha_beta"],
                start,
                stop,
                step,
                subset,
                method=a["method"],
                **search,
                bound_pct=a["bound_pct"],
                progress=_progress_span(progress, omitted / tasks, (omitted + .8) / tasks,
                                        f"Leave-one-out {omitted + 1} of {loo_count}"),
            )
            detail = build_analysis({"name": a["name"], "result": fitted},
                                     _progress_span(progress, (omitted + .8) / tasks,
                                                    (omitted + 1) / tasks), include_clinical=False)
            dq = detail["D_q"]
            retained = detail["models"]["RD"]
            held_out_eqd2 = float(evaluate(a["input_alpha_beta"], np.array([dq]), rows)[0, omitted])
            prescription = rows[omitted]
            deviation = held_out_eqd2 - retained["mean"]
            held_out.append(
                {
                    "omitted_prescription": prescription.name,
                    "fractionation": _fractionation_pair(
                        prescription.total_gy, prescription.fractions
                    ),
                    "D_q_Gy": dq,
                    "mean_EQD2_Gy": retained["mean"],
                    "sample_SD_Gy": retained["SD"],
                    "RSD_percent": retained["RSD"],
                    "eta_percent": retained["eta"],
                    "held_out_EQD2_Gy": held_out_eqd2,
                    "held_out_deviation_Gy": deviation,
                    "absolute_deviation_in_SD": (
                        abs(deviation) / retained["SD"] if retained["SD"] > 0 else None
                    ),
                    "absolute_deviation_percent": (
                        100 * abs(deviation) / abs(retained["mean"]) if retained["mean"] else None
                    ),
                    "boundary": detail["boundary"],
                }
            )
    sensitivity = []
    for index, ab in enumerate(sensitivity_values):
        task = loo_count + index
        fitted = analyze(ab, start, stop, step, rows, method=a["method"], bound_pct=a["bound_pct"],
                          **search,
                          progress=_progress_span(progress, task / tasks, (task + .8) / tasks,
                                                  f"α/β sensitivity {index + 1} of {len(sensitivity_values)}"))
        detail = build_analysis({"name": a["name"], "result": fitted},
                                 _progress_span(progress, (task + .8) / tasks, (task + 1) / tasks),
                                 include_clinical=False)
        sensitivity.append(
            {
                "alpha_beta_Gy": ab,
                "alpha_beta_change_percent": 100 * (ab / a["input_alpha_beta"] - 1),
                "D_q_change_Gy": detail["D_q"] - a["D_q"],
                "D_q_change_percent": (100 * (detail["D_q"] - a["D_q"]) / abs(a["D_q"])
                                       if a["D_q"] else None),
                "fitted_alpha_beta_Gy": detail["alpha_beta"],
                "D_q_Gy": detail["D_q"],
                "mean_EQD2_Gy": detail["models"]["RD"]["mean"],
                "SD_Gy": detail["models"]["RD"]["SD"],
                "RSD_percent": detail["models"]["RD"]["RSD"],
                "eta_percent": detail["models"]["RD"]["eta"],
                "boundary": detail["boundary"],
            }
        )
    # Horizontal-trend analysis uses the fitted profile, with a separate continuous slope check.
    grid = r["q"]
    doses = np.array([p.dose_per_fraction_gy for p in rows])
    centered = doses - doses.mean()
    flat = None
    trend_progress = _progress_span(progress, (tasks - 1) / tasks, 1)
    if float(centered @ centered) > 0:

        def slope(q):
            vals = evaluate(a["input_alpha_beta"], np.array([q]), rows)[0]
            return abs(float(centered @ (vals - vals.mean()) / (centered @ centered)))

        # Reuse the fitted grid instead of recalculating every prescription one q at a time.
        _report_progress(trend_progress, 0, "Finding the horizontal trend")
        j = int(np.nanargmin(np.abs(r["slope"])))
        qflat = (
            _bounded_minimum(slope, float(grid[j - 1]), float(grid[j + 1]),
                             progress=_progress_span(trend_progress, .1, .9,
                                                     "Refining the horizontal trend"))
            if 0 < j < len(grid) - 1
            else float(grid[j])
        )
        vals = evaluate(a["input_alpha_beta"], np.array([qflat]), rows)[0]
        flat = {
            "q_flat_Gy": qflat,
            "SD_Gy": float(vals.std(ddof=1)),
            "absolute_slope": slope(qflat),
        }
    _report_progress(progress, 1, "Robustness analysis complete")
    deviations = [row["held_out_deviation_Gy"] for row in held_out]
    standardized = [row for row in held_out if row["absolute_deviation_in_SD"] is not None]
    largest = max(standardized, key=lambda row: row["absolute_deviation_in_SD"], default=None)
    summary = {}
    for field in ("D_q_Gy", "mean_EQD2_Gy", "sample_SD_Gy", "RSD_percent", "eta_percent",
                  "held_out_deviation_Gy", "absolute_deviation_percent"):
        values = [row[field] for row in held_out if row[field] is not None]
        if values:
            summary["min_" + field] = min(values)
            summary["max_" + field] = max(values)
    a["robustness"] = {
        "ranges": summary,
        "leave_one_out": held_out,
        "alpha_beta_sensitivity": sensitivity,
        "horizontal_trend": flat,
        "held_out_RMSE_Gy": math.sqrt(np.mean(np.square(deviations))) if deviations else None,
        "within_two_SD": sum(
            abs(row["held_out_deviation_Gy"]) <= 2 * row["sample_SD_Gy"] for row in held_out
        ),
        "largest_standardized_deviation": largest,
    }
    return a["robustness"]


def _leave_one_out_agreement(robustness):
    rows = robustness["leave_one_out"]
    if not rows:
        return ""
    text = (f"{robustness['within_two_SD']} of {len(rows)} held-out EQD2 values were within "
            "two sample SDs of the respective retained-set means.")
    ranges = robustness["ranges"]
    text += (f" Leave-one-out Dq range {ranges['min_D_q_Gy']:.4f}–{ranges['max_D_q_Gy']:.4f} Gy.")
    if "max_absolute_deviation_percent" in ranges:
        text += f" Maximum absolute relative error {ranges['max_absolute_deviation_percent']:.2f}%."
    largest = robustness["largest_standardized_deviation"]
    if largest is not None:
        pct = largest["absolute_deviation_percent"]
        maximum = f"{largest['absolute_deviation_in_SD']:.2f} sample SDs"
        if pct is not None:
            maximum += f", or {pct:.2f}% of the corresponding predicted mean"
        return f"{text} The largest standardized deviation was {maximum}."
    return text


def _filename_stem(name):
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.findall(r"[A-Za-z0-9]+", ascii_name)
    return "".join(word[0].upper() + word[1:] for word in words)[:65] or "PrescriptionSet"


def _analysis_stem(name):
    return _filename_stem(name) + hashlib.sha256(name.encode()).hexdigest()[:6].upper()


def _latex_escape(value):
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "α": r"$\alpha$",
        "β": r"$\beta$",
        "η": r"$\eta$",
        "γ": r"$\gamma$",
        "²": r"$^2$",
        "⁻": r"$^-$",
        "¹": "1",
        "—": "---",
        "–": "--",
    }
    return "".join(mapping.get(c, c) for c in str(value)).replace(r"$^-$1", r"$^{-1}$")


def _analysis_value(value, digits=6):
    if value is None or isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}g}" if isinstance(value, (float, np.floating)) else str(value)


def write_excel_tables(path, tables):
    """Write each data table to its own worksheet."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell

    workbook = Workbook(write_only=True)
    for label, rows in tables.items():
        if not rows:
            continue
        sheet = workbook.create_sheet(label)
        sheet.freeze_panes = "A2"
        columns = list(rows[0])
        sheet.append(columns)
        for row in rows:
            cells = []
            for key in columns:
                value = row[key]
                if isinstance(value, str):
                    cell = WriteOnlyCell(sheet, value=value)
                    cell.data_type = "s"
                    cells.append(cell)
                else:
                    cells.append(value)
            sheet.append(cells)
    workbook.save(path)


def export_analysis_tables(a, folder, format="csv", *, include_grid=False):
    """Export one analyzed set; full-precision CSV/TSV/JSON or LaTeX tables."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = _analysis_stem(a["name"])
    tables = {
        "prescriptions": a["prescriptions"],
        "summary": [{"metric": k, "value": v} for k, v in analysis_summary(a)],
        "trends": [dict(model=model, **stats) for model, stats in a["models"].items()],
    }
    clinical = a.get("clinical")
    if clinical:
        rows = clinical_basic_summary(clinical)
        rows.append(("Logistic regression fit", clinical_logistic_summary(clinical)))
        tables["clinical_evaluation"] = [{"metric": key, "value": value} for key, value in rows]
        observations = _clinical_observation_rows(clinical)
        tables["clinical_observations"] = observations
        indices = a.get("comparison_indices", ())
        if len(indices) >= 2:
            tables["selected_observations"] = [observations[i] for i in indices]
            tables["clinical_comparison"] = [{"metric": key, "value": value}
                                              for key, value in clinical_comparison(clinical, indices)]
    if a["robustness"]:
        tables.update({k: v for k, v in a["robustness"].items() if isinstance(v, list)})
        robust_summary = {"held_out_RMSE_Gy": a["robustness"]["held_out_RMSE_Gy"],
                          "within_two_SD": a["robustness"]["within_two_SD"]}
        robust_summary.update(a["robustness"]["ranges"])
        robust_summary.update(a["robustness"]["horizontal_trend"] or {})
        tables["robustness_summary"] = [
            {"metric": k, "value": v} for k, v in robust_summary.items()
        ]
    if simulation := a.get("simulation"):
        tables["random_prescription_simulation"] = [
            _simulation_summary(simulation), *a.get("other_simulations", [])
        ]
        if simulation["simulated_SDs_Gy"] is not None:
            tables["simulated_prescription_sd"] = [
                {"generated_set": i, "SD_Gy": value}
                for i, value in enumerate(simulation["simulated_SDs_Gy"], 1)
            ]
    if include_grid:
        result = a["source_result"]
        reserves = rd_parameters(result["ab"], result["q"])[0]
        tables["optimization_grid"] = [
            {"q_Gy": float(q), "r": float(reserves[i]), "mean_EQD2_Gy": float(result["mean"][i]),
             "sample_SD_Gy": float(result["sample_sd"][i]), "SSE_Gy2": float(result["sse"][i]),
             "range_Gy": float(result["spread"][i]),
             **{p.name + " EQD2 (Gy)": float(value)
                for p, value in zip(result["schedules"], result["eqd2"][i], strict=True)}}
            for i, q in enumerate(result["q"])
        ]
    written = []
    if format == "xlsx":
        path = folder / f"{stem}AnalysisResults.xlsx"
        write_excel_tables(path, tables)
        written.append(path)
    elif format in ("csv", "tsv"):
        for label, rows in tables.items():
            if not rows:
                continue
            table_name = {"prescriptions": "PrescriptionDoseResults", "summary": "AnalysisSummary",
                          "trends": "EQD2TrendStatistics"}.get(label, _filename_stem(label))
            path = folder / f"{stem}{table_name}.{format}"
            with path.open("w", encoding="utf-8-sig", newline="") as fp:
                writer = csv.DictWriter(
                    fp, fieldnames=list(rows[0]), delimiter="\t" if format == "tsv" else ","
                )
                writer.writeheader()
                writer.writerows(rows)
            written.append(path)
    elif format == "json":
        path = folder / f"{stem}AnalysisResults.json"
        payload = {
            "name": a["name"],
            "alpha_beta": a["alpha_beta"],
            "D_q": a["D_q"],
            "tables": tables,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        written.append(path)
    elif format in ("tex", "latex"):
        path = folder / f"{stem}AnalysisTables.tex"
        lines = ["% Requires \\\\usepackage{graphicx} for wide tables."]
        headings = {
            "prescription": "Prescription",
            "D_Gy": r"$D$ (Gy)",
            "n": r"$n$",
            "d_Gy": r"$d$ (Gy)",
            "RD_BED_Gy": "RD BED (Gy)",
            "RD_EQD2_Gy": "RD EQD2 (Gy)",
            "LQ_BED_Gy": "LQ BED (Gy)",
            "LQ_EQD2_Gy": "LQ EQD2 (Gy)",
            "local_control_pct": r"Local tumor control (\%)",
            "RD_deviation_Gy": "RD deviation (Gy)",
            "RD_minus_LQ_Gy": "RD minus LQ (Gy)",
            "metric": "Quantity",
            "value": "Value",
            "model": "Model",
        }
        for label, rows in tables.items():
            if not rows:
                continue
            fields = list(rows[0])
            align = "l" + "r" * (len(fields) - 1)
            lines += [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\small",
                r"\caption{" + _latex_escape(a["name"] + " — " + label.replace("_", " ")) + r"}",
                r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{" + align + "}",
                r"\hline",
                " & ".join(headings.get(k, _latex_escape(k.replace("_", " "))) for k in fields)
                + r" \\",
                r"\hline",
            ]
            lines += [
                " & ".join(_latex_escape(_analysis_value(row[k])) for k in fields) + r" \\"
                for row in rows
            ]
            lines += [r"\hline", r"\end{tabular}}", r"\end{table}", ""]
        path.write_text("\n".join(lines), encoding="utf-8")
        written.append(path)
    else:
        raise ValueError("Choose CSV, Excel, TSV, LaTeX, or JSON.")
    return written


REPORT_FORMATS = {"Word": ".docx", "PDF": ".pdf", "LaTeX": ".tex"}
CALCULATOR_URL = "https://joliverapps.github.io/Unified-BED-Calculator/"
OPTIMIZER_URL = "https://github.com/JoliverApps/RD_Dq_Optimizer"


def _report_number(value, digits=2, *, signed=False):
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:{'+' if signed else ''}.{digits}f}"


def _clinical_span_text(clinical, label):
    ratio = clinical["lq_rd_span_ratio"]
    if ratio is None:
        return ""
    low, high = clinical["minimum"], clinical["maximum"]
    return (f"Over the observed local-control range of {low[1]:.1f}–{high[1]:.1f}% "
            f"for {label}, the RD EQD2 span was {clinical['rd_span']:.2f} Gy and "
            f"the LQ span was {clinical['lq_span']:.2f} Gy, or {ratio:.1f} times the RD span.")


def _clinical_report_blocks(detail, figure):
    blocks = [("heading", "Clinical Evaluation")]
    clinical = detail["clinical"]
    if clinical is None:
        return blocks + [("text", "The selected prescriptions have no recorded local tumor control rates.")]
    observations = _clinical_observation_rows(clinical)
    count = len(observations)
    mean, low, high = (clinical[key] for key in ("mean", "minimum", "maximum"))
    blocks.extend([
        ("text", f"Observed local tumor control was available for {count} of the "
         f"{len(detail['prescriptions'])} selected prescriptions. Their mean RD EQD2 was "
         f"{mean[0]:.2f} Gy (range {low[0]:.2f}–{high[0]:.2f} Gy), and their mean local control "
         f"was {mean[1]:.2f}% (range {low[1]:.1f}–{high[1]:.1f}%)."),
        ("table", "Recorded local tumor control and fitted RD EQD2. The prescription pair "
         "(D, n) gives the total dose in Gy and the number of fractions.",
         ("Prescription", "(D, n)", "RD EQD2 (Gy)", "Local tumor control (%)"),
         [(row["prescription"], row["fractionation"], _report_number(row["RD_EQD2_Gy"]),
           _report_number(row["local_control_pct"], 1)) for row in observations]
         + [("Mean", "", _report_number(mean[0]), _report_number(mean[1]))]),
    ])
    cluster = clinical["cluster"]
    if figure is not None:
        caption = ("Observed local tumor control versus fitted RD EQD2. Circles mark the "
                   "recorded observations. Labels give total dose in Gy and number of fractions. "
                   f"The dotted line marks mean local control ({mean[1]:.2f}%).")
        if cluster is not None:
            cluster_low, cluster_high = cluster["minimum"], cluster["maximum"]
            caption += (f" The shaded rectangle encloses {len(cluster['indices'])} prescriptions "
                        f"at {cluster_low[0]:.2f}–{cluster_high[0]:.2f} Gy RD EQD2 and "
                        f"{cluster_low[1]:.1f}–{cluster_high[1]:.1f}% local control.")
        blocks.append(("figure", figure, caption))
    for summary, label in ((clinical, "all recorded prescriptions"), (cluster, "the cluster")):
        sentence = _clinical_span_text(summary, label) if summary else ""
        if sentence:
            blocks.append(("text", sentence))
    return blocks


def _results_report_blocks(detail, figures):
    """Assemble the manuscript-style Results section for each output format."""
    from statistics import mean, stdev

    rows = detail["prescriptions"]
    rd = detail["models"]["RD"]
    n = len(rows)
    doses = [row["d_Gy"] for row in rows]
    beds = [row["RD_BED_Gy"] for row in rows]
    number = _report_number
    calibration = (f"Both models used α/β = {detail['alpha_beta']:g} Gy. "
                   f"RD used Dq = {detail['D_q']:.4f} Gy.")
    blocks = [
        ("title", "Results"),
        ("heading", "Selected Prescription Set"),
        ("text", f"{n} prescriptions were selected for {detail['name']}. "
         f"Doses per fraction ranged from {min(doses):.2f} to {max(doses):.2f} Gy. "
         "The prescription table gives total dose (D), fraction count (n), "
         "dose per fraction (d), RD and LQ EQD2, and RD BED."),
        ("heading", "Determination of Dq and EQD2 Agreement"),
        ("table", f"Selected prescriptions and their RD and LQ EQD2 and RD BED. {calibration}",
         ("Prescription", "D (Gy)", "n", "d (Gy)", "RD EQD2 (Gy)", "LQ EQD2 (Gy)", "RD BED (Gy)"),
         [(p["prescription"], f"{p['D_Gy']:.12g}", str(p["n"]), number(p["d_Gy"]),
           number(p["RD_EQD2_Gy"]), number(p["LQ_EQD2_Gy"]), number(p["RD_BED_Gy"])) for p in rows]
         + [("Mean ± SD", "", "", "", f"{rd['mean']:.2f} ± {rd['SD']:.2f}",
             f"{number(detail['models']['LQ']['mean'])} ± {number(detail['models']['LQ']['SD'])}"
             if detail["models"]["LQ"]["mean"] is not None else "N/A",
             f"{mean(beds):.2f} ± {stdev(beds):.2f}")]),
    ]
    result = detail["source_result"]
    metric, criterion, objective_label = {
        "sse": ("sse", "sum of squared deviations (SSE)", "SSE"),
        "range": ("spread", "range", "range"),
    }[detail["method"]]
    objective_unit = "Gy²" if metric == "sse" else "Gy"
    boundary_note = " The minimum was at a search endpoint." if detail["boundary"] else ""
    descriptors = (f"the corresponding RD pair (r, s) = ({detail['r']:.4f}, {detail['s']:.4f} Gy⁻¹)"
                   if detail["s"] is not None else f"the corresponding RD resilience r = {detail['r']:.4f}")
    blocks.append(("text",
        f"With a fixed α/β magnitude of {detail['input_alpha_beta']:g} Gy, "
        f"minimizing the {criterion} of RD EQD2 by {SOLVERS[result['solver']]} in {COORDINATES[result['coordinate']]} "
        f"yielded Dq = {detail['D_q']:.4f} Gy, with a minimum of "
        f"{result[metric][result['idx']]:.2f} {objective_unit} and {descriptors}. "
        f"The resulting distribution had a mean EQD2 of {rd['mean']:.2f} Gy, a sample SD of "
        f"{rd['SD']:.2f} Gy, and an RSD of {rd['RSD']:.2f}%, with values ranging from "
        f"{rd['minimum']:.2f} to {rd['maximum']:.2f} Gy.{boundary_note}"))
    for model in ("RD", "LQ"):
        eq, bed = detail["models"][model], detail["bed_stats"][model]
        if model == "LQ" and eq["mean"] is not None:
            blocks.append(("text", f"LQ yielded a mean EQD2 of {eq['mean']:.2f} Gy "
                           f"with a sample SD of {eq['SD']:.2f} Gy and an RSD of "
                           f"{number(eq['RSD'])}%, spanning {eq['minimum']:.2f} to {eq['maximum']:.2f} Gy."))
        blocks.append(("text", f"The {model} mean BED was {bed['mean']:.2f} Gy, with a span of "
                       f"{bed['full_range']:.2f} Gy and a sample SD of {bed['SD']:.2f} Gy."))
    simulation = detail["simulation"]
    blocks.append(("text",
        f"For the Monte Carlo test, each of the {simulation['generated_sets']:,} independently generated sets contained "
        f"{simulation['prescriptions_per_set']} prescriptions. Total dose was sampled uniformly "
        f"from the continuous interval {simulation['min_total_dose_Gy']:g} to "
        f"{simulation['max_total_dose_Gy']:g} Gy, and fraction count was independently sampled "
        f"uniformly from the integers {simulation['min_fraction_count']} through "
        f"{simulation['max_fraction_count']}. The simulation used the same parameterization, method and objective "
        f"over {result['search_start']:g} to {result['search_end']:g} "
        + (f"in increments of {result['search_step']:g} " if result["solver"] != "brent" else "") +
        f"(random seed {simulation['seed']}). "
        f"{simulation['qualifying_generated_sets']:,} of {simulation['generated_sets']:,} generated sets "
        f"had a sample SD at or below the observed SD of {simulation['observed_SD_Gy']:.2f} Gy. "
        f"Including the observed set gave B = {simulation['qualifying_sets']:,} among "
        f"M = {simulation['total_sets']:,} sets, yielding p = {_prescription_p_text(simulation)}."))
    for other in detail.get("other_simulations", []):
        if (other["total_sets"] == simulation["total_sets"] and other["seed"] == simulation["seed"]
                and any(other[k] != simulation[k] for k in SIMULATION_BOUND_KEYS)):
            blocks.append(("text", f"Using the same M and seed with bounds of "
                           f"{other['min_total_dose_Gy']:g}–{other['max_total_dose_Gy']:g} Gy and "
                           f"{other['min_fraction_count']}–{other['max_fraction_count']} fractions, "
                           f"{other['qualifying_generated_sets']:,} generated sets met the criterion, "
                           f"giving B = {other['qualifying_sets']:,} and p = {_prescription_p_text(other)}. "
                           f"The larger of the two p-values was "
                           f"{_prescription_p_text(max((other, simulation), key=lambda r: r['p_value']))}."))
    if simulation["minimum_simulated_SD_Gy"] is not None:
        sd_summary = f"The minimum generated SD was {simulation['minimum_simulated_SD_Gy']:.2f} Gy."
        if simulation["median_simulated_SD_Gy"] is not None:
            sd_summary += f" The median generated SD was {simulation['median_simulated_SD_Gy']:.2f} Gy."
        blocks.append(("text", sd_summary))
    blocks.append(("figure", figures["dispersion"],
        "EQD2 versus dose per fraction. Blue circles show RD values, the solid blue line marks "
        "the RD mean, and the shaded band extends one sample SD on either side."
        + (" The dotted black line shows the RD trend." if rd["slope"] is not None else "")
        + (" Open orange squares show LQ values, and the dash-dotted orange line marks the LQ mean."
           if detail["models"]["LQ"]["mean"] is not None else "")
        + (" The dotted orange line shows the LQ trend." if detail["models"]["LQ"]["slope"] is not None else "")
        + (" The dashed gold line marks the conventional reference."
           if detail["reference"] is not None else "")))
    if rd["slope"] is not None:
        trend = f"{rd['intercept']:.4f} {number(rd['slope'], 5, signed=True)}"
        blocks.extend([
            ("text", "The least-squares linear trend between EQD2 and dose per fraction was"),
            ("equation", f"EQD2(d) = {trend} d",
             rf"\widehat{{\mathrm{{EQD2}}}}(d)={trend}d,"),
            ("text", f"corresponding to an absolute excursion of {rd['delta_trend']:.3f} Gy "
             f"across the range of {min(doses):.2f} to {max(doses):.2f} Gy per fraction "
             f"and a relative increment in EQD2 of η = {rd['eta']:.3f}%."),
        ])
    blocks.append(("table", f"RD descriptors and EQD2 distribution. {calibration}", ("Quantity", "Value"), [
        ("Number of prescriptions", str(n)), ("Dq (Gy)", number(detail["D_q"], 4)),
        ("Resilience r", number(detail["r"], 4)), ("Sensitization rate s (Gy⁻¹)", number(detail["s"], 4)),
        (f"Minimum {objective_label} ({objective_unit})",
         number(result[metric][result["idx"]])),
        ("Mean EQD2 (Gy)", number(rd["mean"])), ("Sample SD (Gy)", number(rd["SD"])),
        ("RSD (%)", number(rd["RSD"])), ("Minimum EQD2 (Gy)", number(rd["minimum"])),
        ("Maximum EQD2 (Gy)", number(rd["maximum"])), ("EQD2 span (Gy)", number(rd["full_range"])),
        ("Linear EQD2 slope", number(rd["slope"], 5, signed=True)),
        ("Absolute trend excursion (Gy)", number(rd["delta_trend"], 3)), ("η (%)", number(rd["eta"], 3)),
    ]))
    blocks.append(("heading", "Descriptor Robustness"))
    lower, upper = detail["bounds"]
    measure = "sample SD" if detail["profile_measure"] == "sd" else "EQD2 range"
    if lower is not None and upper is not None:
        minimum = result["spread" if detail["profile_measure"] == "range" else "sample_sd"][result["idx"]]
        ceiling = minimum * (1 + detail["bound_pct"] / 100)
        blocks.append(("text",
            f"The interval in which {measure} remained within {detail['bound_pct']:g}% "
            f"of its minimum was {lower:.3f}–{upper:.3f} Gy, encompassing the optimum "
            f"of {detail['D_q']:.4f} Gy and corresponding to {measure} values no greater than "
            f"{ceiling:.2f} Gy compared with the minimum of {minimum:.2f} Gy."))
    else:
        limits = ", ".join(f"{side} {value:.3f} Gy" for side, value in
                           (("lower", lower), ("upper", upper)) if value is not None)
        sentence = f"The {detail['bound_pct']:g}% {measure} profile had a bound at {limits}." if limits else ""
        blocks.append(("text", f"At least one {measure} profile bound was outside the search interval."
                       + (f" {sentence}" if sentence else "")))
    profile = dict(profile_summary(detail))
    gradients = [number(v, 3, signed=True) for k, v in profile.items() if "gradient" in k]
    span = profile["Calibration span (Gy)"]
    span_text = (f"The calibration span was {span:.3f} Gy. " if span is not None
                 else "Gradients without a crossing are marked N/A. ")
    tied = profile["Points tied at the minimum"]
    minimum_text = ("The sampled profile had a single minimum. " if tied == 1 else
                    f"{tied} sampled points shared the minimum across "
                    f"{profile['Minimum regions on the sampled profile']} connected regions. ")
    blocks.append(("text", minimum_text + span_text + f"As q increased, the mean {measure} gradients from the "
                   f"lower bound to the optimum and from the optimum to the upper bound were "
                   f"{gradients[0]} and {gradients[1]} Gy/Gy, respectively."))
    blocks.append(("figure", figures["profile"],
        f"Optimization profile of RD-derived EQD2 dispersion across {COORDINATES[result['coordinate']]}. "
        "The marker identifies the minimum and the shading shows the profile bounds when both are available."))
    robust = detail["robustness"]
    held_out = robust["leave_one_out"]
    if held_out:
        omitted = min(held_out, key=lambda row: row["D_q_Gy"])
        highest = max(held_out, key=lambda row: row["D_q_Gy"])
        eta_values = [row["eta_percent"] for row in held_out if row["eta_percent"] is not None]
        eta_range = (f", while η ranged from {min(eta_values):.3f}% to {max(eta_values):.3f}%"
                     if eta_values else "")
        deviations = [row["held_out_deviation_Gy"] for row in held_out]
        blocks.extend([
            ("text", f"Leave-one-out fits gave Dq values from {omitted['D_q_Gy']:.4f} Gy "
             f"when omitting {omitted['omitted_prescription']} {omitted['fractionation']} to "
             f"{highest['D_q_Gy']:.4f} Gy when omitting {highest['omitted_prescription']} "
             f"{highest['fractionation']}. RSD ranged from "
             f"{min(row['RSD_percent'] for row in held_out):.2f}% to "
             f"{max(row['RSD_percent'] for row in held_out):.2f}%{eta_range}. Held-out EQD2 "
             f"deviations ranged from {min(deviations):+.2f} to {max(deviations):+.2f} Gy, "
             f"with an overall RMSE of {number(robust['held_out_RMSE_Gy'])} Gy."),
            ("table", "Leave-one-out recalibration. Omitted prescriptions are given as (D, n). "
             "The sample SD and mean refer to the retained prescriptions. "
             "The deviation e_P is the omitted prescription's EQD2 minus the retained-set mean, "
             "both evaluated at the recalibrated Dq.",
             ("Omitted prescription (D, n)", "Dq (Gy)", "Retained mean EQD2 (Gy)", "Sample SD (Gy)", "RSD (%)", "η (%)",
              "e_P (Gy)"),
             [(f"{row['omitted_prescription']} {row['fractionation']}",
               number(row["D_q_Gy"], 4), number(row["mean_EQD2_Gy"]),
               number(row["sample_SD_Gy"]), number(row["RSD_percent"]), number(row["eta_percent"], 3),
               number(row["held_out_deviation_Gy"], signed=True))
              for row in held_out]),
            ("text", _leave_one_out_agreement(robust)),
        ])
    else:
        blocks.append(("text", "Leave-one-out recalibration requires at least three prescriptions."))
    sensitivity = robust["alpha_beta_sensitivity"]
    alternatives = [row for row in sensitivity if not math.isclose(
        row["alpha_beta_Gy"], detail["input_alpha_beta"]
    )]
    if alternatives:
        results = [
            f"At α/β = {row['alpha_beta_Gy']:g} Gy, Dq was {row['D_q_Gy']:.4f} Gy, "
            + (f"a change of {number(row['D_q_change_percent'], 2, signed=True)}% from the primary fit, "
               if row["D_q_change_percent"] is not None else "")
            + ("at a search boundary. " if row["boundary"] else "at an interior optimum. ")
            + f"RSD was {number(row['RSD_percent'])}%"
            + (f", and η was {number(row['eta_percent'], 3)}%."
               if row["eta_percent"] is not None else ".")
            for row in alternatives
        ]
        blocks.append(("text", " ".join(results)))
    blocks.append(("table", "Sensitivity to the input α/β.",
        ("Input α/β (Gy)", "Dq (Gy)", "Dq shift (%)", "Mean EQD2 (Gy)", "SD (Gy)", "RSD (%)", "η (%)"),
        [(number(row["alpha_beta_Gy"]), number(row["D_q_Gy"], 4),
          number(row["D_q_change_percent"], 2, signed=True), number(row["mean_EQD2_Gy"]),
          number(row["SD_Gy"]), number(row["RSD_percent"]), number(row["eta_percent"], 3))
         for row in sensitivity]))
    blocks.extend([
        ("heading", "Online Calculator and Optimizer"),
        ("links", ("BED, EQD2, and inverse isoeffect calculator", CALCULATOR_URL),
         ("RD EQD2 Optimizer source and downloads", OPTIMIZER_URL)),
        *_clinical_report_blocks(detail, figures.get("clinical")),
    ])
    return blocks


def _report_column_widths(headings):
    count = len(headings)
    if count == 7 and headings[0].startswith("Omitted"):
        return (.25, .13, .16, .13, .10, .11, .12)
    if count == 7 and headings[0].startswith("Input"):
        return (.15, .14, .15, .17, .13, .13, .13)
    return {
        2: (.67, .33),
        4: (.39, .17, .19, .25),
        5: (.34, .14, .14, .14, .24),
        6: (.32, .11, .15, .10, .10, .22),
        7: (.28, .09, .06, .08, .16, .16, .17),
    }[count]


def _write_report_latex(path, blocks):
    lines = [
        r"\documentclass[11pt]{article}", r"\usepackage[T1]{fontenc}",
        r"\usepackage[margin=1in]{geometry}", r"\usepackage{array,float,graphicx,longtable,hyperref}",
        r"\begin{document}",
    ]
    for kind, *fields in blocks:
        if kind in ("title", "heading"):
            command = "section" if kind == "title" else "subsection"
            lines.append(f"\\{command}{{{_latex_escape(fields[0])}}}")
        elif kind == "text":
            lines.append(_latex_escape(fields[0]))
        elif kind == "equation":
            lines.extend([r"\begin{equation}\label{eq_results_EQD2_trend}",
                          fields[1], r"\end{equation}"])
        elif kind == "links":
            lines.append(r"\par ".join(
                rf"\href{{{url}}}{{{_latex_escape(label)}}}" for label, url in fields
            ))
        elif kind == "figure":
            figure, caption = fields
            lines.extend([r"\begin{figure}[H]", r"\centering",
                          rf"\includegraphics[width=\linewidth]{{{figure.name}}}",
                          rf"\caption{{{_latex_escape(caption)}}}", r"\end{figure}"])
        else:
            caption, headings, rows = fields
            first, *other = _report_column_widths(headings)
            columns = fr"@{{}}>{{\raggedright\arraybackslash}}p{{{first * .91:.3f}\linewidth}}" + "".join(
                fr">{{\centering\arraybackslash}}p{{{width * .91:.3f}\linewidth}}" for width in other
            ) + "@{}"
            header = " & ".join(rf"\textbf{{{_latex_escape(label)}}}" for label in headings) + r" \\"
            lines.extend([r"\begingroup", r"\small", r"\setlength{\tabcolsep}{3pt}",
                          rf"\begin{{longtable}}{{{columns}}}", rf"\caption{{{_latex_escape(caption)}}}\\",
                          r"\hline", header, r"\hline", r"\endfirsthead", r"\hline", header,
                          r"\hline", r"\endhead"])
            lines.extend(" & ".join(_latex_escape(value) for value in row) + r" \\" for row in rows)
            lines.extend([r"\hline", r"\end{longtable}", r"\endgroup"])
        lines.append("")
    path.write_text("\n".join([*lines, r"\end{document}", ""]), encoding="utf-8")


def _number_report_captions(blocks):
    numbers = {"figure": 0, "table": 0}
    for kind, *fields in blocks:
        if kind in numbers:
            numbers[kind] += 1
            index = 1 if kind == "figure" else 0
            fields[index] = f"{kind.title()} {numbers[kind]}. {fields[index]}"
        yield kind, fields


def _write_report_word(path, blocks):
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.shared import Inches, Pt
    from PIL import Image

    document = Document()
    section = document.sections[0]
    section.left_margin = section.right_margin = Inches(0.85)
    document.styles["Normal"].font.size = Pt(10.5)
    for kind, fields in _number_report_captions(blocks):
        if kind in ("title", "heading"):
            document.add_heading(fields[0], 1 if kind == "title" else 2)
        elif kind == "text":
            document.add_paragraph(fields[0])
        elif kind == "equation":
            document.add_paragraph(fields[0], style="Quote")
        elif kind == "links":
            for label, url in fields:
                paragraph = document.add_paragraph()
                relationship = paragraph.part.relate_to(
                    url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
                )
                hyperlink = OxmlElement("w:hyperlink")
                hyperlink.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id",
                              relationship)
                run = paragraph.add_run(label)
                run.underline = True
                hyperlink.append(run._element)
                paragraph._p.append(hyperlink)
        elif kind == "figure":
            figure, caption = fields
            with Image.open(figure) as image:
                width = min(6.6, 6.25 * image.width / image.height)
            picture = document.add_picture(str(figure), width=Inches(width))
            document.paragraphs[-1].paragraph_format.keep_with_next = True
            picture._inline.docPr.set("descr", caption)
            document.add_paragraph(caption, style="Caption")
        else:
            caption, headings, rows = fields
            document.add_paragraph(caption, style="Caption").paragraph_format.keep_with_next = True
            table = document.add_table(rows=1, cols=len(headings))
            table.style = "Table Grid"
            table.autofit = False
            usable_width = section.page_width - section.left_margin - section.right_margin
            for column, fraction in zip(table.columns, _report_column_widths(headings), strict=True):
                column.width = int(usable_width * fraction)
            for cell, label in zip(table.rows[0].cells, headings, strict=True):
                cell.paragraphs[0].add_run(label).bold = True
            table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for row in rows:
                for cell, value in zip(table.add_row().cells, row, strict=True):
                    cell.text = value
            for row in table.rows:
                for column, cell in zip(table.columns, row.cells, strict=True):
                    cell.width = column.width
    document.save(path)


def _write_report_pdf(path, blocks):
    from xml.sax.saxutils import escape

    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image,
        KeepTogether,
        LongTable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
    )

    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, filename in (("RD Sans", "DejaVuSans.ttf"), ("RD Sans Bold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    body = ParagraphStyle("Body", fontName="RD Sans", fontSize=10, leading=15, spaceAfter=8)
    heading = ParagraphStyle("Heading", parent=body, fontName="RD Sans Bold",
                             fontSize=13, leading=18, spaceBefore=10, keepWithNext=True)
    title = ParagraphStyle("Title", parent=heading, fontSize=19, leading=24)
    caption = ParagraphStyle("Caption", parent=body, fontSize=9, leading=12, keepWithNext=True)
    cell = ParagraphStyle("Cell", parent=body, fontSize=8, leading=11)
    header = ParagraphStyle("Header", parent=cell, fontName="RD Sans Bold")
    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=42, rightMargin=42,
                                 topMargin=42, bottomMargin=42, title="RD EQD2 Optimizer — Results")
    flow = []
    previous_kind = None
    for kind, fields in _number_report_captions(blocks):
        if kind in ("title", "heading", "text", "equation"):
            style = {"title": title, "heading": heading}.get(kind, body)
            flow.append(Paragraph(escape(fields[0]), style))
        elif kind == "links":
            for label, url in fields:
                flow.append(Paragraph(f'<link href="{escape(url)}" color="#174e74">'
                                      f'{escape(label)}</link>', body))
        elif kind == "figure":
            figure, legend = fields
            picture = Image(str(figure))
            scale = min((document.width - 12) / picture.imageWidth, 425 / picture.imageHeight)
            picture.drawWidth, picture.drawHeight = picture.imageWidth * scale, picture.imageHeight * scale
            figure_items = [picture, Spacer(1, 5), Paragraph(escape(legend), body)]
            if previous_kind == "heading":
                figure_items.insert(0, flow.pop())
            flow.append(KeepTogether(figure_items))
        else:
            label, headings, rows = fields
            flow.append(Paragraph(escape(label), caption))
            data = [[Paragraph(escape(value), header) for value in headings]] + [
                [Paragraph(escape(value), cell) for value in row] for row in rows
            ]
            width = document.width - 12
            flow.append(LongTable(data, colWidths=[width * part for part in _report_column_widths(headings)],
                                  repeatRows=1,
                                  style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                         ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef2")),
                                         ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#8092a1")),
                                         ("LINEBELOW", (0, 1), (-1, -1), .25, colors.HexColor("#d3dae0"))]))
            flow.append(Spacer(1, 12))
        previous_kind = kind
    document.build(flow)


def export_complete_report(
    analysis, destination, format_name, alpha_beta_values=None, progress=None, *,
    samples=None, seed=None, bounds=None, full_distribution=None,
):
    """Export one set with robustness, the Monte Carlo test, and figures."""
    import shutil
    import tempfile
    from itertools import count

    bounds = _validated_simulation_bounds(bounds) if bounds is not None else None
    detail = dict(analysis)
    run_robustness(detail, alpha_beta_values, _progress_span(progress, 0, .30))
    test_progress = _progress_span(progress, .30, .64)
    saved = detail.get("simulation")
    if (not saved or (samples is not None and saved["total_sets"] != samples)
            or (seed is not None and saved["seed"] != seed)
            or (bounds is not None and any(saved.get(key) != value for key, value in bounds.items()))
            or (full_distribution and saved["simulated_SDs_Gy"] is None)):
        detail["simulation"] = run_prescription_simulation(
            detail, DEFAULT_SIMULATION_SETS if samples is None else samples,
            seed=DEFAULT_SIMULATION_SEED if seed is None else seed, bounds=bounds,
            full_distribution=bool(full_distribution), progress=test_progress,
        )
    if saved and any(saved[k] != detail["simulation"][k] for k in SIMULATION_BOUND_KEYS):
        detail["other_simulations"] = [_simulation_summary(saved)]
    destination = Path(destination)
    latex = format_name == "LaTeX"
    directory = destination if latex else destination.parent
    with tempfile.TemporaryDirectory(prefix=".rd-report-", dir=directory) as scratch:
        scratch = Path(scratch)
        suffix = ".pdf" if latex else ".png"
        result = {"coordinate": detail["source_result"]["coordinate"], "sets": [{"name": detail["name"], "result": detail["source_result"]}],
                  "method": detail["method"]}
        figures = {
            "dispersion": scratch / _plot_filename("dispersion", detail, suffix),
            "profile": scratch / _plot_filename("profile", result, suffix),
        }
        _report_progress(progress, .67, "Rendering EQD2 dispersion")
        export_dispersion_plot(detail, figures["dispersion"], show_summary=False, show_labels=False)
        _report_progress(progress, .76, "Rendering optimization profile")
        export_image(result, figures["profile"])
        if detail["clinical"] is not None:
            _report_progress(progress, .83, "Rendering observed local tumor control")
            figures["clinical"] = scratch / _plot_filename("clinical", detail["clinical"], suffix)
            export_clinical_plot(detail["clinical"], figures["clinical"],
                                 show_summary=False, show_clinical_trend=False)
        blocks = _results_report_blocks(detail, figures)
        _report_progress(progress, .91, "Writing the Results report")
        filename = "CompleteResultsReport" + REPORT_FORMATS[format_name]
        writer = {"LaTeX": _write_report_latex, "Word": _write_report_word, "PDF": _write_report_pdf}[format_name]
        writer(scratch / filename, blocks)
        _report_progress(progress, .99, "Finalizing the Results report")
        if latex:
            base = "CompleteResultsReportFor" + _analysis_stem(detail["name"])
            for index in count():
                bundle = directory / (base if index == 0 else f"{base}_{index + 1}")
                try:
                    bundle.mkdir()
                except FileExistsError:
                    continue
                break
            try:
                for path in [*figures.values(), scratch / filename]:
                    path.replace(bundle / path.name)
            except OSError:
                shutil.rmtree(bundle)
                raise
            destination = bundle / filename
        else:
            (scratch / filename).replace(destination)
    return destination


def _figure_renderer(fig):
    from matplotlib.backends.backend_agg import RendererAgg

    return RendererAgg(max(1, int(fig.bbox.width)), max(1, int(fig.bbox.height)), fig.dpi)


def _draw_plot_legend(ax, style, location, handles, *, columns=1, scale=1, anchor=None):
    return ax.legend(handles=handles, loc=location, ncol=columns, bbox_to_anchor=anchor,
                     prop=_plot_font(style, style["legend_font"] * scale),
                     facecolor="white", framealpha=1, edgecolor="#dce4e8")


def _place_profile_legend(ax, handles, minima, settings):
    """Keep the profile scale and choose an inside position clear of the minima."""
    from matplotlib.transforms import Bbox

    renderer = _figure_renderer(ax.figure)
    bounds = ax.get_window_extent(renderer)
    clearance = renderer.points_to_pixels(settings["minimum_size"] / 2 + 6)
    markers = []
    for x, y in ax.transData.transform(minima) if minima else ():
        box = Bbox.from_bounds(x - clearance, y - clearance, 2 * clearance, 2 * clearance)
        if box.overlaps(bounds):
            markers.append(box)

    def make_legend(location, anchor=None, max_height=0.88 * bounds.height):
        columns = 1 if location in ("center left", "center right") else min(2, len(handles))
        legend = _draw_plot_legend(ax, settings, location, handles, columns=columns, anchor=anchor)
        box = legend.get_window_extent(renderer)
        scale = min(1, 0.92 * bounds.width / box.width, max_height / box.height)
        if scale < 1:
            legend = _draw_plot_legend(ax, settings, location, handles, columns=columns,
                                       scale=scale, anchor=anchor)
        return legend

    preferred = settings["legend_location"]
    for location in dict.fromkeys((preferred, *PLOT_POSITIONS)):
        legend = make_legend(location)
        box = legend.get_window_extent(renderer)
        if not any(box.overlaps(marker) for marker in markers):
            return legend

    # If the corners and sides are occupied, fit the legend into the largest
    # clear horizontal band, without rescaling the plotted data.
    gaps = []
    cursor = bounds.y0
    for marker in sorted(markers, key=lambda mark: mark.y0):
        if marker.y0 > cursor:
            gaps.append((marker.y0 - cursor, cursor))
        cursor = max(cursor, marker.y1)
    gaps.append((max(0, bounds.y1 - cursor), cursor))
    height, bottom = max(gaps)
    if height > 0:
        center = (bottom + height / 2 - bounds.y0) / bounds.height
        return make_legend("center", (0.5, center), max_height=0.92 * height)
    return make_legend(preferred)


def _label_plot_points(ax, points, style):
    """Place point labels inside the axes, avoiding other labels and the legend."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    points = list(points)
    if not points:
        return
    font = _plot_font(style, style.get("point_label_font", DEFAULT_PLOT_SETTINGS["point_label_font"]))
    fig = ax.figure
    renderer = _figure_renderer(fig)
    scale = fig.dpi / 72
    bounds = ax.get_window_extent(renderer).padded(-4 * scale)
    positions = [ax.transData.transform((x, y)) for _, x, y, _ in points]
    occupied = [Bbox.from_bounds(x - 4 * scale, y - 4 * scale, 8 * scale, 8 * scale)
                for x, y in positions]
    occupied += [text.get_window_extent(renderer).padded(2 * scale)
                 for text in ax.texts if text.get_visible()]
    legend = ax.get_legend()
    if legend is not None and legend.get_visible():
        occupied.append(legend.get_window_extent(renderer).padded(2 * scale))
    placed = []
    for (label, x, y, color), anchor in zip(points, positions, strict=True):
        # One label suffices when the RD and LQ markers for a prescription coincide.
        if any(
            label == old_label and np.linalg.norm(anchor - old_anchor) < 10 * scale
            for old_label, old_anchor in placed
        ):
            continue
        text = Text(text=label, fontproperties=font)
        text.set_figure(fig)
        extent = text.get_window_extent(renderer)
        width, height = extent.width + 3 * scale, extent.height + 3 * scale
        candidates = []
        for ring in range(7):
            gap = (6 + ring * 9) * scale
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1),
                           (0, 1), (0, -1), (1, 0), (-1, 0)):
                center = anchor + [dx * (width / 2 + gap), dy * (height / 2 + gap)]
                center = np.clip(center, [bounds.x0 + width / 2, bounds.y0 + height / 2],
                                 [bounds.x1 - width / 2, bounds.y1 - height / 2])
                box = Bbox.from_bounds(center[0] - width / 2, center[1] - height / 2,
                                       width, height)
                overlap = sum(max(0, min(box.x1, other.x1) - max(box.x0, other.x0))
                              * max(0, min(box.y1, other.y1) - max(box.y0, other.y0))
                              for other in occupied)
                distance = float(np.sum((center - anchor) ** 2))
                candidates.append((overlap * 1000 + distance, center, box))
        _, center, box = min(candidates, key=lambda item: item[0])
        offset = (center - anchor) / scale
        annotation = ax.annotate(
            label, (x, y), xytext=offset, textcoords="offset points",
            ha="center", va="center", fontproperties=font, color=color, zorder=7,
            clip_on=True, annotation_clip=True,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.5,
                        "shrinkA": 2, "shrinkB": 5},
        )
        annotation.set_gid("prescription-label")
        occupied.append(box.padded(2 * scale))
        placed.append((label, anchor))


DISPERSION_OVERLAYS = {
    "show_rd_trend": "Show RD linear trend",
    "show_lq_trend": "Show LQ linear trend",
    "show_reference": "Show reference EQD2 line",
    "show_rd_mean": "Show RD mean line",
    "show_lq_mean": "Show LQ EQD2 mean line",
    "show_sd_band": "Show RD standard deviation band",
    "show_trend_equations": "Show linear fit equations",
}

CLINICAL_OVERLAYS = {
    "show_mean": "Show mean local tumor control line",
    "show_clinical_trend": "Show linear regression line",
    "show_cluster": "Show prescription cluster",
}


def draw_dispersion_plot(fig, a, show_lq=True, show_labels=True, show_ci=True, reference=None,
                         show_summary=True, style=None, *, show_rd_trend=True, show_lq_trend=True,
                         show_reference=True, show_rd_mean=True, show_lq_mean=True, show_sd_band=True,
                         show_trend_equations=True):
    """Plot prescription EQD2 values and fitted trends against dose per fraction."""
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    fig.clear()
    fig.set_facecolor("white")
    ax = fig.add_axes([0.115, 0.12, 0.86, 0.78])
    rows = sorted(a["prescriptions"], key=lambda p: p["d_Gy"])
    d = np.array([p["d_Gy"] for p in rows])
    rd = np.array([p["RD_EQD2_Gy"] for p in rows])
    lq = np.array([p["LQ_EQD2_Gy"] for p in rows])
    show_lq = show_lq and a["models"]["LQ"]["mean"] is not None
    if style is None:
        style = plot_output_defaults("dispersion", a, {"show_lq": show_lq})
    stats = a["models"]["RD"]
    blue = (style or {}).get("curve_color") or "#1f77b4"
    marker_size = (style or {}).get("minimum_size")
    orange = "#d95f02"
    y_ranges = [rd]
    if show_sd_band:
        # The opaque band renders consistently in EPS and raster formats.
        ax.axhspan(
            stats["mean"] - stats["SD"], stats["mean"] + stats["SD"],
            color="#e0ecf5", label=r"RD mean $\pm$ SD", zorder=0,
        )
        y_ranges.append([stats["mean"] - stats["SD"], stats["mean"] + stats["SD"]])
    if show_rd_mean:
        ax.axhline(stats["mean"], color=blue, lw=2, label="RD mean")
        y_ranges.append([stats["mean"]])
    reference = reference if show_reference else None
    if reference is not None:
        ax.axhline(
            reference, color="gold", ls="--", lw=1.8, label="Reference EQD2"
        )
        y_ranges.append([reference])
    line = np.linspace(float(d.min()), float(d.max()), 200)
    if show_rd_trend and stats["slope"] is not None:
        trend = stats["intercept"] + stats["slope"] * line
        ax.plot(line, trend, "k:", lw=1.8, label="RD linear fit")
        y_ranges.append(trend)
    ax.scatter(d, rd, s=marker_size**2 if marker_size is not None else 60, c=blue,
               edgecolors="black", linewidths=0.7, label="RD EQD2", zorder=4)
    if show_lq:
        y_ranges.append(lq)
        ls = a["models"]["LQ"]
        if show_lq_mean:
            ax.axhline(ls["mean"], color=orange, ls="-.", lw=2, label="LQ mean")
            y_ranges.append([ls["mean"]])
        if show_lq_trend and ls["slope"] is not None:
            trend = ls["intercept"] + ls["slope"] * line
            ax.plot(
                line,
                trend,
                color=orange,
                ls=":",
                lw=1.8,
                label="LQ linear fit",
            )
            y_ranges.append(trend)
        ax.scatter(
            d,
            lq,
            s=(marker_size * 9 / math.sqrt(60))**2 if marker_size is not None else 81,
            facecolors="none",
            edgecolors=orange,
            marker="s",
            lw=1.5,
            label="LQ EQD2",
            zorder=5,
        )
    ax.set_xlim(float(d.min()) - 0.20, float(d.max()) + 0.25)
    visible = np.concatenate([rd, lq]) if show_lq else rd
    high = max(float(visible.max()), reference or 0)
    if show_sd_band:
        high = max(high, stats["mean"] + stats["SD"])
    # Use a minimum upper limit of 140 Gy and expand for larger values.
    upper = max(140.0, 20.0 * math.ceil(high * 1.08 / 20.0))
    lower = min(0.0, 20.0 * math.floor(float(visible.min()) * 1.08 / 20.0))
    ax.set_ylim(lower, upper)
    if float(np.ptp(d)) <= 10:
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9, min_n_ticks=3))
    if upper <= 200:
        ax.yaxis.set_major_locator(MultipleLocator(20.0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=3))
    ax.grid(True, color="#b7b7b7", alpha=0.25, ls=":", lw=0.8)
    ax.set_ylabel(DISPERSION_Y_LABEL)
    ax.set_xlabel(DISPERSION_X_LABEL)
    ax.xaxis.set_label_coords(0.5, -0.10)
    fig.suptitle(style["title"], y=0.98)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    order = [
        "RD EQD2",
        "RD linear fit",
        "RD mean",
        r"RD mean $\pm$ SD",
    ]
    if show_lq:
        order += [
            "LQ EQD2",
            "LQ linear fit",
            "LQ mean",
        ]
    if reference is not None:
        order.append("Reference EQD2")
    points = [(f"{p['D_Gy']:g}/{p['n']}", x, y, blue)
              for p, x, y in zip(rows, d, rd, strict=True)]
    if show_lq:
        points += [(f"{p['D_Gy']:g}/{p['n']}", x, y, orange)
                   for p, x, y in zip(rows, d, lq, strict=True)]
    observations = [(x, y) for _, x, y, _ in points]
    _apply_analysis_plot_style(fig, ax, style)
    legend = None
    if style["show_legend"]:
        extent = _plot_y_extent(y_ranges)
        legend = _place_plot_legend(
            ax, ((d.min(), d.max()), extent), style, observations=observations,
            stats_location=style.get("stats_location") if show_summary else None,
            handles=[by_label[label] for label in order if label in by_label],
        )
        if extent[0] >= 0 and style["y_min"] == "":
            _hide_negative_ticks(ax)
    if show_summary:
        lines = []
        models = [("RD", show_rd_mean)]
        if show_lq:
            models.append(("LQ", show_lq_mean))
        for model, show_mean in models:
            summary = a["models"][model]
            if show_mean:
                lines.append(f"{model} mean: {summary['mean']:.2f} Gy")
            lines.append(f"{model} SD: {summary['SD']:.2f} Gy")
            if show_ci:
                lines.append(f"{model} 95% CI: {summary['CI95_lower']:.2f}–{summary['CI95_upper']:.2f} Gy")
            slope = summary["slope"]
            if show_trend_equations and slope is not None:
                sign = "+" if slope >= 0 else "-"
                lines.append(
                    rf"$\mathrm{{EQD2}}_{{\mathrm{{{model}}}}}$ fit: "
                    rf"${summary['intercept']:.4f} {sign} {abs(slope):.4f}\,d$"
                )
        if reference is not None:
            lines.append(f"Reference EQD2: {reference:.2f} Gy")
        _place_plot_stats(ax, "\n".join(lines), observations, legend, style)
    if show_labels:
        _label_plot_points(ax, points, style)
    return ax


def _place_plot_stats(ax, content, observations, legend, style):
    from matplotlib.transforms import Bbox

    renderer = _figure_renderer(ax.figure)
    bounds = ax.get_window_extent(renderer)
    marker_pad = renderer.points_to_pixels(style.get("minimum_size", 8) / 2 + 4)
    markers = [Bbox.from_bounds(x - marker_pad, y - marker_pad, 2 * marker_pad, 2 * marker_pad)
               for x, y in ax.transData.transform(observations)]
    legend_box = legend.get_window_extent(renderer).padded(renderer.points_to_pixels(4)) if legend else None
    text = ax.text(0, 0, content, transform=ax.transAxes,
                   fontproperties=_plot_font(style, style["summary_font"]),
                   multialignment="left", linespacing=1.2, zorder=6,
                   bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 2.0})
    size = text.get_window_extent(renderer)
    text.set_fontsize(text.get_fontsize() * min(1, 0.88 * bounds.width / size.width,
                                             0.88 * bounds.height / size.height))
    preferred = style.get("stats_location", DEFAULT_PLOT_SETTINGS["stats_location"])

    def place(location):
        vertical, _, horizontal = location.partition(" ")
        horizontal = horizontal or "center"
        va = {"upper": "top", "center": "center", "lower": "bottom"}[vertical]
        text.set(position=({"left": 0.025, "center": 0.5, "right": 0.975}[horizontal],
                           {"bottom": 0.025, "center": 0.5, "top": 0.975}[va]), ha=horizontal, va=va)

    def collisions(location):
        place(location)
        box = text.get_window_extent(renderer).padded(renderer.points_to_pixels(2))
        return (legend_box is not None and box.overlaps(legend_box),
                location != preferred, sum(box.overlaps(marker) for marker in markers))

    font_size = text.get_fontsize()
    for scale in (1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
        text.set_fontsize(font_size * scale)
        score, location = min(
            ((collisions(candidate), candidate) for candidate in PLOT_POSITIONS), key=lambda item: item[0]
        )
        if not score[0]:
            break
    place(location)


def _plot_y_extent(ranges):
    return min(np.min(values) for values in ranges), max(np.max(values) for values in ranges)


def _hide_negative_ticks(ax):
    from matplotlib.ticker import FixedLocator

    if ax.get_ylim()[0] < 0:
        ticks = ax.get_yticks()
        ax.yaxis.set_major_locator(FixedLocator(ticks[ticks >= 0]))


def _place_plot_legend(ax, extent, style, *, observations, handles=None, stats_location=None):
    """Reserve space if needed to keep the legend clear of the observations."""
    from matplotlib.transforms import Bbox, TransformedBbox

    renderer = _figure_renderer(ax.figure)
    bounds = ax.get_window_extent(renderer)
    limits = (ax.get_xlim(), ax.get_ylim())
    location = style["legend_location"]
    if location == "best":
        edges = ((1, 0, "lower center"), (1, 1, "upper center"),
                 (0, 0, "center left"), (0, 1, "center right"))

        def free_space(candidate):
            axis, end, anchor = candidate
            low, high = limits[axis]
            gap = high - extent[axis][end] if end else extent[axis][end] - low
            return (anchor != stats_location, gap / (high - low))

        location = max(edges, key=free_space)[2]
    horizontal = location in ("center left", "center right")
    at_end = location.startswith("upper") or location in ("center", "center right")
    axis = 0 if horizontal else 1
    low, high = limits[axis]
    view = bounds.intervalx if horizontal else bounds.intervaly

    def depth(box):
        ends = box.intervalx if horizontal else box.intervaly
        return view[1] - ends[0] if at_end else ends[1] - view[0]

    # Keep the requested font if either layout fits. On small axes, use the layout
    # that can retain the largest font while leaving room for the data.
    layouts = []
    for count in ((1, 2) if horizontal else (2, 1)):
        legend = _draw_plot_legend(ax, style, location, handles, columns=count)
        box = legend.get_window_extent(renderer)
        ratio = min(1, 0.94 * bounds.width / box.width, 0.94 * bounds.height / box.height,
                    0.48 * (view[1] - view[0]) / (box.height if location == "center" else depth(box)))
        if ratio == 1:
            break
        layouts.append((ratio, count))
    else:
        ratio, count = max(layouts)
        legend = _draw_plot_legend(ax, style, location, handles, columns=count, scale=ratio)
        box = legend.get_window_extent(renderer)

    length = view[1] - view[0]
    gap = min(renderer.points_to_pixels(10), 0.12 * length)
    if location == "center":
        padded = box.padded(gap)
        if not any(padded.contains(*point) for point in ax.transData.transform(observations)):
            return legend
    fraction = min(0.8, (depth(box) + gap) / length)
    data_edge = extent[axis][int(at_end)]
    edge = float(np.clip(data_edge, low, high))
    set_limits = ax.set_xlim if horizontal else ax.set_ylim
    if at_end:
        set_limits(low, max(high, low + (edge - low) / (1 - fraction)))
    else:
        set_limits(min(low, high - (high - edge) / (1 - fraction)), high)

    clipped = data_edge > high if at_end else data_edge < low
    if clipped:
        # Keep zoomed-out data from reappearing in the legend strip.
        clip_edge = (depth(box) + gap / 2) / length
        start, end = (0, 1 - clip_edge) if at_end else (clip_edge, 1)
        region = (start, 0, end, 1) if horizontal else (0, start, 1, end)
        clip_box = TransformedBbox(Bbox.from_extents(*region), ax.transAxes)
        for artist in (*ax.lines, *ax.collections, *ax.patches):
            artist.set_clip_on(True)
            artist.set_clip_box(clip_box)
    return legend


def draw_clinical_plot(
    fig, clinical, show_labels=True, show_summary=True, style=None, *,
    show_logistic=False, show_logistic_ci=False, show_mean=True, show_clinical_trend=True,
    show_cluster=True,
):
    """Plot observations, descriptive statistics, and the optional logistic regression curve."""
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedLocator, MaxNLocator, PercentFormatter

    fig.clear()
    fig.set_facecolor("white")
    if clinical is None:
        fig.text(0.5, 0.5, "Enter local tumor control for a selected prescription to see its EQD2 here.",
                 ha="center", va="center", wrap=True)
        return
    if style is None:
        style = plot_output_defaults("clinical", clinical)

    height_pt = max(1, fig.get_figheight() * 72)
    bottom = min(0.28, 42 / height_pt)
    top = 1 - min(0.28, 52 / height_pt)
    ax = fig.add_axes([0.14, bottom, 0.81, top - bottom])
    eqd2, control = clinical["points"].T
    low, high = clinical["minimum"], clinical["maximum"]
    x_extent = (low[0], high[0])
    dose_grid = np.linspace(low[0], high[0], 160)
    y_ranges = [control]
    cluster = clinical["cluster"]
    if show_cluster and cluster is not None:
        span = cluster["maximum"] - cluster["minimum"]
        ax.add_patch(
            Rectangle(cluster["minimum"], *span, facecolor="#cfe8e1",
                      edgecolor="#397c70", linewidth=1.2, label="Prescription cluster", zorder=1)
        )
    color = (style or {}).get("curve_color") or "#16384b"
    marker_size = (style or {}).get("minimum_size", math.sqrt(44))
    ax.scatter(eqd2, control, marker="o", s=marker_size**2, color=color, edgecolor="white", linewidth=0.7,
               label="Observed local tumor control", zorder=5, clip_on=False)
    if show_mean:
        ax.axhline(clinical["mean"][1], color="#6b7785", linestyle=":", label="Mean local tumor control")
    trend = clinical["linear"]
    if show_clinical_trend and trend is not None:
        values = clinical["mean"][1] + trend["slope"] * (dose_grid - clinical["mean"][0])
        ax.plot(dose_grid, values, color="#44566c", linestyle="--", label="Linear regression")
        y_ranges.append(values)
    x_pad = max(1.0, (high[0] - low[0]) * 0.12)
    x_limits = (low[0] - x_pad, high[0] + x_pad)
    fit = clinical["logistic"] if show_logistic else None
    if fit is not None:
        fit_grid = np.linspace(*x_limits, 160)
        fit_bed = fit_grid * fit["bed_per_eqd2"]
        values = _logistic_control_prediction(fit, fit_bed)
        (fit_line,) = ax.plot(fit_grid, values, color="#a34819", linewidth=1.8,
                              label="Logistic regression fit")
        y_ranges.append(values)
        interval = _logistic_control_interval(fit, fit_bed) if show_logistic_ci else None
        if interval is not None:
            band = ax.fill_between(fit_grid, *interval, facecolor="#f2ded4", edgecolor="none",
                                   zorder=0.3, label="Logistic fit 95% CI")
            y_ranges.extend(interval)
    extent = _plot_y_extent(y_ranges)
    low_y, high_y = np.clip(extent, 0, 100)
    y_pad = max(2.5, (high_y - low_y) * 0.12)
    ax.set(xlim=x_limits,
           ylim=(max(0, low_y - y_pad), min(100, high_y + y_pad)),
           xlabel=CLINICAL_X_LABEL, ylabel=CLINICAL_Y_LABEL)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_axisbelow(True)
    ax.grid(color="#dce4e8", linestyle=":")
    fig.suptitle(CLINICAL_TITLE, y=0.975)
    _apply_analysis_plot_style(fig, ax, style)
    legend = None
    if style["show_legend"]:
        legend = _place_plot_legend(
            ax, (x_extent, extent), style, observations=clinical["points"],
            stats_location=style.get("stats_location") if show_summary else None,
        )
    if fit is not None and ax.get_xlim() != x_limits:
        fit_grid = np.linspace(*ax.get_xlim(), 160)
        fit_bed = fit_grid * fit["bed_per_eqd2"]
        fit_line.set_data(fit_grid, _logistic_control_prediction(fit, fit_bed))
        if interval is not None:
            band.set_data(fit_grid, *_logistic_control_interval(fit, fit_bed))
    if show_summary:
        lines = [
            f"Mean LTC: {clinical['mean'][1]:.2f}%",
            f"Mean RD EQD2: {clinical['mean'][0]:.2f} Gy",
            f"LTC span: {high[1] - low[1]:.2f} pp",
            f"RD EQD2 span: {clinical['rd_span']:.2f} Gy",
        ]
        if show_clinical_trend and trend is not None and trend["r_squared"] is not None:
            lines.append(rf"Linear fit $R^2$: {trend['r_squared']:.3f}")
        if fit is not None:
            bed50 = fit["bed50_Gy"]
            if bed50 is None:
                lines.append(r"Logistic $\mathrm{BED}_{50}$: No positive value")
            else:
                lines.extend([
                    rf"Logistic $\mathrm{{BED}}_{{50}}$: {bed50:.2f} Gy",
                    rf"Logistic $\gamma_{{50}}$: {fit['gamma50']:.3g}",
                ])
        _place_plot_stats(ax, "\n".join(lines), clinical["points"], legend, style)
    y_min, y_max = ax.get_ylim()
    if (y_min < 0 or y_max > 100) and max(0, y_min) < min(100, y_max):
        ticks = MaxNLocator(nbins=7).tick_values(max(0, y_min), min(100, y_max))
        ax.yaxis.set_major_locator(FixedLocator(ticks[(ticks >= 0) & (ticks <= 100)]))
    if show_labels:
        _label_plot_points(ax, [(f"{row['D_Gy']:g}/{row['n']}", x, y, color)
                               for row, x, y in zip(clinical["observations"], eqd2, control, strict=True)],
                           style)


def _apply_analysis_plot_style(fig, axis, style):
    title = fig.texts[0]
    title.set(text=style["title"], visible=style["show_title"],
              fontproperties=_plot_font(style, style["title_font"], bold=style["bold_title"]))
    axis_font = _plot_font(style, style["axis_font"], bold=style["bold_axis_labels"])
    for label, text in ((axis.xaxis.label, style["x_label"]), (axis.yaxis.label, style["y_label"])):
        label.set(text=text, fontproperties=axis_font)
    if any(style[key] != "" for key in ("y_min", "y_max")):
        low, high = axis.get_ylim()
        low = low if style["y_min"] == "" else style["y_min"]
        high = high if style["y_max"] == "" else style["y_max"]
        if low >= high:
            raise ValueError("Vertical minimum must be smaller than vertical maximum.")
        axis.set_ylim(low, high)
    _style_plot_ticks(axis, style)
    for line in axis.lines:
        if style["line_style"] != "Default":
            line.set_linestyle(style["line_style"])
        if style["line_width"] != "":
            line.set_linewidth(style["line_width"])
    if style["show_grid"]:
        axis.grid(True, linestyle=style["grid_style"], alpha=style["grid_alpha"])
    else:
        axis.grid(False)


def _export_analysis_plot(kind, data, filename, ppi, style=None, **options):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ppi = _validated_ppi(ppi)
    path = Path(filename)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("Image format must be PDF, JPG, PNG, EPS, or SVG.")
    if style is None:
        style = plot_output_defaults(kind, data, options)
    fig = Figure(figsize=(style["width_in"], style["height_in"]), dpi=100)
    FigureCanvasAgg(fig)
    draw = draw_dispersion_plot if kind == "dispersion" else draw_clinical_plot
    draw(fig, data, style=style, **options)
    if path.suffix.lower() == ".eps":
        for axis in fig.axes:
            for line in axis.get_xgridlines() + axis.get_ygridlines():
                alpha = line.get_alpha()
                if alpha is not None and alpha < 1:
                    line.set_color(tuple(alpha * x + 1 - alpha for x in (0.718, 0.718, 0.718)))
                    line.set_alpha(1)
            for text in axis.texts:
                box = text.get_bbox_patch()
                if box is not None:
                    box.set_alpha(1)
            if axis.get_legend() is not None:
                axis.get_legend().get_frame().set_alpha(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(ppi), facecolor="white",
                bbox_inches="tight" if style["tight_crop"] else None, pad_inches=0.08)
    fig.clear()


def export_dispersion_plot(a, filename, ppi=DEFAULT_PLOT_PPI, **options):
    options.setdefault("reference", a["reference"])
    _export_analysis_plot("dispersion", a, filename, ppi, **options)


def export_clinical_plot(clinical, filename, ppi=DEFAULT_PLOT_PPI, **options):
    _export_analysis_plot("clinical", clinical, filename, ppi, **options)


PLOT_NAMES = {
    "profile": "Optimization profile",
    "dispersion": "EQD2 dispersion",
    "clinical": "Clinical evaluation",
}


def _plot_filename(kind, data, suffix, *, show_lq=True):
    if kind == "profile":
        metric = {"sse": "SumOfSquaredDeviations", "range": "Range"}
        name = f"RDEQD2{metric[data['method']]}MinimizationProfile"
    elif kind == "dispersion":
        models = "RDAndLQ" if show_lq and data["models"]["LQ"]["mean"] is not None else "RD"
        name = f"{models}EQD2VersusDosePerFraction"
    else:
        name = "ObservedLocalTumorControlVersusRDEQD2"
    return name + suffix


def add_manual_menu(parent, menubar):
    import tkinter as tk
    from tkinter import messagebox

    def open_manual(section):
        try:
            from rd_optimizer_help import show_manual

            show_manual(parent, section)
        except (ImportError, OSError, RuntimeError, tk.TclError) as exc:
            messagebox.showerror("Cannot open manual", str(exc), parent=parent)

    help_menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="Help", menu=help_menu)
    help_menu.add_command(label="Manual", accelerator="F1", command=lambda: open_manual("contents"))
    help_menu.add_command(label="Parameter guide", command=lambda: open_manual("optimization"))
    parent.bind("<F1>", lambda _event: open_manual("contents"))
    return help_menu


def add_plot_edit_menu(parent, menubar, settings_path):
    import tkinter as tk

    if settings_path is not None:
        edit_menu = tk.Menu(menubar, tearoff=False)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label=STANDARD_PLOT_ACTION,
                              command=lambda: standardize_plots_dialog(parent, settings_path))


def plot_output_defaults(kind, data=None, display=None):
    display = display or {}
    if kind == "profile":
        method = data["method"] if data is not None else "sse"
        style = dict(DEFAULT_PLOT_SETTINGS, title=DEFAULT_PLOT_TITLES[method],
                     x_label=(r"Search parameter $r$" if data and data.get("coordinate") == "r"
                              else PLOT_Q_LABEL), y_label=PLOT_Y_LABELS[method])
    else:
        style = {key: value for key, value in DEFAULT_PLOT_SETTINGS.items()
                 if key not in ("show_curves", "show_bounds", "show_minimum",
                                "bounds_color", "bounds_width", "bounds_alpha")}
        style.update(show_labels=display.get("show_labels", True),
                     line_style="Default", line_width="", minimum_size=7.75 if kind == "dispersion" else 6.63,
                     curve_color="#1f77b4" if kind == "dispersion" else "#16384b",
                     grid_alpha=0.25 if kind == "dispersion" else 1.0)
        if kind == "dispersion":
            show_lq = display.get("show_lq", True)
            has_lq = show_lq and (data is None or data["models"]["LQ"]["mean"] is not None)
            style.update(
                title="RD and LQ EQD2 versus dose per fraction" if has_lq else "RD EQD2 versus dose per fraction",
                x_label=DISPERSION_X_LABEL, y_label=DISPERSION_Y_LABEL,
                show_lq=show_lq, show_ci=display.get("show_ci", True), show_summary=True,
            )
            style.update(dict.fromkeys(DISPERSION_OVERLAYS, True))
        else:
            style.update(title=CLINICAL_TITLE, x_label=CLINICAL_X_LABEL, y_label=CLINICAL_Y_LABEL,
                         show_logistic=display.get("show_logistic", False),
                         show_logistic_ci=display.get("show_logistic_ci", False),
                         show_summary=display.get("show_summary", False))
            style.update(dict.fromkeys(CLINICAL_OVERLAYS, True))
            style["show_clinical_trend"] = display.get("show_clinical_trend", False)
    return dict(style, format=DEFAULT_PLOT_FORMAT, ppi=DEFAULT_PLOT_PPI)


def _plot_preferences(path):
    try:
        settings = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(settings, dict):
        return {}
    if any(key in settings for key in PLOT_NAMES):
        return {key: value for key, value in settings.items() if isinstance(value, dict)}
    # Older versions stored a single flat profile configuration.
    return {"profile": {key: value for key, value in settings.items()
                        if key in DEFAULT_PLOT_SETTINGS and value != DEFAULT_PLOT_SETTINGS[key]}}


def _save_plot_preferences(path, kind, preferences):
    settings = _plot_preferences(path)
    settings[kind] = preferences
    _write_plot_preferences(path, settings)


def _write_plot_preferences(path, settings):
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(settings, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _plot_output_style(values, defaults):
    values = dict(values)
    labels = {label: style for style, label in PLOT_LINE_STYLE_LABELS.items()}
    for key in ("line_style", "grid_style"):
        if key in values:
            values[key] = labels.get(values[key], values[key])
    validated = normalized_plot_settings(values)
    for key in defaults.keys() - validated.keys() - {"format", "ppi"}:
        validated[key] = values[key]
    validated["format"] = values["format"]
    if validated["format"] not in IMAGE_FORMATS:
        raise ValueError("Select an image format.")
    validated["ppi"] = _validated_ppi(values["ppi"])
    return {key: validated[key] for key in defaults}


PLOT_OUTPUT_GROUPS = {
    "Output": [("format", "File format"), ("ppi", "Raster resolution (ppi)"),
                          ("width_in", "Width (in)"), ("height_in", "Height (in)"),
                          ("tight_crop", "Crop to content")],
    "Titles & axes": [("title", "Plot title"), ("x_label", "X-axis label"),
                      ("y_label", "Y-axis label"), ("y_min", "Y-axis minimum (optional)"),
                      ("y_max", "Y-axis maximum (optional)"), ("show_title", "Show plot title")],
    "Typography": [("font_family", "Font family"), ("title_font", "Title font size (pt)"),
                   ("axis_font", "Axis label font size (pt)"), ("tick_font", "Tick label font size (pt)"),
                   ("legend_font", "Legend font size (pt)"),
                   ("point_label_font", "Point labels font size (pt)"),
                   ("summary_font", "Statistics font size (pt)"),
                   ("bold_title", "Bold title"), ("bold_axis_labels", "Bold axis labels")],
    "Appearance": [("show_legend", "Show legend"), ("show_grid", "Show grid"),
                   ("show_summary", "Show statistics"), ("legend_location", "Legend position"),
                   ("stats_location", "Statistics position"),
                   ("curve_color", "Primary series color"), ("minimum_size", "Marker size (pt)"),
                   ("line_style", "Line style"), ("line_width", "Line width (pt, optional)"),
                   ("grid_style", "Grid line style"), ("grid_alpha", "Grid line opacity")],
}
PLOT_SPECIFIC_FIELDS = {
    "profile": [("show_curves", "Show objective function curves"), ("show_bounds", "Show profile bounds"),
                ("show_minimum", "Show minimum markers"), ("bounds_color", "Profile bounds color (optional)"),
                ("bounds_width", "Profile bounds line width (pt)"), ("bounds_alpha", "Profile band opacity")],
    "dispersion": [("show_labels", "Show point labels"), ("show_lq", "Show LQ EQD2"),
                   ("show_ci", "Show 95% confidence intervals"),
                   *DISPERSION_OVERLAYS.items()],
    "clinical": [("show_labels", "Show point labels"), *CLINICAL_OVERLAYS.items(),
                 ("show_logistic", "Show logistic regression fit"),
                 ("show_logistic_ci", "Show logistic regression 95% CI")],
}
PLOT_OUTPUT_CHOICES = {
    "format": tuple(IMAGE_FORMATS), "font_family": PLOT_FONTS,
    "line_style": tuple(PLOT_LINE_STYLE_LABELS.values()),
    "grid_style": tuple(PLOT_LINE_STYLE_LABELS[style] for style in PLOT_LINE_STYLES),
    "legend_location": tuple(PLOT_POSITION_CHOICES.values()),
    "stats_location": tuple(PLOT_POSITION_CHOICES.values()),
}
STANDARD_PLOT_ACTION = "Standardize plots…"


def _plot_field_text(key, value):
    if key in ("line_style", "grid_style"):
        return PLOT_LINE_STYLE_LABELS[value]
    if key in PLOT_POSITION_KEYS:
        return PLOT_POSITION_CHOICES[value]
    return value


def _validate_numeric_entry(entry, *, integer=False, signed=False, series=False):
    """Filter edits while allowing partial numbers. Submit handlers check ranges."""
    if integer:
        pattern = re.compile(r"[0-9]*")
    else:
        sign = r"[+-]?" if signed else r"\+?"
        decimal = rf"{sign}(?:[0-9]*\.?[0-9]+|[0-9]+\.?[0-9]*)(?:[eE][+-]?[0-9]*)?"
        partial = rf"(?:{decimal}|{sign}\.?)"
        pattern = re.compile(rf"(?: *{decimal} *,)* *{partial} *" if series else partial)

    def validate(value):
        return pattern.fullmatch(value) is not None

    entry.configure(validate="key", validatecommand=(entry.register(validate), "%P"))


def _common_plot_settings():
    defaults = plot_output_defaults("profile")
    labels = {"title", "x_label", "y_label"}
    return {key: defaults[key] for fields in PLOT_OUTPUT_GROUPS.values()
            for key, _ in fields if key not in labels}


def _standardize_plot_preferences(path, fields):
    common = _common_plot_settings()
    changes = {key: value for key, value in fields.items() if key in common}
    if not changes:
        return
    preferences = _plot_preferences(path)
    position_changes = changes.keys() & PLOT_POSITION_KEYS
    for kind, label in PLOT_NAMES.items():
        defaults = plot_output_defaults(kind)
        saved = preferences.get(kind, {})
        settings = {**defaults, **saved}
        plot_changes = dict(changes)
        if len(position_changes) == 1:
            key = next(iter(position_changes))
            positions = {name: settings[name] for name in PLOT_POSITION_KEYS}
            _set_plot_position(positions, key, changes[key])
            plot_changes.update({name: value for name, value in positions.items()
                                 if value != settings[name]})
        try:
            validated = _plot_output_style({**settings, **plot_changes}, defaults)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}: {exc}") from exc
        preferences[kind] = {**saved, **{key: validated[key] for key in plot_changes}}
    _write_plot_preferences(path, preferences)
    return preferences


def _plot_settings_tabs(notebook, variables, *, kind=None, batch_flags=(), printing=False):
    import tkinter as tk
    from tkinter import ttk

    positions = {key: variables[key].get() for key in PLOT_POSITION_KEYS}

    def position_changed(key):
        _set_plot_position(positions, key, variables[key].get())
        for name, value in positions.items():
            if variables[name].get() != value:
                variables[name].set(value)

    traces = {key: variables[key].trace_add(
        "write", lambda *_args, key=key: position_changed(key)
    ) for key in positions}

    def release_position_traces(event):
        if event.widget is notebook:
            for key, trace in traces.items():
                variables[key].trace_remove("write", trace)

    notebook.bind("<Destroy>", release_position_traces, add="+")
    groups = PLOT_OUTPUT_GROUPS if kind is None else {
        **PLOT_OUTPUT_GROUPS, "Plot-specific": PLOT_SPECIFIC_FIELDS[kind],
    }
    for group, fields in groups.items():
        page = ttk.Frame(notebook, padding=10)
        notebook.add(page, text=group)
        panel, body, viewport = _vertical_scroll_panel(page)
        panel.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        available = [(key, label) for key, label in fields if key in variables]
        for row, (key, label) in enumerate(available):
            var = variables[key]
            if isinstance(var, tk.BooleanVar):
                ttk.Checkbutton(body, text=label, variable=var).grid(
                    row=row, column=0, columnspan=2, sticky="w", pady=5
                )
                continue
            system_print = key == "format" and printing
            ttk.Label(body, text="Output" if system_print else label).grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=5
            )
            choices = ("Yes", "No") if key in batch_flags else PLOT_OUTPUT_CHOICES.get(key)
            if system_print:
                widget = ttk.Label(body, text="System print dialog")
            elif choices:
                if batch_flags:
                    choices = ("", *choices)
                widget = ttk.Combobox(body, textvariable=var, values=choices, state="readonly")
            else:
                widget = ttk.Entry(body, textvariable=var)
                if key in PLOT_NUMBER_LIMITS or key in ("ppi", "y_min", "y_max"):
                    _validate_numeric_entry(widget, integer=key == "ppi", signed=key in ("y_min", "y_max"))
            widget.grid(row=row, column=1, sticky="ew", pady=5)
        _bind_vertical_scroll(viewport, viewport)


def standardize_plots_dialog(parent, settings_path):
    import tkinter as tk
    from tkinter import messagebox, ttk

    dialog = tk.Toplevel(parent)
    dialog.title("Standardize plots")
    dialog.transient(parent)
    dialog.geometry("625x485")
    dialog.minsize(480, 330)
    dialog.grab_set()
    wrapper = ttk.Frame(dialog, padding=12)
    wrapper.pack(fill="both", expand=True)
    ttk.Label(wrapper, wraplength=450, text=(
        "Apply filled fields to all three plot types. Blank fields keep their current values "
        "unless the legend and statistics swap positions."
    )).pack(anchor="w", pady=(0, 10))
    notebook = ttk.Notebook(wrapper)
    notebook.pack(fill="both", expand=True)
    common = _common_plot_settings()
    variables = {key: tk.StringVar(dialog) for key in common}
    flags = {key for key, value in common.items() if isinstance(value, bool)}
    _plot_settings_tabs(notebook, variables, batch_flags=flags)
    notebook.select(notebook.tabs()[2])

    def apply():
        fields = {}
        for key, var in variables.items():
            value = var.get().strip()
            if value:
                fields[key] = value == "Yes" if key in flags else value
        try:
            _standardize_plot_preferences(settings_path, fields)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Standardize plots", str(exc), parent=dialog)
            return
        dialog.destroy()

    actions = ttk.Frame(wrapper)
    actions.pack(fill="x", pady=(12, 0))
    ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="right")
    ttk.Button(actions, text="Apply to all plots", command=apply).pack(side="right", padx=8)
    add_dialog_menu(dialog, (("Apply to all plots", apply), ("Cancel", dialog.destroy)))


def _render_plot_output(kind, data, display, settings, filename):
    ppi = settings["ppi"]
    if kind == "profile":
        export_image(dict(data, plot_settings=settings), filename, ppi=ppi)
        return
    options = dict(display)
    for key in ("show_lq", "show_ci", "show_logistic", "show_logistic_ci", "show_labels", "show_summary"):
        if key in settings:
            options[key] = settings[key]
    overlays = DISPERSION_OVERLAYS if kind == "dispersion" else CLINICAL_OVERLAYS
    options.update({key: settings[key] for key in overlays if key in settings})
    _export_analysis_plot(kind, data, filename, ppi, style=settings, **options)


def plot_output_dialog(parent, kind, data, display, settings_path, printing=False):
    import tempfile
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import Image, ImageTk

    defaults = plot_output_defaults(kind, data, display)
    saved = _plot_preferences(settings_path).get(kind, {})
    try:
        initial = _plot_output_style(dict(defaults, **saved), defaults)
    except (ValueError, TypeError):
        initial = defaults
    dialog = tk.Toplevel(parent)
    action = "Print plot" if printing else "Save plot"
    dialog.title(f"{action} — {PLOT_NAMES[kind]}")
    screen_width = dialog.winfo_screenwidth()
    screen_height = dialog.winfo_screenheight()
    dialog.geometry(f"{min(1180, screen_width - 48)}x{min(650, screen_height - 96)}")
    dialog.minsize(min(795, screen_width - 48), min(375, screen_height - 96))
    dialog.transient(parent)
    dialog.grab_set()
    wrapper = ttk.Frame(dialog, padding=12)
    wrapper.pack(fill="both", expand=True)
    panes = ttk.Panedwindow(wrapper, orient="horizontal")
    panes.pack(fill="both", expand=True)
    notebook = ttk.Notebook(panes, width=475)
    panes.add(notebook, weight=0)
    preview = ttk.LabelFrame(panes, text="Preview", padding=6)
    panes.add(preview, weight=1)
    canvas = tk.Canvas(preview, width=1, height=1, background="white", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    picture = canvas.create_image(0, 0)
    status = canvas.create_text(0, 0, justify="center")
    settings_vars = {
        key: tk.BooleanVar(dialog, value=value) if isinstance(value, bool)
        else tk.StringVar(dialog, value=_plot_field_text(key, value))
        for key, value in initial.items()
    }

    _plot_settings_tabs(notebook, settings_vars, kind=kind, printing=printing)
    preserved = {key: initial[key] for key in saved.keys() & initial.keys()}
    apply_status = tk.StringVar(dialog)
    preview_job = None
    preview_photo = None

    def current_settings():
        return _plot_output_style({key: var.get() for key, var in settings_vars.items()}, defaults)

    def refresh_preview():
        nonlocal preview_job, preview_photo
        preview_job = None
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) <= 16:
            return
        for item in (picture, status):
            canvas.coords(item, width / 2, height / 2)
        try:
            settings = current_settings()
            size = (width - 16, height - 16)
            # Fit the on-screen render to the pane. Exports use the selected resolution.
            ppi = math.ceil(min(150, size[0] / settings["width_in"], size[1] / settings["height_in"]))
            with tempfile.TemporaryDirectory(prefix="rd-preview-") as folder:
                path = Path(folder) / "plot.png"
                _render_plot_output(kind, data, display, dict(settings, ppi=ppi), path)
                with Image.open(path) as image:
                    image.thumbnail(size, Image.Resampling.LANCZOS)
                    preview_photo = ImageTk.PhotoImage(image, master=dialog)
        except Exception as exc:
            preview_photo = None
            canvas.itemconfigure(picture, image="")
            canvas.itemconfigure(status, text=str(exc), width=width - 16)
        else:
            canvas.itemconfigure(status, text="")
            canvas.itemconfigure(picture, image=preview_photo)

    def schedule_preview(*_args):
        nonlocal preview_job
        if preview_job is not None:
            dialog.after_cancel(preview_job)
        preview_job = dialog.after(75, refresh_preview)

    def stop_preview(event):
        if event.widget is dialog:
            if preview_job is not None:
                dialog.after_cancel(preview_job)
            for var, trace in preview_traces:
                var.trace_remove("write", trace)

    def settings_changed(*_args):
        apply_status.set("")
        schedule_preview()

    preview_traces = [(var, var.trace_add("write", settings_changed)) for var in settings_vars.values()]
    canvas.bind("<Configure>", schedule_preview)
    dialog.bind("<Destroy>", stop_preview)

    def restore_defaults():
        preserved.clear()
        for key, var in settings_vars.items():
            var.set(_plot_field_text(key, defaults[key]))

    def apply_to_all():
        fields = {key: settings_vars[key].get() for key in _common_plot_settings()
                  if key != "format" or not printing}
        try:
            preferences = _standardize_plot_preferences(settings_path, fields)[kind]
        except (OSError, ValueError) as exc:
            messagebox.showerror("Apply to all plots", str(exc), parent=dialog)
            return
        preserved.update({key: preferences[key] for key in fields})
        apply_status.set("Settings applied to all plots.")

    def finish(settings):
        if settings_path is not None:
            preferences = {
                key: value for key, value in settings.items()
                if value != defaults[key] or preserved.get(key) == value
            }
            try:
                _save_plot_preferences(settings_path, kind, preferences)
            except OSError as exc:
                messagebox.showwarning("Plot settings", str(exc), parent=dialog)
        dialog.destroy()

    def submit():
        try:
            settings = current_settings()
            if printing:
                with tempfile.TemporaryDirectory(prefix="rd-plot-") as folder:
                    path = Path(folder) / "plot.png"
                    _render_plot_output(kind, data, display, settings, path)
                    open_system_print_dialog(dialog, path, PLOT_NAMES[kind])
                finish(settings)
                return
            fmt = settings["format"]
            suffix = IMAGE_FORMATS[fmt]
            path = filedialog.asksaveasfilename(
                parent=dialog, title="Save plot", defaultextension=suffix,
                initialfile=_plot_filename(kind, data, suffix, show_lq=settings.get("show_lq", True)),
                filetypes=[(fmt, "*" + suffix)],
            )
            if not path:
                return
            path = Path(path)
            if path.suffix.casefold() != suffix:
                raise ValueError(f"Use a {suffix} filename for {fmt}.")
            _render_plot_output(kind, data, display, settings, path)
            finish(settings)
        except Exception as exc:
            messagebox.showerror(action, str(exc), parent=dialog)

    foot = ttk.Frame(wrapper)
    foot.pack(fill="x", pady=(12, 0))
    ttk.Button(foot, text="Factory defaults", command=restore_defaults).pack(side="left")
    if settings_path is not None:
        ttk.Button(foot, text="Apply to all plots", command=apply_to_all).pack(side="left", padx=8)
        ttk.Label(foot, textvariable=apply_status).pack(side="left")
    ttk.Button(foot, text="Cancel", command=dialog.destroy).pack(side="right")
    next_action = "Print plot…" if printing else "Save plot…"
    ttk.Button(foot, text=next_action, command=submit).pack(side="right", padx=8)
    add_dialog_menu(dialog, ((next_action, submit), ("Factory defaults", restore_defaults),
                             ("Cancel", dialog.destroy)))


def add_dialog_menu(dialog, commands):
    import tkinter as tk

    menubar = tk.Menu(dialog)
    menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="File", menu=menu)
    for label, command in commands:
        menu.add_command(label=label, command=command)
    dialog.configure(menu=menubar)
    dialog.bind("<Escape>", lambda event: dialog.destroy())


def open_system_print_dialog(parent, path, title):
    """Print the rendered plot through the operating system's print dialog."""
    import sys

    if sys.platform == "win32":
        _windows_print_plot(parent, path, title)
    elif sys.platform == "darwin":
        _macos_print_plot(path, title)
    else:
        _gtk_print_plot(path, title)


def _windows_print_plot(parent, path, title):
    import ctypes as c
    from ctypes import wintypes as w

    from PIL import Image, ImageWin

    class PrintDialog(c.Structure):
        _fields_ = [
            ("lStructSize", w.DWORD), ("hwndOwner", w.HWND), ("hDevMode", w.HGLOBAL),
            ("hDevNames", w.HGLOBAL), ("hDC", w.HDC), ("Flags", w.DWORD),
            ("nFromPage", w.WORD), ("nToPage", w.WORD), ("nMinPage", w.WORD),
            ("nMaxPage", w.WORD), ("nCopies", w.WORD), ("hInstance", w.HINSTANCE),
            ("lCustData", w.LPARAM), ("lpfnPrintHook", c.c_void_p), ("lpfnSetupHook", c.c_void_p),
            ("lpPrintTemplateName", w.LPCWSTR), ("lpSetupTemplateName", w.LPCWSTR),
            ("hPrintTemplate", w.HGLOBAL), ("hSetupTemplate", w.HGLOBAL),
        ]

    class Document(c.Structure):
        _fields_ = [("cbSize", c.c_int), ("lpszDocName", w.LPCWSTR), ("lpszOutput", w.LPCWSTR),
                    ("lpszDatatype", w.LPCWSTR), ("fwType", w.DWORD)]

    printed = PrintDialog()
    printed.lStructSize = c.sizeof(printed)
    get_ancestor = c.windll.user32.GetAncestor
    get_ancestor.argtypes, get_ancestor.restype = (w.HWND, w.UINT), w.HWND
    printed.hwndOwner = get_ancestor(parent.winfo_id(), 2)
    # Return a DC, print one page, and let the printer driver handle copies.
    printed.Flags = 0x100 | 0x8 | 0x4 | 0x40000
    printed.nMinPage = printed.nMaxPage = printed.nCopies = 1
    show = c.windll.comdlg32.PrintDlgW
    show.argtypes, show.restype = (c.POINTER(PrintDialog),), w.BOOL
    gdi = c.windll.gdi32
    for fn in (gdi.DeleteDC, gdi.StartPage, gdi.EndPage, gdi.EndDoc, gdi.AbortDoc):
        fn.argtypes, fn.restype = (w.HDC,), c.c_int
    gdi.GetDeviceCaps.argtypes, gdi.GetDeviceCaps.restype = (w.HDC, c.c_int), c.c_int
    gdi.StartDocW.argtypes, gdi.StartDocW.restype = (w.HDC, c.POINTER(Document)), c.c_int
    free = c.windll.kernel32.GlobalFree
    free.argtypes, free.restype = (w.HGLOBAL,), w.HGLOBAL

    try:
        if not show(c.byref(printed)):
            error = c.windll.comdlg32.CommDlgExtendedError()
            if error:
                raise RuntimeError(f"Windows could not open the print dialog (error {error:#x}).")
            return
        width, height = (gdi.GetDeviceCaps(printed.hDC, cap) for cap in (8, 10))
        dpi_x, dpi_y = (gdi.GetDeviceCaps(printed.hDC, cap) for cap in (88, 90))
        if min(width, height, dpi_x, dpi_y) <= 0:
            raise RuntimeError("The selected printer did not report a printable area.")
        with Image.open(path) as image:
            x, y = image.size
            ppi = image.info.get("dpi", (300, 300))[0]
            scale = min(1, width * ppi / (x * dpi_x), height * ppi / (y * dpi_y))
            draw_width = max(1, round(x * scale * dpi_x / ppi))
            draw_height = max(1, round(y * scale * dpi_y / ppi))
            left, top = (width - draw_width) // 2, (height - draw_height) // 2
            doc = Document(c.sizeof(Document), title, None, None, 0)
            if gdi.StartDocW(printed.hDC, c.byref(doc)) <= 0:
                raise RuntimeError("Windows could not start the print job.")
            try:
                if gdi.StartPage(printed.hDC) <= 0:
                    raise RuntimeError("Windows could not start the print page.")
                ImageWin.Dib(image.convert("RGB")).draw(
                    ImageWin.HDC(printed.hDC), (left, top, left + draw_width, top + draw_height)
                )
                if gdi.EndPage(printed.hDC) <= 0 or gdi.EndDoc(printed.hDC) <= 0:
                    raise RuntimeError("Windows could not finish the print job.")
            except Exception:
                gdi.AbortDoc(printed.hDC)
                raise
    finally:
        if printed.hDC:
            gdi.DeleteDC(printed.hDC)
        for handle in (printed.hDevMode, printed.hDevNames):
            if handle:
                free(handle)


def _macos_print_plot(path, title):
    import subprocess

    script = """
ObjC.import('AppKit');
function run(args) {
    const app = $.NSApplication.sharedApplication;
    app.setActivationPolicy(0);
    app.activateIgnoringOtherApps(true);
    const image = $.NSImage.alloc.initWithContentsOfFile($(args[0]));
    const size = image.size;
    if (!size.width || !size.height) throw Error('The plot could not be opened for printing.');
    const view = $.NSImageView.alloc.initWithFrame($.NSMakeRect(0, 0, size.width, size.height));
    view.setImage(image);
    view.setImageScaling(3);
    const info = $.NSPrintInfo.sharedPrintInfo.copy;
    info.setHorizontalPagination(1);
    info.setVerticalPagination(1);
    const operation = $.NSPrintOperation.printOperationWithViewPrintInfo(view, info);
    operation.setJobTitle($(args[1]));
    operation.setShowsPrintPanel(true);
    operation.runOperation;
}
"""
    completed = subprocess.run(
        ["/usr/bin/osascript", "-l", "JavaScript", "-e", script, str(path), title],
        capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or "macOS could not open the print dialog.")


def _gtk_print_plot(path, title):
    import ctypes as c

    from PIL import Image

    try:
        gtk = c.CDLL("libgtk-3.so.0")
        cairo = c.CDLL("libcairo.so.2")
    except OSError as exc:
        raise RuntimeError("GTK 3 and Cairo are required for the Linux print dialog.") from exc

    pointer, integer, real = c.c_void_p, c.c_int, c.c_double

    def bind(library, name, result, *args):
        function = getattr(library, name)
        function.restype, function.argtypes = result, args
        return function

    if not bind(gtk, "gtk_init_check", integer, pointer, pointer)(None, None):
        raise RuntimeError("GTK could not connect to the desktop print dialog.")
    operation = bind(gtk, "gtk_print_operation_new", pointer)()
    unref = bind(gtk, "g_object_unref", None, pointer)
    create_surface = bind(cairo, "cairo_image_surface_create_from_png", pointer, c.c_char_p)
    surface = create_surface(os.fsencode(path))
    destroy_surface = bind(cairo, "cairo_surface_destroy", None, pointer)
    try:
        if bind(cairo, "cairo_surface_status", integer, pointer)(surface):
            raise RuntimeError("The plot could not be opened for printing.")
        with Image.open(path) as image:
            pixel_width, pixel_height = image.size
            ppi = image.info.get("dpi", (300, 300))[0]

        context = bind(gtk, "gtk_print_context_get_cairo_context", pointer, pointer)
        width = bind(gtk, "gtk_print_context_get_width", real, pointer)
        height = bind(gtk, "gtk_print_context_get_height", real, pointer)
        translate = bind(cairo, "cairo_translate", None, pointer, real, real)
        scale_context = bind(cairo, "cairo_scale", None, pointer, real, real)
        set_source = bind(cairo, "cairo_set_source_surface", None, pointer, pointer, real, real)
        paint = bind(cairo, "cairo_paint", None, pointer)
        draw_page = c.CFUNCTYPE(None, pointer, pointer, integer, pointer)

        @draw_page
        def draw(_operation, page, _number, _data):
            cr = context(page)
            page_width, page_height = width(page), height(page)
            ratio = min(72 / ppi, page_width / pixel_width, page_height / pixel_height)
            translate(cr, (page_width - pixel_width * ratio) / 2,
                      (page_height - pixel_height * ratio) / 2)
            scale_context(cr, ratio, ratio)
            set_source(cr, surface, 0, 0)
            paint(cr)

        bind(gtk, "gtk_print_operation_set_n_pages", None, pointer, integer)(operation, 1)
        bind(gtk, "gtk_print_operation_set_unit", None, pointer, integer)(operation, 1)  # Points.
        bind(gtk, "gtk_print_operation_set_embed_page_setup", None, pointer, integer)(operation, 1)
        bind(gtk, "gtk_print_operation_set_job_name", None, pointer, c.c_char_p)(
            operation, title.encode()
        )
        connect = bind(gtk, "g_signal_connect_data", c.c_ulong, pointer, c.c_char_p,
                       draw_page, pointer, pointer, integer)
        connect(operation, b"draw-page", draw, None, None, 0)
        run = bind(gtk, "gtk_print_operation_run", integer, pointer, integer, pointer, pointer)
        if run(operation, 0, None, None) == 0:  # PRINT_DIALOG action, ERROR result.
            raise RuntimeError("GTK could not complete the print operation.")
    finally:
        destroy_surface(surface)
        unref(operation)


def run_with_progress(parent, title, work):
    """Run pure calculation work off the Tk thread behind a cancellable modal dialog.

    ``work(report)`` must not access Tk or mutate displayed results. The result is
    returned only after successful completion; callers commit it on the Tk thread.
    """
    import gc
    import threading
    import tkinter as tk
    from tkinter import ttk

    owner = parent.winfo_toplevel()
    root = owner._root()
    if getattr(root, "_calculation_active", False):
        raise CalculationCancelled("Another calculation is already running.")
    root._calculation_active = True
    previous_grab = root.grab_current()
    previous_focus = root.focus_get()
    cancelled, finished = threading.Event(), threading.Event()
    lock = threading.Lock()
    state = {"fraction": 0.0, "message": "Preparing calculation…"}
    blocked = []
    timer = None
    dialog = tk.Toplevel(parent)
    complete = tk.BooleanVar(master=dialog, value=False)
    dialog.bind("<Destroy>", lambda event: complete.set(True) if event.widget is dialog else None)
    dialog.title(title)
    dialog.transient(owner)
    dialog.resizable(False, False)
    body = ttk.Frame(dialog, padding=20)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=title, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
    message = tk.StringVar(value=state["message"])
    percent = tk.StringVar(value="0%")
    ttk.Label(body, textvariable=message, wraplength=420).pack(anchor="w", pady=(10, 8))
    progress = ttk.Progressbar(body, mode="determinate", maximum=100, length=420)
    progress.pack(fill="x")
    ttk.Label(body, textvariable=percent).pack(anchor="e", pady=(3, 10))

    def cancel(_event=None):
        cancelled.set()
        message.set("Cancelling…")
        cancel_button.configure(text="Cancelling…", state="disabled")
        return "break"

    cancel_button = ttk.Button(body, text="Cancel", command=cancel)
    cancel_button.pack(anchor="e")
    dialog.protocol("WM_DELETE_WINDOW", cancel)
    add_dialog_menu(dialog, (("Cancel", cancel),))
    dialog.bind("<Escape>", cancel)

    def report(fraction, detail):
        if cancelled.is_set():
            raise CalculationCancelled("Calculation cancelled.")
        with lock:
            state["fraction"] = max(state["fraction"], min(.99, max(0.0, float(fraction))))
            state["message"] = detail

    def calculate():
        try:
            result = work(report)
            if cancelled.is_set():
                raise CalculationCancelled("Calculation cancelled.")
            state["result"] = result
        except BaseException as exc:
            state["error"] = exc
        finally:
            finished.set()

    def poll():
        nonlocal timer
        if finished.is_set():
            if not cancelled.is_set() and "error" not in state:
                progress.configure(value=100)
                percent.set("100%")
            # Keep the modal alive until its disabled owners can be re-enabled.
            complete.set(True)
            return
        if not cancelled.is_set():
            with lock:
                progress.configure(value=state["fraction"] * 100)
                percent.set(f"{int(state['fraction'] * 100)}%")
                message.set(state["message"])
        timer = dialog.after(40, poll)

    def windows(widget):
        if (widget is root or isinstance(widget, tk.Toplevel)) and widget is not dialog:
            yield widget
        for child in widget.winfo_children():
            if child is not dialog:
                yield from windows(child)

    worker = threading.Thread(target=calculate, daemon=True, name="RD calculation")
    restore_gc = False
    try:
        dialog.update_idletasks()
        x = max(0, owner.winfo_rootx() + (owner.winfo_width() - dialog.winfo_width()) // 2)
        y = max(0, owner.winfo_rooty() + (owner.winfo_height() - dialog.winfo_height()) // 2)
        dialog.geometry(f"+{x}+{y}")
        for window in windows(root):
            previous_close = window.protocol("WM_DELETE_WINDOW")
            window.protocol("WM_DELETE_WINDOW", dialog.lift)
            busy_close = window.protocol("WM_DELETE_WINDOW")
            disabled = None
            try:
                disabled = window.attributes("-disabled")
                window.attributes("-disabled", True)
            except tk.TclError:
                pass
            blocked.append((window, previous_close, busy_close, disabled))
        dialog.wait_visibility()
        dialog.grab_set()
        cancel_button.focus_set()
        # Automatic collection on the worker can finalize stale Tk objects
        # while the GUI thread waits for it to start or finish.
        restore_gc = gc.isenabled()
        gc.disable()
        worker.start()
        timer = dialog.after(0, poll)
        parent.wait_variable(complete)
    finally:
        if not finished.is_set():
            cancelled.set()
        try:
            if worker.ident is not None:
                worker.join()
        finally:
            if restore_gc:
                gc.enable()
        if timer is not None:
            try:
                dialog.after_cancel(timer)
            except tk.TclError:
                pass
        for window, previous_close, busy_close, disabled in blocked:
            try:
                if disabled is not None:
                    window.attributes("-disabled", disabled)
                window.protocol("WM_DELETE_WINDOW", previous_close)
                window.deletecommand(busy_close)
            except tk.TclError:
                pass
        if dialog.winfo_exists():
            dialog.grab_release()
            dialog.destroy()
        root._calculation_active = False
        if previous_grab is not None and previous_grab.winfo_exists():
            previous_grab.grab_set()
        # On Windows, destroying a modal with a disabled owner can activate an
        # unrelated application. Restore the initiating window after enabling it.
        try:
            owner.lift()
            owner.focus_force()
            if (previous_focus is not None and previous_focus.winfo_exists()
                    and previous_focus.winfo_toplevel() is owner):
                previous_focus.focus_set()
        except tk.TclError:
            pass  # The owner may have been closed during application shutdown.
    if "error" in state:
        raise state["error"]
    if cancelled.is_set() or not finished.is_set() or "result" not in state:
        raise CalculationCancelled("Calculation cancelled.")
    return state["result"]


def _prepare_analysis(datasets, progress=None):
    prepared = {}
    for index, dataset in enumerate(datasets):
        report = _progress_span(progress, index / len(datasets), (index + 1) / len(datasets))
        _report_progress(report, 0, f"Clinical evaluation: {dataset.get('name') or 'Prescription set'}")
        prepared[index] = dataset.get("analysis") or build_analysis(dataset, progress=report)
        _report_progress(report, 1, "Analysis ready")
    return prepared


def _bind_vertical_scroll(widget, target):
    """Scroll the viewport from its contents, including labels and entry fields."""

    def wheel(event, units=0):
        if event.delta:
            steps = max(1, abs(event.delta) // 120)
            units = -steps if event.delta > 0 else steps
        if units:
            target.yview_scroll(units, "units")
            return "break"
        return None

    widget.bind("<MouseWheel>", wheel)
    widget.bind("<Button-4>", lambda event: wheel(event, -1))
    widget.bind("<Button-5>", lambda event: wheel(event, 1))
    for child in widget.winfo_children():
        _bind_vertical_scroll(child, target)


def _vertical_scroll_panel(parent, *, horizontal=False):
    """Provide a form viewport with a scrollbar when its content needs one."""
    import tkinter as tk
    from tkinter import ttk

    panel = ttk.Frame(parent)
    canvas = tk.Canvas(panel, width=1, height=1, highlightthickness=0)
    scrollbar = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview)

    def update_scrollbar(first, last):
        scrollbar.set(first, last)
        if float(first) > 0 or float(last) < 1:
            scrollbar.grid(row=0, column=1, sticky="ns")
        else:
            scrollbar.grid_remove()

    canvas.configure(yscrollcommand=update_scrollbar)
    canvas.grid(row=0, column=0, sticky="nsew")
    panel.rowconfigure(0, weight=1)
    panel.columnconfigure(0, weight=1)
    body = ttk.Frame(canvas)
    item = canvas.create_window(0, 0, window=body, anchor="nw")
    body.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox(item)))
    if horizontal:
        across = ttk.Scrollbar(panel, orient="horizontal", command=canvas.xview)
        def update_horizontal(first, last):
            across.set(first, last)
            if float(first) > 0 or float(last) < 1:
                across.grid(row=1, column=0, sticky="ew")
            else:
                across.grid_remove()
        canvas.configure(xscrollcommand=update_horizontal)
        def fit_body(_event=None):
            width = max(canvas.winfo_width(), body.winfo_reqwidth())
            if int(float(canvas.itemcget(item, "width"))) != width:
                canvas.itemconfigure(item, width=width)
        canvas.bind("<Configure>", fit_body)
        body.bind("<Configure>", fit_body, add="+")
    else:
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
    _bind_vertical_scroll(scrollbar, canvas)
    return panel, body, canvas


def configure_desktop_style(root):
    """Apply the desktop palette without changing exported plot styles."""
    from tkinter import font, ttk

    family = "Segoe UI" if os.name == "nt" else "DejaVu Sans"
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        font.nametofont(name, root=root).configure(family=family, size=10)
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background="#eef2f6")
    style.configure(".", background="#eef2f6", foreground="#172b4d", font=(family, 10))
    style.configure("TFrame", background="#eef2f6")
    style.configure("TLabel", background="#eef2f6")
    style.configure("Title.TLabel", font=(family, 21, "bold"))
    style.configure("Subtitle.TLabel", foreground="#627088")
    style.configure("TLabelframe", background="#ffffff", bordercolor="#cbd5e1", relief="solid")
    style.configure("TLabelframe.Label", font=(family, 11, "bold"))
    style.configure("TButton", width=20, padding=(10, 7), background="#f6f8fb",
                    bordercolor="#cbd5e1", focuscolor="#0d8b84")
    style.map("TButton", background=[("active", "#e4edf2"), ("pressed", "#d5e5eb")])
    style.configure("Accent.TButton", background="#00877f", foreground="white",
                    font=(family, 10, "bold"), bordercolor="#00877f")
    style.map("Accent.TButton", background=[("active", "#006f69"), ("pressed", "#005d58")],
              foreground=[("disabled", "#a5c9c6"), ("!disabled", "white")])
    style.configure("TMenubutton", width=20, padding=(10, 7), background="#f6f8fb",
                    bordercolor="#cbd5e1")
    style.configure("TEntry", padding=6, fieldbackground="white", bordercolor="#cbd5e1")
    style.configure("TCombobox", padding=6, fieldbackground="white", bordercolor="#cbd5e1")
    style.map("TCombobox", fieldbackground=[("readonly", "white")],
              foreground=[("readonly", "#172b4d")])
    style.configure("TCheckbutton", padding=(4, 5))
    style.configure("Treeview", rowheight=28, background="white", fieldbackground="white",
                    bordercolor="#cbd5e1")
    style.map("Treeview", background=[("selected", "#d4eeeb")],
              foreground=[("selected", "#123c42")])
    style.configure("Treeview.Heading", font=(family, 10, "bold"), padding=(6, 8),
                    background="#e8edf3", relief="flat")
    style.configure("TNotebook", background="#eef2f6", borderwidth=0)
    style.configure("TNotebook.Tab", padding=(12, 8), background="#e8edf3")
    style.map("TNotebook.Tab", background=[("selected", "white")],
              foreground=[("selected", "#007b74"), ("disabled", "#8994a4")])


PLOT_VIEW_OPTIONS = ("Show LQ EQD2", "Dispersion point labels", "95% confidence intervals",
                     "Logistic regression fit", "Logistic regression 95% CI", "Clinical point labels",
                     "Show clinical statistics")


def add_plot_view_options(menu):
    menu.add_separator()
    for label in PLOT_VIEW_OPTIONS:
        menu.add_checkbutton(label=label, state="disabled")


def sync_plot_view_options(menu, alternatives, active):
    for label in PLOT_VIEW_OPTIONS:
        if alternatives is None:
            menu.entryconfigure(label, state="disabled", command="", variable="")
            continue
        kind, variable, widget, command = alternatives[label]
        menu.entryconfigure(label, variable=variable, command=command,
                            state="normal" if kind == active and not widget.instate(["disabled"]) else "disabled")


def _simulation_bounds_editor(parent, selection, overrides, changed):
    import tkinter as tk
    from tkinter import ttk

    panel = ttk.LabelFrame(parent, text="Monte Carlo sampling bounds", padding=10)
    for col in (1, 2):
        panel.columnconfigure(col, weight=1, uniform="bounds")
    for column, label in enumerate(("Minimum", "Maximum"), start=1):
        ttk.Label(panel, text=label).grid(row=1, column=column, sticky="w", padx=5)
    fields = {key: tk.StringVar(panel) for key in SIMULATION_BOUND_KEYS}
    for row, label, keys in (
        (2, "Total dose D (Gy)", SIMULATION_BOUND_KEYS[:2]),
        (3, "Fraction count n", SIMULATION_BOUND_KEYS[2:]),
    ):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6))
        for column, key in enumerate(keys, start=1):
            entry = ttk.Entry(panel, textvariable=fields[key], width=11)
            _validate_numeric_entry(entry, integer=row == 3)
            entry.grid(row=row, column=column, sticky="ew", padx=5, pady=3)

    refreshing = False

    def refresh(*_args):
        nonlocal refreshing
        key, schedules = selection()
        defaults = _prescription_set_bounds(schedules) if schedules else DEFAULT_SIMULATION_BOUNDS
        bounds = defaults | overrides.get(key, {})
        reset_button.configure(state="normal" if schedules else "disabled")
        refreshing = True
        try:
            for field, variable in fields.items():
                value = str(bounds.get(field, ""))
                if variable.get() != value:
                    variable.set(value)
        finally:
            refreshing = False

    def update_field(field):
        if not refreshing:
            key, _ = selection()
            overrides.setdefault(key, {})[field] = fields[field].get()
            changed.set(changed.get() + 1)

    def reset():
        key, _ = selection()
        overrides.pop(key, None)
        changed.set(changed.get() + 1)

    def broad():
        key, _ = selection()
        overrides[key] = DEFAULT_SIMULATION_BOUNDS.copy()
        changed.set(changed.get() + 1)

    reset_button = ttk.Button(panel, text="Set to prescription set bounds", width=0, command=reset)
    reset_button.grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Button(panel, text="Use 1 to 100", width=0, command=broad).grid(
        row=4, column=2, sticky="w", padx=5, pady=(6, 0))
    for field, variable in fields.items():
        variable.trace_add("write", lambda *_args, field=field: update_field(field))
    subscription = changed.trace_add("write", refresh)
    panel.bind("<Destroy>", lambda _event: changed.trace_remove("write", subscription))
    return panel, refresh


def _simulation_panel(page, selection, search, analysis, overrides, changed):
    """Keep the Monte Carlo workspace independent of the lifetime of result tabs."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    view, body, canvas = _vertical_scroll_panel(page, horizontal=True)
    view.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    controls = ttk.Frame(body)
    controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
    samples = tk.StringVar(page, str(DEFAULT_SIMULATION_SETS))
    seed = tk.StringVar(page, str(DEFAULT_SIMULATION_SEED))
    full = tk.BooleanVar(page, False)
    manual = tk.BooleanVar(page, False)
    size = tk.StringVar(page, "10")
    ab = tk.StringVar(page, "1.5")
    sd = tk.StringVar(page)
    saved = {}
    manual_result = None
    manual_preference = False

    def field(parent, label, var, integer=False):
        ttk.Label(parent, text=label).pack(side="left")
        entry = ttk.Entry(parent, textvariable=var, width=10)
        _validate_numeric_entry(entry, integer=integer)
        entry.pack(side="left", padx=(5, 10))

    field(controls, "Total sets (M)", samples, True)
    field(controls, "Seed", seed, True)

    def selected_rows():
        key, rows, _ = selection()
        return key, rows

    bounds_panel, refresh_bounds = _simulation_bounds_editor(body, selected_rows, overrides, changed)
    bounds_panel.grid(row=1, column=0, sticky="ew", pady=(0, 8))
    reference = ttk.Frame(body)
    reference.grid(row=2, column=0, sticky="ew", pady=(0, 8))
    reference.columnconfigure(0, weight=1)
    settings = ttk.Frame(reference)
    settings.grid(row=1, column=0, sticky="w")
    field(settings, "Set size (N)", size, True)
    field(settings, "α/β (Gy)", ab)
    field(settings, "Reference SD (Gy)", sd)
    source = tk.StringVar(page)
    source_label = ttk.Label(reference, textvariable=source, width=1, wraplength=520)
    source_label.grid(row=1, column=0, sticky="ew")
    source_label.bind("<Configure>", lambda e: source_label.configure(wraplength=max(1, e.width - 6)))
    ttk.Checkbutton(reference, text="Fit all generated sets for SD export", variable=full).grid(
        row=2, column=0, sticky="w")
    results = ttk.LabelFrame(body, text="Monte Carlo results", padding=10)
    results.grid(row=3, column=0, sticky="ew")
    note = tk.StringVar(page)
    readout = ttk.Label(results, textvariable=note, justify="left", width=1, wraplength=540)
    readout.pack(fill="x")
    readout.bind("<Configure>", lambda e: readout.configure(wraplength=max(1, e.width - 6)))

    def options():
        key, rows = selected_rows()
        defaults = _prescription_set_bounds(rows) if rows else DEFAULT_SIMULATION_BOUNDS
        if not samples.get() or not seed.get():
            raise ValueError("Enter both the total number of sets and the random seed.")
        return dict(samples=int(samples.get()), seed=int(seed.get()),
                    bounds=_validated_simulation_bounds(defaults | overrides.get(key, {})),
                    full_distribution=full.get())

    def attach(detail):
        # Only fitted-set runs with the same inputs may appear in an optimization report.
        if detail is not None and saved.get("simulation") and not detail.get("simulation"):
            detail.update(saved)

    def active_result():
        if manual.get():
            return manual_result
        detail = analysis()
        return (detail or saved).get("simulation")

    def refresh():
        refresh_bounds()
        _, rows, alpha = selection()
        manual.set(manual_preference or len(rows) < 2)
        use_manual.configure(state="normal" if len(rows) >= 2 else "disabled")
        detail = analysis()
        attach(detail)
        if manual.get():
            source_label.grid_remove()
            settings.grid()
        else:
            settings.grid_remove()
            source_label.grid()
            hint = (f"Sample SD = {detail['models']['RD']['SD']:.8g} Gy" if detail
                    else "The test fits the selected prescriptions automatically.")
            source.set(f"Selected prescriptions   N = {len(rows)}   α/β = {alpha} Gy   {hint}")
        result = active_result()
        export_button.configure(state="normal" if result else "disabled")
        if result is None:
            note.set("M includes the reference set. The test compares its sample SD with "
                     "the fitted EQD2 sample SD of each of the M − 1 generated sets.")
            return
        lines = [
            f"Last Monte Carlo result   p = B/M = {_prescription_p_text(result)}",
            f"Sets at or below observed (B)   {result['qualifying_sets']:,} of {result['total_sets']:,}",
            f"Generated sets at or below observed   "
            f"{result['qualifying_generated_sets']:,} of {result['generated_sets']:,}",
            f"Prescriptions per set   {result['prescriptions_per_set']}",
            f"Total dose bounds   {result['min_total_dose_Gy']:g} to {result['max_total_dose_Gy']:g} Gy",
            f"Fraction count bounds   {result['min_fraction_count']} to {result['max_fraction_count']}",
            f"Reference sample SD   {result['observed_SD_Gy']:.10g} Gy",
            f"α/β   {result['input_alpha_beta_Gy']:g} Gy    Objective   {result['criterion'].upper()}",
            f"{SOLVERS[result['solver']]}   {COORDINATES[result['coordinate']]}   "
            f"{result['search_start']:g} to {result['search_end']:g}",
            f"Generator seed   {result['seed']}",
        ]
        for key, label in (("minimum", "Minimum"), ("median", "Median")):
            value = result[key + "_simulated_SD_Gy"]
            if value is not None:
                lines.append(f"{label} generated SD   {value:.4g} Gy")
        if not manual.get():
            for other in (detail or saved).get("other_simulations", []):
                lines.append(f"Previous bounds   {other['min_total_dose_Gy']:g}–{other['max_total_dose_Gy']:g} Gy, "
                             f"{other['min_fraction_count']}–{other['max_fraction_count']} fractions   "
                             f"p = {_prescription_p_text(other)}")
                lines.append("Larger p-value   " + _prescription_p_text(
                    max((other, result), key=lambda r: r["p_value"])))
        note.set("\n".join(lines))

    def calculate():
        nonlocal manual_result
        try:
            opts = options()
            _, rows, alpha = selection()
            start, stop, step, method, coordinate, solver = search()
            detail = analysis()
            if manual.get():
                if not (size.get() and ab.get() and sd.get()):
                    raise ValueError("Enter N, α/β and the reference sample SD for a manual test.")
                args = (int(size.get()), float(sd.get()), float(ab.get()), start, stop, step, method)
                manual_result = run_with_progress(page, MONTE_CARLO_TEST,
                    lambda report: run_monte_carlo(*args, coordinate=coordinate, solver=solver,
                                                   progress=report, **opts))
            else:
                def compare(report):
                    fitted = detail
                    if fitted is None:
                        fitted = {"source_result": analyze(
                            alpha, start, stop, step, rows, method=method,
                            coordinate=coordinate, solver=solver,
                            progress=_progress_span(report, 0, .05))}
                    return run_prescription_simulation(fitted, progress=_progress_span(report, .05, 1), **opts)

                result = run_with_progress(page, MONTE_CARLO_TEST, compare)
                previous = active_result()
                prior = (detail or saved).get("other_simulations", [])
                if previous and (previous["total_sets"], previous["seed"]) != (result["total_sets"], result["seed"]):
                    prior = []
                elif previous and any(previous[k] != result[k] for k in SIMULATION_BOUND_KEYS):
                    prior = [_simulation_summary(previous)]
                saved.update(simulation=result, other_simulations=prior)
                if detail is not None:
                    detail.update(saved)
            refresh()
        except CalculationCancelled:
            return
        except Exception as exc:
            messagebox.showerror(MONTE_CARLO_TEST, str(exc), parent=page)

    def save():
        result = active_result()
        if result:
            path = filedialog.asksaveasfilename(parent=page, defaultextension=".csv",
                initialfile="MonteCarloResults.csv", filetypes=[("CSV", "*.csv")])
            if path:
                try:
                    export_simulation_csv(path, result)
                except OSError as exc:
                    messagebox.showerror("Export Monte Carlo results", str(exc), parent=page)

    def invalidate():
        saved.clear()
        refresh()

    def choose_reference():
        nonlocal manual_preference
        manual_preference = manual.get()
        refresh()

    use_manual = ttk.Checkbutton(reference, text="Enter reference values manually", variable=manual,
                                 command=choose_reference)
    use_manual.grid(row=0, column=0, sticky="w")
    ttk.Button(controls, text="Run simulation", width=0, command=calculate,
               style="Accent.TButton").pack(side="left")
    export_button = ttk.Button(results, text="Export Monte Carlo CSV…", width=0, command=save)
    export_button.pack(anchor="w", pady=(6, 0))
    _bind_vertical_scroll(canvas, canvas)
    page.bind("<Map>", lambda _event: refresh(), add="+")
    page.sampling_options = options
    page.refresh_simulation = refresh
    page.invalidate_simulation = invalidate
    refresh()


def open_analysis_window(
    parent, result, *, container=None, tabs=None, simulation_container=None, settings_path=None,
    simulation_bound_overrides=None, simulation_bounds_changed=None,
):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    if result is None:
        return None
    datasets = (
        result["sets"] if "sets" in result else [{"name": "Prescription set", "result": result}]
    )
    try:
        cache = (_prepare_analysis(datasets) if all("analysis" in ds for ds in datasets)
                 else run_with_progress(parent, "Clinical evaluation",
                                        lambda report: _prepare_analysis(datasets, report)))
    except CalculationCancelled:
        return None
    embedded = container is not None
    window = parent.winfo_toplevel() if embedded else tk.Toplevel(parent)
    if not embedded:
        window.title("RD EQD2 — Detailed analysis")
        window.geometry("1320x1000")
        window.minsize(980, 740)
    outer = ttk.Frame(container if embedded else window, padding=8)
    outer.pack(fill="both", expand=True)
    header = ttk.Frame(outer)
    header.pack(fill="x")
    ttk.Label(header, text="Optimized set").pack(side="left", padx=(0, 8))
    selector = ttk.Combobox(
        header,
        state="readonly",
        width=68,
        values=[ds.get("name") or "Prescription set" for ds in datasets],
    )
    selector.pack(side="left", fill="x", expand=True)
    selector.current(0)
    meta = tk.StringVar()
    meta_label = ttk.Label(outer, textvariable=meta, wraplength=1150)
    meta_label.pack(anchor="w", pady=(6, 4))
    outer.bind("<Configure>", lambda event: meta_label.configure(
        wraplength=max(300, event.width - 20)
    ))
    toolbar = ttk.Frame(outer)
    toolbar.pack(fill="x", pady=(0, 6))
    if tabs is None:
        tabs = ttk.Notebook(outer)
        tabs.pack(fill="both", expand=True)
    plot_page = ttk.Frame(tabs)
    clinical_page = ttk.Frame(tabs, padding=6)
    robust_page = ttk.Frame(tabs, padding=6)
    for page, label in zip((plot_page, clinical_page, robust_page), RESULT_ANALYSIS_TABS, strict=True):
        tabs.add(page, text=label)
    dispersion_tabs = ttk.Notebook(plot_page)
    dispersion_tabs.pack(fill="both", expand=True)
    dispersion_plot = ttk.Frame(dispersion_tabs)
    prescription_page = ttk.Frame(dispersion_tabs, padding=6)
    summary_page = ttk.Frame(dispersion_tabs, padding=6)
    dispersion_tabs.add(dispersion_plot, text="Plot")
    dispersion_tabs.add(prescription_page, text="Prescription values")
    dispersion_tabs.add(summary_page, text="Summary & trends")
    options_bar = ttk.Frame(dispersion_plot, padding=5)
    options_bar.pack(fill="x")
    show_lq = tk.BooleanVar(value=True)
    show_labels = tk.BooleanVar(value=True)
    show_ci = tk.BooleanVar(value=True)
    reference_var = tk.StringVar()
    def current():
        index = selector.current()
        return cache[index]

    def options():
        value = reference_var.get().strip()
        reference = float(value) if value else None
        if reference is not None and (not math.isfinite(reference) or reference <= 0):
            raise ValueError("Reference EQD2 must be positive, or left blank.")
        return {
            "show_lq": show_lq.get(),
            "show_labels": show_labels.get(),
            "show_ci": show_ci.get(),
            "reference": reference,
        }

    fig = Figure(figsize=DEFAULT_PLOT_SIZE, dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=dispersion_plot)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    def redraw():
        try:
            draw_dispersion_plot(fig, current(), **options())
            canvas.draw_idle()
        except Exception as exc:
            messagebox.showerror("Plot settings", str(exc), parent=window)

    canvas.get_tk_widget().bind("<Configure>", lambda event: redraw(), add="+")
    display_options = {}
    for label, var in [
        ("Show LQ EQD2", show_lq),
        ("Point labels", show_labels),
        ("95% confidence intervals", show_ci),
    ]:
        control = ttk.Checkbutton(options_bar, text=label, variable=var, command=redraw)
        control.pack(side="left", padx=5)
        name = "Dispersion point labels" if var is show_labels else label
        display_options[name] = ("dispersion", var, control, redraw)
    ttk.Label(options_bar, text="Reference EQD2 (Gy)").pack(side="left", padx=(15, 3))
    reference_entry = ttk.Entry(options_bar, textvariable=reference_var, width=9)
    _validate_numeric_entry(reference_entry)
    reference_entry.pack(side="left")
    ttk.Button(options_bar, text="Apply", command=redraw).pack(side="left", padx=5)

    clinical_tabs = ttk.Notebook(clinical_page)
    clinical_tabs.pack(fill="both", expand=True)
    clinical_information = ttk.Frame(clinical_tabs, padding=6)
    clinical_observations = ttk.Frame(clinical_tabs, padding=6)
    clinical_plot = ttk.Frame(clinical_tabs, padding=6)
    clinical_tabs.add(clinical_information, text="Analysis")
    clinical_tabs.add(clinical_observations, text="Observations")
    clinical_tabs.add(clinical_plot, text="Plot")
    clinical_controls = ttk.Frame(clinical_plot)
    clinical_controls.pack(fill="x", pady=(0, 6))
    clinical_text = tk.Text(clinical_information, height=9, wrap="word", borderwidth=0,
                            background="#eef2f6", foreground="#172b4d", state="disabled")
    clinical_scroll = ttk.Scrollbar(clinical_information, command=clinical_text.yview)
    clinical_text.configure(yscrollcommand=clinical_scroll.set)
    clinical_scroll.pack(side="right", fill="y")
    clinical_text.pack(fill="both", expand=True)
    _bind_vertical_scroll(clinical_information, clinical_text)
    clinical_figure = Figure(figsize=DEFAULT_PLOT_SIZE, dpi=100)
    clinical_canvas = FigureCanvasTkAgg(clinical_figure, master=clinical_plot)
    clinical_canvas.get_tk_widget().pack(fill="both", expand=True)
    show_logistic = tk.BooleanVar(value=True)
    show_logistic_ci = tk.BooleanVar(value=False)
    clinical_labels = tk.BooleanVar(value=True)
    clinical_stats = tk.BooleanVar(value=False)

    def clinical_options():
        return {
            "show_logistic": show_logistic.get(),
            "show_logistic_ci": show_logistic_ci.get(),
            "show_labels": clinical_labels.get(),
            "show_summary": clinical_stats.get(),
            "show_clinical_trend": False,
        }

    def redraw_clinical():
        draw_clinical_plot(clinical_figure, current()["clinical"], **clinical_options())
        clinical_canvas.draw_idle()

    clinical_canvas.get_tk_widget().bind("<Configure>", lambda event: redraw_clinical(), add="+")

    logistic_control = ttk.Checkbutton(clinical_controls, text="Logistic regression fit",
                                       variable=show_logistic, command=redraw_clinical)
    logistic_control.pack(side="left", padx=(0, 8))
    display_options["Logistic regression fit"] = ("clinical", show_logistic, logistic_control, redraw_clinical)
    ci_control = ttk.Checkbutton(clinical_controls, text="Logistic regression 95% CI",
                                 variable=show_logistic_ci, command=redraw_clinical)
    ci_control.pack(side="left", padx=(0, 8))
    display_options["Logistic regression 95% CI"] = (
        "clinical", show_logistic_ci, ci_control, redraw_clinical,
    )
    labels_control = ttk.Checkbutton(clinical_controls, text="Point labels",
                                     variable=clinical_labels, command=redraw_clinical)
    labels_control.pack(side="left", padx=(0, 8))
    display_options["Clinical point labels"] = (
        "clinical", clinical_labels, labels_control, redraw_clinical,
    )
    stats_control = ttk.Checkbutton(clinical_controls, text="Show statistics",
                                     variable=clinical_stats, command=redraw_clinical)
    stats_control.pack(side="left", padx=(0, 8))
    display_options["Show clinical statistics"] = ("clinical", clinical_stats, stats_control, redraw_clinical)

    def table(parent, fields, headings=None, name_width=260):
        from tkinter.font import nametofont

        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=fields, show="headings")
        for index, field in enumerate(fields):
            title = (headings or {}).get(field, field.replace("_", " "))
            tree.heading(field, text=title)
            needed = nametofont("TkHeadingFont").measure(title) + 26
            tree.column(
                field,
                width=max(needed, name_width if index == 0 else 112),
                minwidth=max(needed, 90),
                stretch=index == 0,
                anchor="w" if index == 0 else "center",
            )
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        _bind_vertical_scroll(frame, tree)
        return tree

    def populate(tree, rows):
        from tkinter.font import nametofont

        tree.delete(*tree.get_children())
        fields = tree["columns"]
        font = nametofont("TkDefaultFont")
        widths = [tree.column(col, "width") for col in fields]
        for row in rows:
            values = [_analysis_value(row.get(field), 7) for field in fields]
            tree.insert("", "end", values=values)
            for i, value in enumerate(values):
                if len(value) > 12:
                    widths[i] = max(widths[i], min(640, font.measure(value) + 24))
        for col, width in zip(fields, widths, strict=True):
            if width > tree.column(col, "width"):
                tree.column(col, width=width, minwidth=width)

    def wrapping_note(parent, variable):
        label = ttk.Label(parent, textvariable=variable, width=1, wraplength=640, justify="left")
        label.pack(fill="x", pady=(0, 6))
        label.bind("<Configure>", lambda e: label.configure(wraplength=max(1, e.width - 8)))

    comparison_bar = ttk.Frame(clinical_observations)
    comparison_bar.pack(fill="x", pady=(0, 5))
    comparison = tk.StringVar()
    wrapping_note(clinical_observations, comparison)
    clinical_table = table(
        clinical_observations,
        ("prescription", "fractionation", "d_Gy", "RD_EQD2_Gy", "local_control_pct",
         "LQ_EQD2_Gy", "RD_BED_Gy", "LQ_BED_Gy"),
        {"prescription": "Prescription", "fractionation": "(D, n)", "d_Gy": "d (Gy)",
         "RD_EQD2_Gy": "RD EQD2 (Gy)", "local_control_pct": "LTC (%)",
         "LQ_EQD2_Gy": "LQ EQD2 (Gy)", "RD_BED_Gy": "RD BED (Gy)", "LQ_BED_Gy": "LQ BED (Gy)"},
        name_width=205,
    )

    def compare_selected(_event=None):
        detail = current()
        indices = [clinical_table.index(item) for item in clinical_table.selection()]
        detail["comparison_indices"] = indices
        stats = clinical_comparison(detail["clinical"], indices)
        comparison.set("   ·   ".join(f"{key}  {value}" for key, value in stats) if stats else
                       "Select two or more rows to compare fraction sizes, EQD2 and local control. "
                       "Use Ctrl or Command for separate rows and Shift for a range.")

    def select_observations(cluster_only):
        items = clinical_table.get_children()
        if cluster_only:
            items = [items[i] for i in current()["clinical"]["cluster"]["indices"]]
        clinical_table.selection_set(items)
        if items:
            clinical_table.see(items[0])

    clinical_table.bind("<<TreeviewSelect>>", compare_selected)
    cluster_button = ttk.Button(comparison_bar, text="Select cluster", width=0,
                                command=lambda: select_observations(True))
    cluster_button.pack(side="left", padx=(0, 6))
    ttk.Button(comparison_bar, text="Select all observations", width=0,
               command=lambda: select_observations(False)).pack(side="left", padx=(0, 6))
    ttk.Button(comparison_bar, text="Clear comparison", width=0,
               command=lambda: clinical_table.selection_set(())).pack(side="left")
    pfields = (
        "prescription",
        "D_Gy",
        "n",
        "d_Gy",
        "RD_EQD2_Gy",
        "LQ_EQD2_Gy",
        "RD_BED_Gy",
        "LQ_BED_Gy",
        "local_control_pct",
        "RD_deviation_Gy",
        "RD_minus_LQ_Gy",
    )
    ptable = table(
        prescription_page,
        pfields,
        {
            "prescription": "Prescription",
            "D_Gy": "D (Gy)",
            "n": "n",
            "d_Gy": "d (Gy)",
            "RD_BED_Gy": "RD BED (Gy)",
            "RD_EQD2_Gy": "RD EQD2 (Gy)",
            "LQ_BED_Gy": "LQ BED (Gy)",
            "LQ_EQD2_Gy": "LQ EQD2 (Gy)",
            "local_control_pct": "Local tumor control (%)",
            "RD_deviation_Gy": "RD minus mean (Gy)",
            "RD_minus_LQ_Gy": "RD minus LQ (Gy)",
        },
    )
    stable = table(summary_page, ("metric", "rd", "lq"),
                   {"metric": "Statistic / descriptor", "rd": "RD", "lq": "LQ"}, 360)
    for col in ("rd", "lq"):
        stable.column(col, width=188, minwidth=155)

    robust_controls = ttk.Frame(robust_page)
    robust_controls.pack(fill="x", pady=(0, 8))
    ttk.Label(robust_controls, text="α/β (Gy, comma separated)").pack(
        side="left"
    )
    ab_values = tk.StringVar()
    sensitivity_entry = ttk.Entry(robust_controls, textvariable=ab_values, width=17)
    _validate_numeric_entry(sensitivity_entry, series=True)
    sensitivity_entry.pack(side="left", padx=7, fill="x", expand=True)
    robust_note = tk.StringVar(
        value="Run robustness analysis to calculate leave-one-out and α/β sensitivity."
    )
    wrapping_note(robust_page, robust_note)
    robust_tabs = ttk.Notebook(robust_page)
    robust_tabs.pack(fill="both", expand=True)
    range_page = ttk.Frame(robust_tabs)
    loo_page = ttk.Frame(robust_tabs)
    ab_page = ttk.Frame(robust_tabs)
    robust_tabs.add(range_page, text="Calibration range")
    robust_tabs.add(loo_page, text="Leave-one-out robustness")
    robust_tabs.add(ab_page, text="Sensitivity to α/β")
    range_table = table(range_page, ("quantity", "value"), {"quantity": "Quantity", "value": "Value"}, 430)
    loo_table = table(
        loo_page,
        (
            "omitted_prescription",
            "fractionation",
            "D_q_Gy",
            "mean_EQD2_Gy",
            "sample_SD_Gy",
            "RSD_percent",
            "eta_percent",
            "held_out_EQD2_Gy",
            "held_out_deviation_Gy",
            "absolute_deviation_in_SD",
            "absolute_deviation_percent",
            "boundary",
        ),
        {
            "omitted_prescription": "Omitted prescription",
            "fractionation": "(D, n)",
            "D_q_Gy": "Dq (Gy)",
            "mean_EQD2_Gy": "Retained mean EQD2 (Gy)",
            "RSD_percent": "RSD (%)",
            "eta_percent": "η (%)",
            "held_out_EQD2_Gy": "Held-out EQD2 (Gy)",
            "sample_SD_Gy": "Retained SD (Gy)",
            "held_out_deviation_Gy": "Deviation (Gy)",
            "absolute_deviation_in_SD": "|e_P| / SD",
            "absolute_deviation_percent": "|e_P| / mean (%)",
            "boundary": "Boundary",
        },
    )
    ab_table = table(
        ab_page,
        (
            "alpha_beta_Gy",
            "D_q_Gy",
            "D_q_change_percent",
            "alpha_beta_change_percent",
            "D_q_change_Gy",
            "mean_EQD2_Gy",
            "SD_Gy",
            "RSD_percent",
            "eta_percent",
            "boundary",
        ),
        {"alpha_beta_Gy": "Input α/β (Gy)", "D_q_Gy": "Dq (Gy)",
         "D_q_change_percent": "Dq shift (%)", "alpha_beta_change_percent": "α/β shift (%)",
         "D_q_change_Gy": "Dq shift (Gy)", "mean_EQD2_Gy": "Mean EQD2 (Gy)",
         "SD_Gy": "Sample SD (Gy)", "RSD_percent": "RSD (%)", "eta_percent": "η (%)",
         "boundary": "Boundary"},
        name_width=140,
    )
    simulation_page = simulation_container
    if simulation_page is None:
        simulation_page = ttk.Frame(tabs, padding=12)
        tabs.add(simulation_page, text=P_VALUE_TAB)

        def selection():
            dataset = datasets[selector.current()]
            key = dataset.get("id")
            fit = dataset["result"]
            return str(selector.current() if key is None else key), fit["schedules"], fit["ab"]

        def search():
            fit = current()["source_result"]
            return (fit["search_start"], fit["search_end"], fit["search_step"], fit["method"], fit["coordinate"], fit["solver"])

        _simulation_panel(simulation_page, selection, search, current,
                          {} if simulation_bound_overrides is None else simulation_bound_overrides,
                          simulation_bounds_changed or tk.IntVar(simulation_page))

    def refresh_robustness():
        detail = current()
        rows = profile_summary(detail)
        populate(range_table, [{"quantity": label, "value": (
            "Outside search interval" if value is None and "Dq bound" in label else value
        )} for label, value in rows])
        robust = detail["robustness"]
        populate(loo_table, robust["leave_one_out"] if robust else [])
        populate(ab_table, robust["alpha_beta_sensitivity"] if robust else [])
        update_robust_note()

    def update_robust_note(_event=None):
        detail = current()
        robust = detail["robustness"]
        page = robust_tabs.select()
        if page == str(range_page):
            profile = dict(profile_summary(detail))
            measure = "range" if detail["profile_measure"] == "range" else "sample SD"
            values = [_report_number(v, 3, signed=True) for k, v in profile.items() if "gradient" in k]
            robust_note.set(f"{detail['bound_pct']:g}% {measure} profile   ·   Dq span "
                            f"{_report_number(profile['Calibration span (Gy)'], 3)} Gy   ·   "
                            f"Mean gradients (left, right)   {values[0]}, {values[1]} Gy/Gy")
        elif not robust:
            robust_note.set("Run robustness analysis to calculate leave-one-out and α/β sensitivity.")
        elif page == str(ab_page):
            robust_note.set(f"Primary α/β = {detail['input_alpha_beta']:g} Gy   ·   "
                            f"Primary Dq = {detail['D_q']:.4f} Gy   ·   "
                            "Shifts are relative to the primary calibration. Boundary marks a search endpoint.")
        elif robust["leave_one_out"]:
            ranges = robust["ranges"]
            message = (f"Held-out RMSE {robust['held_out_RMSE_Gy']:.2f} Gy   ·   "
                       f"Deviation {ranges['min_held_out_deviation_Gy']:+.2f} to "
                       f"{ranges['max_held_out_deviation_Gy']:+.2f} Gy   ·   "
                       f"RSD {ranges['min_RSD_percent']:.2f}–{ranges['max_RSD_percent']:.2f}%")
            if "min_eta_percent" in ranges:
                message += f"   ·   η {ranges['min_eta_percent']:.3f}–{ranges['max_eta_percent']:.3f}%"
            if any(row["boundary"] for row in robust["leave_one_out"]):
                message += "   ·   Some fits reached the search boundary."
            robust_note.set(message + "\n" + _leave_one_out_agreement(robust))
        else:
            robust_note.set("Leave-one-out recalibration requires at least three prescriptions.")

    robust_tabs.bind("<<NotebookTabChanged>>", update_robust_note)

    def sensitivity_values():
        values = [validated_alpha_beta(value) for value in ab_values.get().split(",") if value.strip()]
        if not values:
            raise ValueError("Enter at least one positive finite α/β value for q ≥ 0.")
        return values

    def calculate_robustness():
        try:
            values = sensitivity_values()
            detail = current()
            robust = run_with_progress(window, "Robustness analysis",
                                       lambda report: run_robustness(dict(detail), values, report))
            detail["robustness"] = robust
            refresh_robustness()
        except CalculationCancelled:
            robust_note.set("Robustness calculation cancelled. Previous results are unchanged.")
        except Exception as exc:
            messagebox.showerror("Robustness analysis", str(exc), parent=window)

    ttk.Button(robust_controls, text="Run robustness analysis", width=0, command=calculate_robustness).pack(
        side="right", padx=5
    )

    def export_report_dialog():
        detail = current()
        dialog = tk.Toplevel(window)
        dialog.title("Complete report")
        dialog.transient(window)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=detail["name"], wraplength=360).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )
        fmt = tk.StringVar(dialog, value="Word")
        ttk.Label(body, text="Report format").grid(row=1, column=0, sticky="w", padx=(0, 8))
        ttk.Combobox(body, textvariable=fmt, state="readonly", values=tuple(REPORT_FORMATS)).grid(
            row=1, column=1, sticky="ew"
        )

        ttk.Label(body, text="Monte Carlo uses the fitted set and current sampling bounds.",
                  wraplength=360).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

        def save_report():
            try:
                values = sensitivity_values()
                choice = fmt.get()
                test_options = simulation_page.sampling_options()
                if choice == "LaTeX":
                    destination = filedialog.askdirectory(parent=dialog, title="Choose a folder for the LaTeX report")
                else:
                    suffix = REPORT_FORMATS[choice]
                    destination = filedialog.asksaveasfilename(
                        parent=dialog, title="Save complete report", defaultextension=suffix,
                        initialfile=f"CompleteResultsReportFor{_filename_stem(detail['name'])}{suffix}",
                        filetypes=[(choice, "*" + suffix)],
                    )
                if not destination:
                    return
                if choice != "LaTeX" and Path(destination).suffix.casefold() != suffix:
                    raise ValueError(f"Use a {suffix} filename for {choice}.")
                path = run_with_progress(dialog, "Preparing complete report",
                    lambda report: export_complete_report(
                        detail, destination, choice, values, report, **test_options,
                    ))
                dialog.destroy()
                messagebox.showinfo("Complete report", f"Saved {path}", parent=window)
            except CalculationCancelled:
                return
            except Exception as exc:
                messagebox.showerror("Complete report", str(exc), parent=dialog)

        ttk.Button(body, text="Cancel", command=dialog.destroy).grid(row=3, column=0, pady=(12, 0))
        ttk.Button(body, text="Export…", command=save_report).grid(row=3, column=1, pady=(12, 0))
        add_dialog_menu(dialog, (("Export…", save_report), ("Cancel", dialog.destroy)))

    def export_tables_dialog():
        dialog = tk.Toplevel(window)
        dialog.title("Export results")
        dialog.transient(window)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        fmt = tk.StringVar(value="CSV")
        scope = tk.StringVar(value="Current set")
        with_grid = tk.BooleanVar(value=False)
        with_robust = tk.BooleanVar(value=False)
        ttk.Label(body, text="Table format").grid(row=0, column=0, sticky="w", pady=5)
        ttk.Combobox(
            body,
            textvariable=fmt,
            state="readonly",
            values=("CSV", "Excel", "TSV", "JSON", "LaTeX"),
            width=25,
        ).grid(row=0, column=1, padx=10)
        if len(datasets) > 1:
            ttk.Label(body, text="Export scope").grid(row=1, column=0, sticky="w", pady=5)
            ttk.Combobox(
                body, textvariable=scope, state="readonly",
                values=("Current set", "All optimized sets"), width=25,
            ).grid(row=1, column=1, padx=10)
        ttk.Checkbutton(
            body, text="Include optimization grid", variable=with_grid
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(body, text="Calculate and include robustness", variable=with_robust).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=5
        )

        def save_tables():
            folder = filedialog.askdirectory(parent=dialog, title="Choose analysis export folder")
            if not folder:
                return
            try:
                indices = list(
                    range(len(datasets))
                    if scope.get() == "All optimized sets"
                    else [selector.current()]
                )
                paths = []
                if with_robust.get():
                    def calculate_all(report):
                        prepared = {}
                        for position, index in enumerate(indices):
                            detail = dict(cache[index])
                            part = _progress_span(report, position / len(indices),
                                                  (position + 1) / len(indices))
                            if detail["robustness"] is None:
                                run_robustness(detail, progress=part)
                            _report_progress(part, 1, "Robustness ready for export")
                            prepared[index] = detail
                        return prepared

                    prepared = run_with_progress(dialog, "Preparing robustness export", calculate_all)
                    for index, prepared_detail in prepared.items():
                        cache[index]["robustness"] = prepared_detail["robustness"]
                for index in indices:
                    detail = cache[index]
                    paths += export_analysis_tables(
                        detail, folder, {"LaTeX": "tex", "Excel": "xlsx"}.get(fmt.get(), fmt.get().lower()),
                        include_grid=with_grid.get()
                    )
                refresh_robustness()
                dialog.destroy()
                messagebox.showinfo(
                    "Analysis exported", f"Saved {len(paths)} file(s) to {folder}", parent=window
                )
            except CalculationCancelled:
                return
            except Exception as exc:
                messagebox.showerror("Export error", str(exc), parent=dialog)

        ttk.Button(body, text="Cancel", command=dialog.destroy).grid(row=4, column=0, pady=(12, 0))
        ttk.Button(body, text="Choose folder and export…", command=save_tables).grid(
            row=4, column=1, pady=(12, 0)
        )
        def choose_report():
            dialog.destroy()
            export_report_dialog()

        ttk.Button(body, text="Export complete report…", command=choose_report).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        add_dialog_menu(dialog, (("Choose folder and export…", save_tables),
                                 ("Export complete report…", choose_report), ("Cancel", dialog.destroy)))

    ttk.Button(toolbar, text="Export results…", command=export_tables_dialog).pack(side="left")

    def select_set(_event=None):
        a = current()
        rd = a["models"]["RD"]
        meta.set(
            f"α/β = {a['alpha_beta']:g} Gy · Dq = {a['D_q']:.6f} Gy · N = {rd['N']} · "
            + f"r = {a['r']:.4f} · s = {_analysis_value(a['s'], 4)} Gy⁻¹ · "
            + f"Mean EQD2 ± SD = {rd['mean']:.2f} ± {rd['SD']:.2f} Gy · RSD = {rd['RSD']:.2f}% · "
            + (f"η = {rd['eta']:.3f}%" if rd['eta'] is not None else "η = N/A")
            + (" · Optimum at search boundary" if a["boundary"] else "")
        )
        reference_var.set("" if a["reference"] is None else f"{a['reference']:.12g}")
        ab_values.set(
            ", ".join(
                f"{v:g}"
                for v in [
                    a["input_alpha_beta"] * 2 / 3,
                    a["input_alpha_beta"],
                    a["input_alpha_beta"] * 4 / 3,
                ]
            )
        )
        populate(ptable, a["prescriptions"])
        populate(stable, comparison_summary(a))
        clinical = a["clinical"]
        populate(clinical_table, _clinical_observation_rows(clinical))
        cluster_button.configure(state="normal" if clinical and clinical["cluster"] else "disabled")
        compare_selected()
        if clinical:
            summary = clinical_basic_summary(clinical)
            information = (
                f"Clinical summary   ·   {len(clinical['observations'])} of {rd['N']} prescriptions with LTC\n"
                + "\n".join(f"{key}: {value}" for key, value in summary)
                + "\n\nLogistic regression fit\n" + clinical_logistic_summary(clinical)
            )
        else:
            information = "Enter observed local control in the prescription set editor."
        clinical_text.configure(state="normal")
        clinical_text.delete("1.0", "end")
        clinical_text.insert("1.0", information)
        clinical_text.configure(state="disabled")
        logistic = clinical["logistic"] if clinical else None
        logistic_control.configure(state="normal" if logistic else "disabled")
        has_interval = logistic is not None and logistic.get("coefficient_covariance") is not None
        ci_control.configure(state="normal" if has_interval else "disabled")
        refresh_robustness()
        if simulation_container is None:
            simulation_page.invalidate_simulation()
        else:
            simulation_page.refresh_simulation()
        redraw()
        redraw_clinical()
        update_plot_actions()

    def selected_plot():
        page = tabs.select()
        if page == str(plot_page) and dispersion_tabs.select() == str(dispersion_plot):
            return "dispersion"
        if (page == str(clinical_page) and clinical_tabs.select() == str(clinical_plot)
                and current()["clinical"] is not None):
            return "clinical"
        return None

    def output_plot(printing=False):
        kind = selected_plot()
        if kind is None:
            return
        try:
            data, display = ((current()["clinical"], clinical_options()) if kind == "clinical"
                             else (current(), options()))
        except ValueError as exc:
            messagebox.showerror("Plot settings", str(exc), parent=window)
            return
        plot_output_dialog(window, kind, data, display, settings_path, printing)

    def save_selected_plot():
        output_plot()

    def print_selected_plot():
        output_plot(printing=True)

    def update_plot_actions(_event=None):
        if embedded:
            tabs.event_generate("<<NotebookTabChanged>>", when="tail")
        else:
            state = "normal" if selected_plot() is not None else "disabled"
            analysis_file.entryconfigure("Save plot…", state=state)
            analysis_file.entryconfigure("Print plot…", state=state)
            analysis_commands.entryconfigure("Apply reference EQD2",
                                             state="normal" if selected_plot() == "dispersion" else "disabled")
            analysis_commands.entryconfigure("Run robustness analysis",
                                             state="normal" if tabs.select() == str(robust_page) else "disabled")
            sync_plot_view_options(view_menu, display_options, selected_plot())

    dispersion_tabs.bind("<<NotebookTabChanged>>", update_plot_actions, add="+")
    clinical_tabs.bind("<<NotebookTabChanged>>", update_plot_actions, add="+")
    selector.bind("<<ComboboxSelected>>", select_set)
    if embedded:
        toolbar.pack_forget()
        outer.export_tables = export_tables_dialog
        outer.export_report = export_report_dialog
        outer.output_plot = output_plot
        outer.selected_plot = selected_plot
        outer.display_options = display_options
        outer.apply_reference = redraw
        outer.run_robustness = calculate_robustness
        outer.is_dispersion = lambda: selected_plot() == "dispersion"
        outer.is_robustness = lambda: tabs.select() == str(robust_page)
        outer.can_save_plot = lambda: selected_plot() is not None
    else:
        analysis_menubar = tk.Menu(window)
        window.configure(menu=analysis_menubar)
        analysis_file = tk.Menu(analysis_menubar, tearoff=False)
        analysis_menubar.add_cascade(label="File", menu=analysis_file)
        add_plot_edit_menu(window, analysis_menubar, settings_path)
        analysis_file.add_command(label="Save plot…", accelerator="Ctrl+S", command=save_selected_plot)
        analysis_file.add_command(label="Print plot…", accelerator="Ctrl+P", command=print_selected_plot)
        analysis_file.add_command(label="Export results…", command=export_tables_dialog)
        analysis_file.add_command(label="Export complete report…", command=export_report_dialog)
        analysis_file.add_separator()
        analysis_file.add_command(label="Close", command=window.destroy)
        analysis_commands = tk.Menu(analysis_menubar, tearoff=False)
        analysis_menubar.add_cascade(label="Analysis", menu=analysis_commands)
        analysis_commands.add_command(label="Apply reference EQD2", command=redraw)
        analysis_commands.add_command(label="Run robustness analysis", command=calculate_robustness)
        view_menu = tk.Menu(analysis_menubar, tearoff=False)
        analysis_menubar.add_cascade(label="View", menu=view_menu)
        for page in tabs.tabs():
            view_menu.add_command(label=tabs.tab(page, "text"), command=lambda page=page: tabs.select(page))
        add_plot_view_options(view_menu)
        add_manual_menu(window, analysis_menubar)
        tabs.bind("<<NotebookTabChanged>>", update_plot_actions, add="+")
        window.bind("<Control-s>", lambda event: save_selected_plot())
        window.bind("<Control-p>", lambda event: print_selected_plot())
        window.bind("<Escape>", lambda event: window.destroy())
    select_set()
    update_plot_actions()
    return outer if embedded else window


def launch_gui(db_path=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    store = (
        PrescriptionStore(path=db_path, initial_sets=DEFAULT_SETS)
        if db_path is not None
        else PrescriptionStore(initial_sets=DEFAULT_SETS)
    )
    root = tk.Tk()
    root.title("RD Dq Optimizer")
    configure_desktop_style(root)
    root.geometry("1440x1040")
    root.minsize(1100, 780)
    panel = ttk.Frame(root, padding=14)
    panel.pack(fill="both", expand=True)
    heading = ttk.Frame(panel)
    heading.pack(fill="x", pady=(0, 14))
    title = ttk.Frame(heading)
    title.pack(side="left")
    ttk.Label(title, text="Dq calibration", style="Title.TLabel").pack(anchor="w")
    ttk.Label(title, text="Resilience–Depletion", style="Subtitle.TLabel").pack(anchor="w")
    workspace = ttk.Panedwindow(panel, orient="horizontal")
    workspace.pack(fill="both", expand=True)
    sidebar = ttk.Panedwindow(workspace, orient="vertical", width=280)
    content = ttk.LabelFrame(workspace, text="Workspace", padding=8)
    workspace_tabs = ttk.Notebook(content)
    workspace_tabs.pack(fill="both", expand=True)
    workspace.add(sidebar, weight=0)
    workspace.add(content, weight=1)
    settings = ttk.LabelFrame(sidebar, text="Optimization settings", padding=12)
    settings_panel, controls, settings_canvas = _vertical_scroll_panel(settings)
    settings_panel.pack(fill="both", expand=True)

    var_start = tk.StringVar(value=f"{DEFAULT_Q_START:g}")
    var_end = tk.StringVar(value=f"{DEFAULT_Q_END:g}")
    var_step = tk.StringVar(value=f"{DEFAULT_Q_STEP:g}")
    var_bound_pct = tk.StringVar(value="5")
    method_labels = {
        "sse": "Sum of squared deviations",
        "range": "Range (max − min)",
    }
    var_method = tk.StringVar(value=method_labels["sse"])
    plot_settings_path = store.path.with_name("plot_settings.json")
    axis_name = tk.StringVar(value=COORDINATES["dq"])
    solver_name = tk.StringVar(value=SOLVERS["grid"])
    active_axis = "dq"
    axis_limits = {"r": ("0", "0.999", "0.001")}
    limit_labels = []
    for row, label, var, choices in (
            (0, "Parameterization", axis_name, COORDINATES),
            (2, "Optimization method", solver_name, SOLVERS)):
        ttk.Label(controls,text=label).grid(row=row,sticky="w")
        ttk.Combobox(controls, textvariable=var, state="readonly",
                     values=list(choices.values())).grid(row=row+1,sticky="ew",pady=(2,6))
    for index, (label, var) in enumerate(
        [("Search start (Gy)", var_start), ("Search end (Gy)", var_end), ("Search step (Gy)", var_step)]
    ):
        caption = ttk.Label(controls,text=label)
        limit_labels.append(caption)
        caption.grid(row=index*2+4,column=0,sticky="w",pady=(0,3))
        entry = ttk.Entry(controls, textvariable=var, width=24)
        _validate_numeric_entry(entry, signed=var is not var_step)
        entry.grid(row=index*2+5,column=0,sticky="ew",pady=(0,8))
    step_entry = entry
    ttk.Label(controls, text="Objective function").grid(row=10, column=0, sticky="w", pady=(0, 3))
    methods = ttk.Combobox(
        controls, textvariable=var_method, state="readonly", width=26,
        values=list(method_labels.values()),
    )
    methods.grid(row=11, column=0, sticky="ew", pady=(0, 8))
    ttk.Label(controls, text="Profile tolerance (%)").grid(row=12, column=0, sticky="w", pady=(0, 3))
    tolerance_entry = ttk.Entry(controls, textvariable=var_bound_pct)
    _validate_numeric_entry(tolerance_entry)
    tolerance_entry.grid(row=13, column=0, sticky="ew")
    controls.columnconfigure(0, weight=1)
    help_text = tk.StringVar(value="Fixed α/β from Prescriptions. Both endpoints are tested.")
    ttk.Label(controls,textvariable=help_text,wraplength=240).grid(row=14,column=0,sticky="ew",pady=6)

    def search_options():
        return dict(coordinate=next(k for k,v in COORDINATES.items() if v == axis_name.get()),
                    solver=next(k for k,v in SOLVERS.items() if v == solver_name.get()))

    def search_changed(*_):
        nonlocal active_axis
        options = search_options()
        new_axis = options["coordinate"]
        if new_axis != active_axis:
            fields = (var_start,var_end,var_step)
            axis_limits[active_axis] = tuple(v.get() for v in fields)
            active_axis = new_axis
            for var,val in zip(fields,axis_limits[new_axis],strict=True):
                var.set(val)
        units = " (Gy)" if new_axis == "dq" else " (r)"
        for label,part in zip(limit_labels,("start","end","step"),strict=True):
            label.configure(text="Search "+part+units)
        bounded = options["solver"] == "brent"
        step_entry.configure(state="disabled" if bounded else "normal")
        help_text.set("Fixed α/β from Prescriptions. " + {
            "brent":"Assumes one minimum per sign branch. Step is unused.",
            "grid":"Only grid points are compared.",
            "hybrid":"Brent refines the sampled minima."}[options["solver"]])
        invalidate_result()

    def search_step():
        return 0. if search_options()["solver"] == "brent" else float(var_step.get())
    _bind_vertical_scroll(settings_canvas, settings_canvas)
    _bind_vertical_scroll(controls, settings_canvas)

    setbox = ttk.LabelFrame(sidebar, text="Prescription sets", padding=10)
    sidebar.add(setbox, weight=1)
    sidebar.add(settings, weight=1)
    focused = tk.StringVar()
    management_actions = ttk.Frame(setbox)
    management_actions.pack(fill="x", pady=(0, 8))
    for index, (label, command) in enumerate(
        [
            ("New set", lambda: edit_dialog()),
            ("Edit set", lambda: edit_selected()),
            ("Import…", lambda: import_set_csv()),
            ("Export…", lambda: export_set()),
        ]
    ):
        ttk.Button(management_actions, text=label, width=11, command=command).grid(
            row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3
        )
    for column in (0, 1):
        management_actions.columnconfigure(column, weight=1, uniform="set_actions")
    check_frame = ttk.Frame(setbox)
    check_frame.pack(fill="both", expand=True)
    selection_canvas = tk.Canvas(check_frame, width=250, height=180, highlightthickness=0,
                                 background="#ffffff")
    check_scroll = ttk.Scrollbar(check_frame, orient="vertical", command=selection_canvas.yview)
    check_hscroll = ttk.Scrollbar(setbox, orient="horizontal", command=selection_canvas.xview)
    selection_canvas.configure(yscrollcommand=check_scroll.set, xscrollcommand=check_hscroll.set)
    check_hscroll.pack(side="bottom", fill="x")
    selection_canvas.pack(side="left", fill="both", expand=True)
    check_scroll.pack(side="right", fill="y")
    check_items = ttk.Frame(selection_canvas)
    selection_id = selection_canvas.create_window((0, 0), window=check_items, anchor="nw")
    check_items.bind(
        "<Configure>",
        lambda event: selection_canvas.configure(scrollregion=selection_canvas.bbox("all")),
    )
    selection_canvas.bind(
        "<Configure>",
        lambda event: selection_canvas.itemconfigure(
            selection_id, width=max(event.width, check_items.winfo_reqwidth())
        ),
    )
    prescription_list = ttk.LabelFrame(workspace_tabs, text="Prescription details", padding=8)
    workspace_tabs.add(prescription_list, text="Prescriptions")
    prescription_tabs = ttk.Notebook(prescription_list)
    prescription_tabs.enable_traversal()
    prescription_tabs.pack(fill="both", expand=True)
    empty_prescriptions = ttk.Label(
        prescription_list, text="Select a prescription set to view its prescriptions."
    )
    tab_views = {}
    dataset_cache = {}
    set_labels = {}
    selections = PrescriptionsSelection()
    simulation_bounds_changed = tk.IntVar(root)
    syncing_tabs = False
    result_holder = {"result": None, "analysis_window": None}

    bar = ttk.Frame(heading)
    bar.pack(side="right", anchor="center")
    status = tk.StringVar(value="Ready · Select prescriptions and run optimization.")
    status_bar = ttk.Label(root, textvariable=status, style="Subtitle.TLabel", padding=(14, 8),
                           wraplength=1380)
    status_bar.pack(side="bottom", fill="x", before=panel)
    root.bind("<Configure>", lambda event: status_bar.configure(
        wraplength=max(500, event.width - 30)
    ) if event.widget is root else None)
    results_area = ttk.Frame(workspace_tabs, padding=8)
    workspace_tabs.add(results_area, text="Results")
    simulation_area = ttk.Frame(workspace_tabs, padding=12)
    workspace_tabs.add(simulation_area, text=P_VALUE_TAB)
    result_toolbar = ttk.Frame(results_area)
    result_toolbar.pack(fill="x", pady=(0, 6))
    ttk.Label(result_toolbar, text="Results", font=("TkDefaultFont", 11, "bold")).pack(side="left")
    results_box = ttk.LabelFrame(results_area, text="Calibration summary", padding=(6, 3))
    results_box.pack(fill="x", pady=(0, 6))
    # Retain access to all result columns on narrower displays.
    results_grid = ttk.Frame(results_box)
    results_grid.pack(fill="x", expand=True)
    columns = (
        "prescriptions_set",
        "N",
        "ab",
        "dq",
        "criterion",
        "mean",
        "sample_sd",
        "rsd",
        "eta",
        "range",
        "bounds",
        "location",
        "span",
        "grad_left",
        "grad_right",
        "r",
        "s",
        "eq_min",
        "eq_max",
    )
    from tkinter.font import nametofont

    results_table = ttk.Treeview(results_grid, columns=columns, show="headings", height=2)
    for key, label, width in [
        ("prescriptions_set", "Prescription set", 250),
        ("N", "N", 48),
        ("ab", "α/β (Gy)", 86),
        ("dq", "Dq (Gy)", 100),
        ("criterion", "Minimum objective value", 155),
        ("mean", "Mean EQD2 (Gy)", 125),
        ("sample_sd", "Sample SD (Gy)", 120),
        ("rsd", "RSD (%)", 85),
        ("eta", "η (%)", 85),
        ("range", "EQD2 span (Gy)", 120),
        ("bounds", "Dq profile bounds (Gy)", 175),
        ("location", "Minimum location", 125),
        ("span", "Dq span (Gy)", 105),
        ("grad_left", "Left gradient (Gy/Gy)", 150),
        ("grad_right", "Right gradient (Gy/Gy)", 150),
        ("r", "r", 82),
        ("s", "s (Gy⁻¹)", 92),
        ("eq_min", "Minimum EQD2 (Gy)", 145),
        ("eq_max", "Maximum EQD2 (Gy)", 145),
    ]:
        results_table.heading(key, text=label)
        results_table.column(
            key, width=max(width, nametofont("TkHeadingFont").measure(label) + 22),
            stretch=False, anchor="w" if key == "prescriptions_set" else "center"
        )
    results_scroll = ttk.Scrollbar(results_grid, orient="vertical", command=results_table.yview)
    results_hscroll = ttk.Scrollbar(results_grid, orient="horizontal", command=results_table.xview)
    results_table.configure(yscrollcommand=results_scroll.set, xscrollcommand=results_hscroll.set)
    results_table.grid(row=0, column=0, sticky="nsew")
    results_scroll.grid(row=0, column=1, sticky="ns")
    results_hscroll.grid(row=1, column=0, sticky="ew")
    results_grid.columnconfigure(0, weight=1)
    _bind_vertical_scroll(results_grid, results_table)
    analysis_controls = ttk.Frame(results_area)
    analysis_controls.pack(fill="x")
    result_tabs = ttk.Notebook(results_area)
    result_tabs.pack(fill="both", expand=True)
    plotbox = ttk.Frame(result_tabs)
    result_tabs.add(plotbox, text="Optimization profile")
    fig = Figure(figsize=(DEFAULT_PLOT_SETTINGS["width_in"], DEFAULT_PLOT_SETTINGS["height_in"]), dpi=100)
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=plotbox)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    def resize_profile(_event):
        result = result_holder["result"]
        if result is not None:
            draw_range_plot(ax, result)
            canvas.draw_idle()

    canvas.get_tk_widget().bind("<Configure>", resize_profile, add="+")

    def clear_analysis_tabs():
        for widget in result_tabs.winfo_children():
            if widget is not plotbox:
                if str(widget) in result_tabs.tabs():
                    result_tabs.forget(widget)
                widget.destroy()
        for child in analysis_controls.winfo_children():
            child.destroy()
        result_holder.pop("embedded_analysis", None)

    def draw_blank_plot():
        ax.clear()
        ax.set_axis_off()
        ax.text(0.5, 0.58, "Run optimization to view results", transform=ax.transAxes,
                ha="center", va="center", fontsize=16, fontweight="bold", color="#172b4d")
        ax.text(0.5, 0.43, "Select prescriptions and review the settings to begin.",
                transform=ax.transAxes, ha="center", va="center", fontsize=11, color="#627088")
        fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.05)

    def can_run():
        record = dataset_cache.get(focused.get())
        return record is not None and len(selections.selected_rows(record)) >= 2

    def sync_action_states(_event=None):
        run_state = "normal" if can_run() else "disabled"
        analysis_state = "normal" if result_holder["result"] is not None else "disabled"
        run_button.configure(state=run_state)
        analysis_button.configure(state=analysis_state)
        analysis_menu.entryconfigure("Run optimization", state=run_state)
        analysis_menu.entryconfigure("Analysis…", state=analysis_state)
        file_menu.entryconfigure("Export results…", state=analysis_state)
        file_menu.entryconfigure("Export complete report…", state=analysis_state)
        export_button.configure(state=analysis_state)
        view = result_holder.get("embedded_analysis")
        plot_ready = analysis_state == "normal" and workspace_tabs.select() == str(results_area) and (
            result_tabs.select() == str(plotbox) or (view is not None and view.can_save_plot())
        )
        for label in ("Save plot…", "Print plot…"):
            file_menu.entryconfigure(label, state="normal" if plot_ready else "disabled")
        results_visible = workspace_tabs.select() == str(results_area)
        analysis_menu.entryconfigure("Apply reference EQD2", state=(
            "normal" if view is not None and results_visible and view.is_dispersion() else "disabled"
        ))
        analysis_menu.entryconfigure("Run robustness analysis", state=(
            "normal" if view is not None and results_visible and view.is_robustness() else "disabled"
        ))
        sync_plot_view_options(view_menu, view.display_options if view else None,
                               view.selected_plot() if view and results_visible else None)
        set_state = "normal" if focused.get() in tab_views else "disabled"
        for label in ("Save α/β", "Select all prescriptions", "Clear all prescriptions"):
            set_menu.entryconfigure(label, state=set_state)

    def invalidate_result(*_args):
        clear_analysis_tabs()
        for label in RESULT_ANALYSIS_TABS:
            page = ttk.Frame(result_tabs)
            result_tabs.add(page, text=label, state="disabled")
        result_tabs.select(plotbox)
        existing = result_holder.get("analysis_window")
        if existing is not None and existing.winfo_exists():
            existing.destroy()
        result_holder["analysis_window"] = None
        result_holder["result"] = None
        if hasattr(simulation_area, "invalidate_simulation"):
            simulation_area.invalidate_simulation()
        for item in results_table.get_children():
            results_table.delete(item)
        status.set("Inputs changed. Run optimization to update the plot and results.")
        draw_blank_plot()
        canvas.draw_idle()
        sync_action_states()

    def method_key():
        return next(
            (key for key, label in method_labels.items() if label == var_method.get()), "sse"
        )

    def method_changed(_event=None):
        invalidate_result()

    def refresh_set_label(key):
        full = dataset_cache[key]
        count = len(selections.selected_rows(full))
        ab = selections.alpha_beta_text[key].strip() or "—"
        set_labels[key].set(
            f"{full['name']}\nα/β = {ab} Gy · {count}/{len(full['prescriptions'])} selected"
        )

    def refresh_prescriptions(key):
        if key not in dataset_cache or key not in tab_views:
            return
        full, view = dataset_cache[key], tab_views[key]
        tree = view["tree"]
        selected = tree.selection()
        visible = tree.yview()[0]
        tree.delete(*tree.get_children())
        for index, prescription in enumerate(full["prescriptions"]):
            name, total, fx = prescription.schedule_key
            checked = selections.is_included(full, index)
            control = prescription.local_control_pct
            tree.insert(
                "",
                "end",
                iid=str(index),
                tags=("even" if index % 2 == 0 else "odd",),
                values=(
                    "☑" if checked else "☐",
                    name,
                    f"{total:g}",
                    fx,
                    f"{total / fx:.4g}",
                    "Yes" if prescription == reference_schedule(full) else "",
                    f"{control:.4g}%" if control is not None else "",
                ),
            )
        tree.selection_set([row for row in selected if tree.exists(row)])
        tree.yview_moveto(visible)
        count = len(selections.selected_rows(full))
        total = len(full["prescriptions"])
        view["optimize_all"].set(count == total)
        view["optimize_all_button"].state(["alternate" if 0 < count < total else "!alternate"])
        view["summary"].set(
            f"{count} of {total} prescriptions selected · "
            f"{sum(p.local_control_pct is not None for p in full['prescriptions'])} observed outcomes"
        )
        refresh_set_label(key)

    def alpha_beta_changed(key):
        if syncing_tabs or key not in dataset_cache or key not in tab_views:
            return
        selections.alpha_beta_text[key] = tab_views[key]["ab"].get()
        refresh_set_label(key)
        invalidate_result()

    def save_main_alpha_beta(key):
        if key not in dataset_cache or key not in tab_views:
            return
        try:
            ab = store.update_alpha_beta(int(key), tab_views[key]["ab"].get())
        except (ValueError, KeyError, sqlite3.Error) as exc:
            messagebox.showerror("Cannot save α/β", str(exc), parent=root)
            return
        refresh_sets(prefer_id=int(key))
        status.set(
            f"Saved α/β = {ab:g} Gy for {dataset_cache[key]['name']}. Run optimization to update results."
        )

    def select_prescriptions(value, key):
        if key not in dataset_cache:
            return
        full = dataset_cache[key]
        selections.simulation_bound_overrides.pop(key, None)
        selections.set_included(full, range(len(full["prescriptions"])), value)
        refresh_prescriptions(key)
        invalidate_result()

    def toggle_prescriptions(indices, key):
        if key not in dataset_cache or not indices:
            return
        full = dataset_cache[key]
        include = not all(selections.is_included(full, index) for index in indices)
        selections.simulation_bound_overrides.pop(key, None)
        selections.set_included(full, indices, include)
        refresh_prescriptions(key)
        invalidate_result()

    def prescription_click(event, key):
        tree = event.widget
        row = tree.identify_row(event.y)
        if row and tree.identify_column(event.x) == "#1":
            tree.focus(row)
            tree.selection_set(row)
            tree.focus_set()
            toggle_prescriptions([int(row)], key)
            return "break"

    def prescription_space(event, key):
        toggle_prescriptions([int(row) for row in event.widget.selection()], key)
        return "break"

    def create_set_tab(key):
        frame = ttk.Frame(prescription_tabs, padding=(4, 6))
        ab_bar = ttk.Frame(frame)
        ab_bar.pack(fill="x", pady=(0, 5))
        ttk.Label(ab_bar, text="Fixed α/β (Gy)").pack(side="left", padx=(0, 6))
        ab = tk.StringVar(value=selections.alpha_beta_text[key])
        ab_entry = ttk.Entry(ab_bar, textvariable=ab, width=12)
        _validate_numeric_entry(ab_entry)
        ab_entry.pack(side="left")
        ttk.Button(ab_bar, text="Save α/β", width=14, command=lambda: save_main_alpha_beta(key)).pack(
            side="left", padx=(6, 14)
        )
        selection_bar = ttk.Frame(frame)
        selection_bar.pack(fill="x", pady=(0, 5))
        optimize_all = tk.BooleanVar(frame)
        optimize_all_button = ttk.Checkbutton(
            selection_bar, text="Include all prescriptions", variable=optimize_all,
            command=lambda: select_prescriptions(optimize_all.get(), key),
        )
        optimize_all_button.pack(side="left", padx=(0, 12))
        summary = tk.StringVar()
        ttk.Label(selection_bar, textvariable=summary).pack(side="left")
        details_area = ttk.Frame(frame)
        details_area.pack(fill="both", expand=True)
        tree = ttk.Treeview(
            details_area,
            columns=("include", "name", "D", "n", "d", "reference", "local_control"),
            show="headings",
            height=10,
        )
        tree.tag_configure("even", background="#ffffff")
        tree.tag_configure("odd", background="#f3f6fa")
        for column, heading, width in [
            ("include", "Include", 70),
            ("name", "Prescription", 300),
            ("D", "D (Gy)", 85),
            ("n", "n", 80),
            ("d", "d (Gy)", 90),
            ("reference", "Reference", 80),
            ("local_control", "Local tumor control (%)", 120),
        ]:
            tree.heading(column, text=heading)
            tree.column(
                column,
                width=width,
                minwidth=60,
                stretch=(column == "name"),
                anchor="w" if column == "name" else "center",
            )
        vertical = ttk.Scrollbar(details_area, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(details_area, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        details_area.columnconfigure(0, weight=1)
        details_area.rowconfigure(0, weight=1)
        _bind_vertical_scroll(details_area, tree)
        tree.bind("<Button-1>", lambda event: prescription_click(event, key))
        tree.bind("<space>", lambda event: prescription_space(event, key))
        tab_views[key] = {
            "frame": frame, "ab": ab, "summary": summary, "tree": tree,
            "optimize_all": optimize_all, "optimize_all_button": optimize_all_button,
        }
        ab.trace_add("write", lambda *_args: alpha_beta_changed(key))
        prescription_tabs.add(frame, text=dataset_cache[key]["name"])
        refresh_prescriptions(key)

    def sync_prescription_tab():
        nonlocal syncing_tabs
        key = focused.get()
        syncing_tabs = True
        try:
            for previous in list(tab_views):
                if previous != key or key not in dataset_cache:
                    frame = tab_views.pop(previous)["frame"]
                    prescription_tabs.forget(frame)
                    frame.destroy()
            if key in dataset_cache:
                if key not in tab_views:
                    create_set_tab(key)
                else:
                    tab_views[key]["ab"].set(selections.alpha_beta_text[key])
                    refresh_prescriptions(key)
                prescription_tabs.tab(tab_views[key]["frame"], text=dataset_cache[key]["name"])
                empty_prescriptions.pack_forget()
                prescription_tabs.pack(fill="both", expand=True)
            else:
                prescription_tabs.pack_forget()
                empty_prescriptions.pack(anchor="w", padx=6, pady=12)
        finally:
            syncing_tabs = False

    def export_set():
        key = focused.get()
        if key not in dataset_cache:
            messagebox.showinfo(
                "Export prescription set", "Select a prescription set first.", parent=root
            )
            return
        try:
            record = selections.configured_set(dataset_cache[key])
        except ValueError as exc:
            messagebox.showerror("Cannot export prescription set", str(exc), parent=root)
            return
        dialog = tk.Toplevel(root)
        dialog.title("Export prescription set")
        dialog.transient(root)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        formats = {"CSV": ".csv", "Excel": ".xlsx", "JSON": ".json"}
        fmt = tk.StringVar(dialog, value="CSV")
        ttk.Label(body, text="File format").grid(row=0, column=0, padx=(0, 8))
        ttk.Combobox(body, textvariable=fmt, state="readonly", values=tuple(formats)).grid(row=0, column=1)

        def export():
            suffix = formats[fmt.get()]
            path = filedialog.asksaveasfilename(
                parent=dialog, title="Export prescription set", defaultextension=suffix,
                initialfile=_filename_stem(record["name"]) + "PrescriptionSet" + suffix,
                filetypes=[(fmt.get(), "*" + suffix)],
            )
            if not path:
                return
            try:
                export_prescriptions_set(record, Path(path).with_suffix(suffix))
            except (OSError, ValueError) as exc:
                messagebox.showerror("Cannot export prescription set", str(exc), parent=dialog)
                return
            status.set(f"Exported {len(record['prescriptions'])} prescriptions from {record['name']}.")
            dialog.destroy()

        ttk.Button(body, text="Cancel", command=dialog.destroy).grid(row=1, column=0, pady=(12, 0))
        ttk.Button(body, text="Export…", command=export).grid(row=1, column=1, pady=(12, 0))
        add_dialog_menu(dialog, (("Export…", export), ("Cancel", dialog.destroy)))

    def selected_set_changed():
        selections.simulation_bound_overrides.pop(focused.get(), None)
        simulation_bounds_changed.set(simulation_bounds_changed.get() + 1)
        if focused.get() in tab_views:
            return
        sync_prescription_tab()
        invalidate_result()

    def reveal_set(event):
        """Keep a set selector visible when navigating long lists with the keyboard."""
        widget = event.widget
        top, height = selection_canvas.canvasy(0), selection_canvas.winfo_height()
        y, h = widget.winfo_y(), widget.winfo_height()
        full_height = max(1, check_items.winfo_height())
        if y < top:
            selection_canvas.yview_moveto(y / full_height)
        elif y + h > top + height:
            selection_canvas.yview_moveto((y + h - height) / full_height)

    _bind_vertical_scroll(check_frame, selection_canvas)
    _bind_vertical_scroll(check_hscroll, selection_canvas)

    def refresh_sets(prefer_id=None):
        preferred = str(prefer_id) if prefer_id is not None else focused.get()
        for child in check_items.winfo_children():
            child.destroy()
        dataset_cache.clear()
        set_labels.clear()
        records = [store.get_set(record["id"]) for record in store.list_sets()]
        selections.sync(records)
        for full in records:
            key = str(full["id"])
            dataset_cache[key] = full
            set_labels[key] = tk.StringVar()
            refresh_set_label(key)
            button = ttk.Radiobutton(
                check_items, variable=focused, value=key, command=selected_set_changed,
                textvariable=set_labels[key],
            )
            button.pack(anchor="w", padx=4, pady=4)
            _bind_vertical_scroll(button, selection_canvas)
            button.bind("<FocusIn>", reveal_set)
        default = next((key for key, full in dataset_cache.items() if full["name"] == PROSTATE_SET_NAME),
                       next(iter(dataset_cache), ""))
        focused.set(preferred if preferred in dataset_cache else default)
        sync_prescription_tab()
        invalidate_result()

    def import_set_csv():
        path = filedialog.askopenfilename(
            parent=root,
            title="Import prescription set from CSV",
            filetypes=[
                ("CSV files", "*.csv"),
                ("Tab-separated files", "*.tsv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            imported = read_prescriptions_set_csv(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot import prescription set", str(exc), parent=root)
            return
        edit_dialog(imported=imported)

    def edit_dialog(record=None, imported=None):
        dialog = tk.Toplevel(root)
        dialog.title(
            "Review imported prescription set"
            if imported is not None
            else "New prescription set"
            if record is None
            else "Edit prescription set"
        )
        dialog.geometry("1020x610")
        dialog.minsize(840, 420)
        dialog.transient(root)
        dialog.grab_set()

        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)
        top = ttk.LabelFrame(
            body, text="Prescription set information — all fields required", padding=10
        )
        top.pack(fill="x")
        ttk.Label(top, text="Prescription set name").grid(row=0, column=0, sticky="w", padx=5)
        ttk.Label(top, text="α/β (Gy)").grid(row=0, column=1, sticky="w", padx=5)
        draft = record or imported or {}
        set_name = tk.StringVar(value=draft.get("name", ""))
        alpha_beta = tk.StringVar(
            value=f"{draft['alpha_beta']:g}" if draft.get("alpha_beta") is not None else ""
        )
        name_entry = tk.Entry(top, textvariable=set_name, width=48)
        ab_entry = tk.Entry(top, textvariable=alpha_beta, width=14)
        _validate_numeric_entry(ab_entry)
        name_entry.grid(row=1, column=0, sticky="we", padx=5, pady=(0, 4))
        ab_entry.grid(row=1, column=1, sticky="w", padx=5, pady=(0, 4))
        top.columnconfigure(0, weight=1)

        prescriptions = ttk.LabelFrame(
            body, text="Radiotherapy prescriptions", padding=8
        )
        prescriptions.pack(fill="both", expand=True, pady=(10, 6))
        reference_choice = tk.StringVar(value="auto")
        ttk.Radiobutton(
            prescriptions,
            text="Automatic reference (first 2 Gy/fraction prescription)",
            variable=reference_choice,
            value="auto",
        ).pack(anchor="w", pady=(0, 6))
        column_headers = ttk.Frame(prescriptions)
        column_headers.pack(fill="x", padx=(0, 16))
        widths = (78, 185, 92, 108, 162, 84)
        for column, heading in enumerate(
            ("Reference", "Prescription name", "Total dose (Gy)", "Fractions", "Local tumor control (%)")
        ):
            ttk.Label(column_headers, text=heading).grid(row=0, column=column, sticky="w", padx=3)
        for column, width in enumerate(widths):
            column_headers.columnconfigure(column, minsize=width, weight=int(column == 1))
        ttk.Label(column_headers, text="Optional").grid(row=1, column=4, sticky="w", padx=3)

        scrolling = ttk.Frame(prescriptions)
        scrolling.pack(fill="both", expand=True)
        sc_canvas = tk.Canvas(scrolling, highlightthickness=0)
        scrollbar = ttk.Scrollbar(scrolling, orient="vertical", command=sc_canvas.yview)
        sc_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        sc_canvas.pack(side="left", fill="both", expand=True)
        rows_parent = ttk.Frame(sc_canvas)
        canvas_id = sc_canvas.create_window((0, 0), window=rows_parent, anchor="nw")
        rows_parent.bind(
            "<Configure>", lambda e: sc_canvas.configure(scrollregion=sc_canvas.bbox("all"))
        )
        sc_canvas.bind("<Configure>", lambda e: sc_canvas.itemconfigure(canvas_id, width=e.width))
        _bind_vertical_scroll(scrolling, sc_canvas)
        rows = []
        next_row_id = 0

        def remove_row(row):
            if len(rows) <= 2:
                messagebox.showinfo(
                    "Radiotherapy prescriptions",
                    "At least two prescriptions are required.",
                    parent=dialog,
                )
                return
            rows.remove(row)
            if reference_choice.get() == row["id"]:
                reference_choice.set("auto")
            row["frame"].destroy()

        def add_row(name="", D="", n="", control=None):
            nonlocal next_row_id
            row_id = str(next_row_id)
            next_row_id += 1
            frame = ttk.Frame(rows_parent)
            frame.pack(fill="x", pady=3)
            ttk.Radiobutton(frame, variable=reference_choice, value=row_id).grid(
                row=0, column=0, sticky="w", padx=3
            )
            name_var, D_var, n_var = (
                tk.StringVar(value=name),
                tk.StringVar(value=str(D)),
                tk.StringVar(value=str(n)),
            )
            control_var = tk.StringVar(value="" if control is None else str(control))
            e_name = tk.Entry(frame, textvariable=name_var, width=18)
            e_D = tk.Entry(frame, textvariable=D_var, width=8)
            e_n = tk.Entry(frame, textvariable=n_var, width=8)
            e_control = tk.Entry(frame, textvariable=control_var, width=12)
            _validate_numeric_entry(e_D)
            _validate_numeric_entry(e_n, integer=True)
            _validate_numeric_entry(e_control)
            for column, entry in enumerate((e_name, e_D, e_n, e_control), start=1):
                entry.grid(row=0, column=column, sticky="ew", padx=3)
            for column, width in enumerate(widths):
                frame.columnconfigure(column, minsize=width, weight=int(column == 1))
            row = {
                "id": row_id,
                "frame": frame,
                "values": (name_var, D_var, n_var),
                "entries": (e_name, e_D, e_n),
                "control": control_var,
                "control_entry": e_control,
            }
            ttk.Button(frame, text="Remove", command=lambda: remove_row(row)).grid(
                row=0, column=5, sticky="e", padx=(6, 2)
            )
            _bind_vertical_scroll(frame, sc_canvas)
            rows.append(row)
            sc_canvas.yview_moveto(1.0)

        previous = draft.get("prescriptions")
        if previous:
            chosen_reference = draft.get("reference_prescription")
            reference_key = (Prescription.from_value(chosen_reference).schedule_key
                             if chosen_reference is not None else None)
            for prescription in previous:
                add_row(prescription.name, prescription.total_gy, prescription.fractions,
                        prescription.local_control_pct)
                if prescription.schedule_key == reference_key:
                    reference_choice.set(rows[-1]["id"])
        else:
            add_row()
            add_row()

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=3)
        ttk.Button(actions, text="+ Add prescription", command=add_row).pack(side="left")

        def save_form():
            valid = True

            def mark(entry, error):
                nonlocal valid
                entry.configure(bg="#ffe9e9" if error else "white")
                if error:
                    valid = False

            mark(name_entry, not set_name.get().strip())
            try:
                ab = float(alpha_beta.get())
                ab_bad = not math.isfinite(ab) or ab <= 0
            except ValueError:
                ab_bad = True
            mark(ab_entry, ab_bad)
            saved_rows = []
            bad_controls = False
            for row in rows:
                variables = row["values"]
                values = [v.get().strip() for v in variables]
                mark(row["entries"][0], not values[0])
                try:
                    total = float(values[1])
                    bad_total = not math.isfinite(total) or total <= 0
                except ValueError:
                    bad_total = True
                try:
                    nf = float(values[2])
                    bad_n = not math.isfinite(nf) or nf <= 0 or not nf.is_integer()
                except ValueError:
                    bad_n = True
                mark(row["entries"][1], bad_total)
                mark(row["entries"][2], bad_n)
                try:
                    control = validated_local_control(row["control"].get())
                    mark(row["control_entry"], False)
                except ValueError:
                    mark(row["control_entry"], True)
                    bad_controls = True
                    control = None
                if valid:
                    saved_rows.append(Prescription(*values, control))
            if not valid:
                messagebox.showerror(
                    "Prescription inputs",
                    "Local tumor control must be a percentage from 0 to 100, or left blank."
                    if bad_controls else "Enter the required names and positive α/β and D values, "
                    "with a positive integer number of fractions.",
                    parent=dialog,
                )
                return
            try:
                new_id = store.save_set(
                    set_name.get(),
                    alpha_beta.get(),
                    saved_rows,
                    set_id=record["id"] if record else None,
                    reference_prescription=next(
                        (
                            values
                            for row, values in zip(rows, saved_rows, strict=True)
                            if row["id"] == reference_choice.get()
                        ),
                        None,
                    ),
                )
            except (ValueError, KeyError) as exc:
                messagebox.showerror("Cannot save prescription set", str(exc), parent=dialog)
                return
            dialog.destroy()
            selections.alpha_beta_text.pop(str(new_id), None)
            refresh_sets(prefer_id=new_id)

        ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="right", padx=4)
        ttk.Button(actions, text="Save prescription set", command=save_form).pack(
            side="right", padx=4
        )
        add_dialog_menu(dialog, (("Save prescription set", save_form),
                                 ("Add prescription", add_row), ("Cancel", dialog.destroy)))
        menubar = dialog.nametowidget(dialog.cget("menu"))

        def fill_remove_menu():
            remove_menu.delete(0, "end")
            for index, row in enumerate(rows, start=1):
                label = row["values"][0].get().strip() or f"Prescription {index}"
                remove_menu.add_command(label=label, command=lambda row=row: remove_row(row))

        remove_menu = tk.Menu(menubar, tearoff=False, postcommand=fill_remove_menu)
        menubar.add_cascade(label="Remove prescription", menu=remove_menu)
        name_entry.focus_set()

    def edit_selected():
        if focused.get() in dataset_cache:
            edit_dialog(store.get_set(int(focused.get())))
        else:
            messagebox.showinfo("Edit", "Select a saved prescription set first.")

    def delete_selected():
        key = focused.get()
        if key not in dataset_cache:
            return
        name = dataset_cache[key]["name"]
        if messagebox.askyesno(
            "Delete prescription set",
            f'Permanently delete prescription set "{name}" and all its prescriptions?',
            parent=root,
        ):
            store.delete_set(int(key))
            focused.set("")
            refresh_sets()

    def run():
        if not can_run():
            return
        try:
            selected = selections.configured_set(dataset_cache[focused.get()])
            method = next(
                (key for key, label in method_labels.items() if label == var_method.get()),
                None,
            )
            if method is None:
                raise ValueError("Select a valid RD EQD2 minimization criterion.")
            start, stop, step = float(var_start.get()), float(var_end.get()), search_step()
            options = search_options()
            tolerance = float(var_bound_pct.get())

            def calculate(report):
                result = analyze_selected([selected], start, stop, step, method=method,
                                          **options,
                                          bound_pct=tolerance,
                                          progress=_progress_span(report, 0, .75))
                details = _prepare_analysis(result["sets"], _progress_span(report, .75, 1))
                for index, dataset in enumerate(result["sets"]):
                    dataset["analysis"] = details[index]
                return result

            res = run_with_progress(root, "Minimizing and evaluating prescriptions", calculate)
            results_table.heading(
                "bounds",
                text=f"{res['bound_pct']:g}% {'range' if method == 'range' else 'SD'} bounds (Gy)",
            )
            existing = result_holder.get("analysis_window")
            if existing is not None and existing.winfo_exists():
                existing.destroy()
            result_holder["analysis_window"] = None
            result_holder["result"] = res
            clear_analysis_tabs()
            result_holder["embedded_analysis"] = open_analysis_window(
                root, res, container=analysis_controls, tabs=result_tabs, simulation_container=simulation_area,
                settings_path=plot_settings_path,
                simulation_bound_overrides=selections.simulation_bound_overrides,
                simulation_bounds_changed=simulation_bounds_changed,
            )
            result_tabs.select(plotbox)
            for item in results_table.get_children():
                results_table.delete(item)
            results_table.configure(height=min(3, len(res["sets"])))
            boundary_count = 0
            for dataset in res["sets"]:
                r = dataset["result"]
                i = r["idx"]
                boundary = i == 0 or i == len(r["q"]) - 1
                boundary_count += int(boundary)
                objective = {"range": r["spread"], "sse": r["sse"]}[method][i]
                lo, hi = r["profile_bounds"]
                bounds_text = (
                    f"{lo:.3f}–{hi:.3f}" if lo is not None and hi is not None else "Outside search"
                )
                detail = dataset["analysis"]
                profile = dict(profile_summary(detail))
                results_table.insert(
                    "",
                    "end",
                    values=(
                        dataset["name"],
                        len(r["schedules"]),
                        f"{r['signed_ab']:g}",
                        f"{r['q'][i]:.5g}",
                        f"{objective:.3f}",
                        f"{r['mean'][i]:.3f}",
                        f"{r['sample_sd'][i]:.3f}",
                        f"{r['rsd'][i]:.3f}",
                        f"{r['eta'][i]:.3f}" if np.isfinite(r["eta"][i]) else "N/A",
                        f"{r['spread'][i]:.3f}",
                        bounds_text,
                        "BOUNDARY" if boundary else "Interior",
                        _report_number(profile["Calibration span (Gy)"], 3),
                        *(_report_number(v, 3, signed=True) for k, v in profile.items() if "gradient" in k),
                        _report_number(detail["r"], 4), _report_number(detail["s"], 4),
                        _report_number(detail["models"]["RD"]["minimum"]),
                        _report_number(detail["models"]["RD"]["maximum"]),
                    ),
                )
            status.set(
                f"{selected['name']} · {len(selected['prescriptions'])} prescriptions · "
                f"{solver_name.get()} · {axis_name.get()} · {OBJECTIVES[method]} · {res['bound_pct']:g}% profile bounds. "
                + (
                    "Boundary minimum. Check bounds."
                    if boundary_count
                    else "Interior minimum."
                )
            )
            ax.set_axis_on()
            draw_range_plot(ax, res)
            canvas.draw()
            sync_action_states()
            workspace_tabs.select(results_area)
        except CalculationCancelled:
            status.set("Optimization cancelled. No partial results were applied.")
            sync_action_states()
        except Exception as exc:
            invalidate_result()
            status.set("Optimization failed. Review the inputs and run again.")
            messagebox.showerror("Calculation error", str(exc), parent=root)

    def open_analysis():
        if result_holder["result"] is None:
            return
        existing = result_holder.get("analysis_window")
        if existing is not None and existing.winfo_exists():
            existing.lift()
            existing.focus_set()
            return
        result_holder["analysis_window"] = open_analysis_window(
            root, result_holder["result"], settings_path=plot_settings_path,
            simulation_bound_overrides=selections.simulation_bound_overrides,
            simulation_bounds_changed=simulation_bounds_changed,
        )

    analysis_button = ttk.Button(result_toolbar, text="Analysis…", command=open_analysis)
    analysis_button.pack(side="right", padx=(8, 0))
    run_button = ttk.Button(bar, text="Run optimization", style="Accent.TButton", command=run)
    run_button.pack(side="right")
    menubar = tk.Menu(root)
    root.configure(menu=menubar)
    file_menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="File", menu=file_menu)
    add_plot_edit_menu(root, menubar, plot_settings_path)

    def output_current_plot(printing=False):
        result = result_holder["result"]
        if result is None or workspace_tabs.select() != str(results_area):
            return
        if result_tabs.select() == str(plotbox):
            plot_output_dialog(root, "profile", result, {}, plot_settings_path, printing)
        else:
            view = result_holder.get("embedded_analysis")
            if view is not None:
                view.output_plot(printing)

    def save_current_plot():
        output_current_plot()

    def print_current_plot():
        output_current_plot(printing=True)

    def export_results():
        view = result_holder.get("embedded_analysis")
        if view is not None:
            view.export_tables()

    def export_report():
        view = result_holder.get("embedded_analysis")
        if view is not None:
            view.export_report()

    file_menu.add_command(label="Save plot…", accelerator="Ctrl+S", command=save_current_plot)
    file_menu.add_command(label="Print plot…", accelerator="Ctrl+P", command=print_current_plot)
    file_menu.add_command(label="Export results…", command=export_results)
    file_menu.add_command(label="Export complete report…", command=export_report)
    file_menu.add_separator()
    file_menu.add_command(label="Exit", command=root.destroy)
    export_button = ttk.Button(result_toolbar, text="Export results…", command=export_results)
    export_button.pack(side="right", padx=(8, 0))
    set_menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="Prescriptions", menu=set_menu)
    set_menu.add_command(label="New prescription set", accelerator="Ctrl+N", command=edit_dialog)
    set_menu.add_command(label="Import prescription set…", accelerator="Ctrl+O", command=import_set_csv)
    set_menu.add_command(label="Export prescription set…", command=export_set)
    set_menu.add_separator()
    set_menu.add_command(label="Edit prescription set", command=edit_selected)
    set_menu.add_command(label="Delete prescription set", command=delete_selected)
    set_menu.add_separator()
    set_menu.add_command(label="Save α/β", command=lambda: save_main_alpha_beta(focused.get()))
    set_menu.add_command(label="Select all prescriptions", command=lambda: select_prescriptions(True, focused.get()))
    set_menu.add_command(label="Clear all prescriptions", command=lambda: select_prescriptions(False, focused.get()))

    def visible_analysis_command(command):
        view = result_holder.get("embedded_analysis")
        if view is not None and workspace_tabs.select() == str(results_area):
            getattr(view, command)()

    analysis_menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="Analysis", menu=analysis_menu)
    analysis_menu.add_command(label="Run optimization", accelerator="Ctrl+R", command=run)
    analysis_menu.add_command(label="Analysis…", command=open_analysis)
    analysis_menu.add_command(label="Apply reference EQD2",
                              command=lambda: visible_analysis_command("apply_reference"))
    analysis_menu.add_command(label="Run robustness analysis",
                              command=lambda: visible_analysis_command("run_robustness"))
    view_menu = tk.Menu(menubar, tearoff=False)
    menubar.add_cascade(label="View", menu=view_menu)
    view_menu.add_command(label="Prescriptions", command=lambda: workspace_tabs.select(prescription_list))
    view_menu.add_command(label="Results", command=lambda: workspace_tabs.select(results_area))
    view_menu.add_command(label=P_VALUE_TAB, command=lambda: workspace_tabs.select(simulation_area))
    view_menu.add_separator()

    def select_result_tab(label):
        for page in result_tabs.tabs():
            if result_tabs.tab(page, "text") == label and result_tabs.tab(page, "state") != "disabled":
                workspace_tabs.select(results_area)
                result_tabs.select(page)
                return

    for label in ("Optimization profile", *RESULT_ANALYSIS_TABS):
        view_menu.add_command(label=label, command=lambda label=label: select_result_tab(label))
    add_plot_view_options(view_menu)
    help_menu = add_manual_menu(root, menubar)
    help_menu.add_command(label="About RD Dq Optimizer", command=lambda: messagebox.showinfo(
        "RD Dq Optimizer", "RD Dq Optimizer\nResilience–Depletion EQD2 and BED calculations.", parent=root
    ))
    for shortcut, command in (("<Control-n>", edit_dialog), ("<Control-o>", import_set_csv),
                              ("<Control-r>", run), ("<Control-s>", save_current_plot),
                              ("<Control-p>", print_current_plot)):
        root.bind(shortcut, lambda event, command=command: command())
    result_tabs.bind("<<NotebookTabChanged>>", sync_action_states, add="+")
    workspace_tabs.bind("<<NotebookTabChanged>>", sync_action_states, add="+")
    sidebar_initialized = False

    def initialize_sidebar(_event=None):
        nonlocal sidebar_initialized
        if not sidebar_initialized and sidebar.winfo_height() > 100:
            sidebar.sashpos(0, int(sidebar.winfo_height() * 0.50))
            sidebar_initialized = True

    sidebar.bind("<Map>", lambda event: root.after_idle(initialize_sidebar), add="+")
    if sidebar.winfo_ismapped():
        root.after_idle(initialize_sidebar)
    methods.bind("<<ComboboxSelected>>", method_changed)
    axis_name.trace_add("write", search_changed)
    solver_name.trace_add("write", search_changed)
    for var in (var_start, var_end, var_step, var_bound_pct):
        var.trace_add("write", invalidate_result)
    refresh_sets()

    def simulation_selection():
        key = focused.get()
        record = dataset_cache.get(key)
        rows = selections.selected_rows(record) if record else []
        return key, rows, selections.alpha_beta_text.get(key)

    def simulation_search():
        options = search_options()
        return (float(var_start.get()),float(var_end.get()),search_step(),method_key(),
                options["coordinate"],options["solver"])

    def simulation_analysis():
        result = result_holder["result"]
        return result["sets"][0]["analysis"] if result else None

    selections.simulation_bound_overrides[focused.get()] = DEFAULT_SIMULATION_BOUNDS.copy()
    _simulation_panel(simulation_area, simulation_selection, simulation_search, simulation_analysis,
                      selections.simulation_bound_overrides, simulation_bounds_changed)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(
        description="RD EQD2 Optimizer — calibrate Dq from radiotherapy prescriptions"
    )
    parser.add_argument("--batch", action="store_true", help="run from command line, no GUI")
    parser.add_argument(
        "--ab",
        type=float,
        default=None,
        help="positive alpha/beta value for q >= 0 (Gy); q < 0 uses its negative",
    )
    parser.add_argument("--dq-start", type=float, default=DEFAULT_Q_START)
    parser.add_argument("--dq-end", type=float, default=DEFAULT_Q_END)
    parser.add_argument("--dq-step", type=float, default=DEFAULT_Q_STEP)
    parser.add_argument("--coordinate","--parameterization",choices=tuple(COORDINATES),default="dq")
    parser.add_argument("--solver",choices=tuple(SOLVERS),default="grid")
    parser.add_argument("--r-start",type=float,default=0.)
    parser.add_argument("--r-end",type=float,default=.999)
    parser.add_argument("--r-step",type=float,default=.001)
    parser.add_argument(
        "--bound-pct",
        type=float,
        default=5.0,
        help="percentage above minimum sample EQD2 SD (SSE) or range (range method); default: 5",
    )
    parser.add_argument(
        "--dataset",
        choices=["prostate"],
        default="prostate",
        help="built-in prescription set (prostate)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        help="read schedule CSV with name,total_gy,fractions and optional "
        "prescriptions_set,alpha_beta,is_reference,local_control_pct",
    )
    parser.add_argument(
        "--set", dest="set_name", type=str, help="batch-optimize a saved prescription set by name"
    )
    parser.add_argument(
        "--db", type=str, help="path to prescriptions database (default: user data folder)"
    )
    parser.add_argument(
        "--method", "--objective",
        choices=tuple(OBJECTIVES),
        default="sse",
        help="EQD2 objective, SSE (default) or range",
    )
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument(
        "--plot-title",
        default=None,
        help="custom graph title; default is the RD EQD2 minimization profile for the selected criterion",
    )
    a = parser.parse_args()
    if not a.batch:
        return launch_gui(db_path=a.db)
    if a.csv and a.set_name:
        parser.error("Use either --csv or --set, not both.")
    if a.set_name:
        db = (
            PrescriptionStore(path=a.db, initial_sets=DEFAULT_SETS)
            if a.db
            else PrescriptionStore(initial_sets=DEFAULT_SETS)
        )
        record = db.find_set(a.set_name)
        if record is None:
            parser.error(f"No saved prescription set called {a.set_name!r} in the database.")
        data = record["prescriptions"]
        reference_record = record
        ab = record["alpha_beta"] if a.ab is None else a.ab
    else:
        if a.csv:
            imported = read_prescriptions_set_csv(a.csv)
            reference_record = imported
            data = imported["prescriptions"]
            ab = (
                (imported["alpha_beta"] if imported["alpha_beta"] is not None else 1.5)
                if a.ab is None
                else a.ab
            )
        else:
            data = PROSTATE_SET["prescriptions"]
            reference_record = DEFAULT_SETS[PROSTATE_SET_NAME]
            ab = PROSTATE_ALPHA_BETA if a.ab is None else a.ab
    limits = ((a.dq_start,a.dq_end,a.dq_step) if a.coordinate=="dq"
              else (a.r_start,a.r_end,a.r_step))
    result = analyze(ab,*limits,data,method=a.method,bound_pct=a.bound_pct,
                     coordinate=a.coordinate,solver=a.solver)
    result["plot_settings"] = normalized_plot_settings({"title": a.plot_title or ""})
    result["reference_prescription"] = reference_schedule(reference_record)
    export(result, a.out)
    i = result["idx"]
    print("Symbolic formula:", EQD2_EXPR)
    print("Optimization", SOLVERS[a.solver], COORDINATES[a.coordinate], OBJECTIVES[a.method])
    print(
        f"input alpha/beta={result['ab']:g} Gy; fitted alpha/beta={result['signed_ab']:g} Gy; Dq={result['q'][i]:.6f} Gy; SSE={result['sse'][i]:.4f} Gy^2; range={result['spread'][i]:.4f} Gy; sample SD={result['sample_sd'][i]:.4f} Gy; mean={result['mean'][i]:.4f} Gy"
    )
    print(
        f"{result['bound_pct']:g}% {'range' if a.method == 'range' else 'SD'} profile bounds:",
        result["profile_bounds"],
    )
    if i in (0, len(result["q"]) - 1):
        print("WARNING: optimum is on grid boundary.")
    for prescription, eq in zip(result["schedules"], result["eqd2"][i], strict=True):
        name, total, fx = prescription.schedule_key
        print(f"{name:32} {total:g} Gy/{fx} fx  -> {eq:.3f} Gy EQD2")
    detail = build_analysis({"name": a.set_name or "Prescription set", "result": result})
    run_robustness(detail)
    export_analysis_tables(detail, a.out)
    print("Saved results to", a.out)


if __name__ == "__main__":
    main()
