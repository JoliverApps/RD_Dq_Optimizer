"""Integration checks run against both source and the packaged executable."""

import csv
import json
import tempfile
from pathlib import Path


def check_math_and_plot_interval(app, folder):
    """Check RD values independently and verify the requested plotting interval."""
    from unittest.mock import patch

    import mpmath as mp
    import numpy as np
    from matplotlib.figure import Figure

    with mp.workdps(80):
        for sign in (1, -1):
            for ab in (1e-6, 1.5, 10, 1e6):
                for q_scale in (1e-14, 1e-6, 0.01, 1, 1e6, 1e14, 1e20):
                    q = sign * q_scale
                    a_mp, q_mp = sign * mp.mpf(ab), mp.mpf(q)
                    root = mp.sqrt(1 + 2 * a_mp / q_mp)
                    rate = (root - 1) / a_mp if sign > 0 else (-1 - root) / a_mp
                    reserve = q_mp * rate
                    doses = (0.01, 1.8, 2.0, 9.5, 100)
                    expected_bed = [
                        float((mp.mpf(d) + q_mp * mp.expm1(-rate * d)) / (1 - reserve))
                        for d in doses
                    ]
                    bed = app.fraction_bed(ab, [q], doses)[0]
                    np.testing.assert_allclose(bed, expected_bed, rtol=1e-12)
                    expected_eqd2 = 40 * np.array(expected_bed) / expected_bed[2]
                    np.testing.assert_allclose(
                        app.EQD2_FN(ab, q, doses, 20), expected_eqd2, rtol=1e-12
                    )
        for ratio, candidate in ((1.5, 3.5), (5, -3)):
            np.testing.assert_allclose(
                app.EQD2_FN(ratio, candidate, np.array([1.8, 2, 6]), 20),
                app._EQD2_SYMBOLIC_FN(ratio, candidate, np.array([1.8, 2, 6]), 20),
                rtol=1e-13,
            )

    schedules = [("Reference", 60, 30), ("Other", 48, 4)]
    grid = app.grid_values(-3.2, 4.9, 0.7)
    assert grid[0] == -3.2 and grid[-1] == 4.9 and 0 in grid
    cases = [(10, -20.3, 13.7), (10, -14.3, 6.2)]
    for ab, start, stop in cases:
        fitted = app.analyze(ab, start, stop, 0.9, schedules)
        assert fitted["search_start"] == start and fitted["search_end"] == stop
        assert fitted["q"][0] == start and fitted["q"][-1] == stop
        assert np.count_nonzero(fitted["q"] == 0) == 1
        fitted["plot_settings"] = {"x_min": 0, "x_max": 1}
        fig = Figure(figsize=(8, 5))
        ax = fig.add_subplot(111)
        app.draw_range_plot(ax, fitted)
        np.testing.assert_array_equal(ax.get_xlim(), [start, stop])
        curve = ax.lines[0]
        assert curve.get_xdata().min() < 0 < curve.get_xdata().max()
        assert np.all(np.isfinite(curve.get_ydata()))
        app.export_image(fitted, folder / f"signed-profile-{ab}.png", ppi=100)

    # The profile interval belongs to the connected region around the selected minimum.
    points = np.linspace(-9, -1, 161)
    measures = 1 + np.sin(np.pi * (points + 5) / 4) ** 2

    def profile_values(_ab, q, _schedules):
        sd = 1 + np.sin(np.pi * (np.asarray(q) + 5) / 4) ** 2
        return np.column_stack((70 - sd / np.sqrt(2), 70 + sd / np.sqrt(2)))

    with patch.object(app, "evaluate", profile_values):
        bounds = app._profile_bounds(
            10, -5, schedules, 1.0, lower=-9, upper=-1, profile=(points, measures)
        )
    radius = 4 * np.arcsin(np.sqrt(0.05)) / np.pi
    np.testing.assert_allclose(bounds, [-5 - radius, -5 + radius], atol=1e-11)
    flat = app.analyze(10, -9, -1, 0.1, [("A", 60, 30), ("B", 60, 30)])
    assert flat["profile_bounds"] == (None, None)


def check_signed_model(app, folder):
    """Check the signed extension against independently integrated hazards."""
    import sqlite3

    import mpmath as mp
    import numpy as np
    from matplotlib.figure import Figure

    mp.mp.dps = 50
    schedules = [("Reference", 78, 39), ("Large fractions", 30, 5), ("Small fractions", 54, 30)]
    for reserve, rate, ab in ((0.8, 0.3, 5 / 3), (-0.8, 0.3, 15), (-3.0, 0.5, 16 / 3)):
        q = reserve / rate

        def effect(dose, reserve=reserve, rate=rate):
            return mp.quad(lambda x: 1 - mp.mpf(reserve) * mp.exp(-mp.mpf(rate) * x), [0, dose])

        expected = [float(2 * n * effect(total / n) / effect(2)) for _, total, n in schedules]
        np.testing.assert_allclose(app.evaluate(ab, [q], schedules)[0], expected, rtol=2e-13)
        np.testing.assert_allclose(
            app.EQD2_FN(
                ab, q, [total / n for _, total, n in schedules], [n for _, _, n in schedules]
            ),
            expected,
            rtol=2e-13,
        )
        actual_r, actual_s = app.rd_parameters(ab, [q])
        np.testing.assert_allclose([actual_r[0], actual_s[0]], [reserve, rate], rtol=2e-14)

    physical = np.array([total for _, total, _ in schedules])
    for ab in (1.5, 2.0, 10):
        np.testing.assert_array_equal(app.evaluate(ab, [0], schedules)[0], physical)
        assert app.EQD2_FN(ab, 0, 3, 10) == 30
        near = 1e-12
        np.testing.assert_allclose(app.evaluate(ab, [near], schedules)[0], physical, atol=1e-9)
        boundary = app.analyze(ab, 0, 0, 0.1, schedules)
        detail = app.build_analysis({"name": "Linear boundary", "result": boundary})
        assert detail["r"] == 0 and detail["s"] is None
        assert all(p["RD_BED_Gy"] == p["D_Gy"] for p in detail["prescriptions"])
        app.export_analysis_tables(detail, folder / f"boundary-{ab}", "json")
        app.draw_dispersion_plot(Figure(), detail)
    values = app.evaluate(1.5, [-1, 0, 1], schedules)
    assert np.isfinite(values).all()
    for invalid in (0, -1.5, float("nan"), float("inf"), -float("inf")):
        try:
            app.validated_alpha_beta(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid alpha/beta was accepted")

    # Construct isoeffective schedules using independent scalar inversion.
    ab, q = 5.0, -3.0
    selected_ab = -ab
    rate = (-1 - mp.sqrt(1 + 2 * selected_ab / q)) / selected_ab

    def effect(dose):
        return dose - q * (1 - mp.exp(-rate * dose))

    synthetic = []
    for n in (10, 20, 30, 39, 50):
        dose = float(mp.findroot(lambda d, n=n: n * effect(d) - 39 * effect(2), (0, 20)))
        synthetic.append((f"Schedule {n}", n * dose, n))
    for method in app.OBJECTIVES:
        fitted = app.analyze(ab, -20, 20, 0.02, synthetic, method=method)
        np.testing.assert_allclose(fitted["q"][fitted["idx"]], q, atol=2e-6, rtol=0)
        assert fitted["ab"] == ab and fitted["signed_ab"] == -ab
        assert fitted["q"].min() < 0 < fitted["q"].max()
    fitted = app.analyze(ab, -20, 0, 0.02, schedules)
    detail = app.build_analysis({"name": "Inverse shoulder", "result": fitted})
    app.run_robustness(detail)
    app.export_analysis_tables(detail, folder / "negative-analysis", "json")
    app.draw_dispersion_plot(Figure(), detail)
    positive = app.analyze(1.5, -20, 20, 0.02, schedules)
    assert positive["q"][0] == -20 and positive["q"][-1] == 20
    assert app.evaluate(1.5, [1e12], schedules).min() > 0
    mixed = app.analyze_selected(
        [
            {"name": "Positive", "alpha_beta": 1.5, "prescriptions": schedules},
            {"name": "Second", "alpha_beta": 5, "prescriptions": schedules},
        ],
        -20,
        20,
        0.05,
    )
    assert len(mixed["sets"]) == 2
    app.export(mixed, folder / "mixed-signs")
    crossing = app._profile_bounds(5, -3, synthetic, 0.1, lower=-20, upper=0)
    assert crossing[0] < -3 < crossing[1]
    for q_crossing in crossing:
        np.testing.assert_allclose(
            app.evaluate(5, [q_crossing], synthetic)[0].std(ddof=1),
            0.105,
            atol=1e-10,
        )

    # Existing positive-only databases must migrate without losing child rows.
    path = folder / "old-positive-only.sqlite3"
    with sqlite3.connect(path) as con:
        con.executescript("""
            CREATE TABLE tumors (id INTEGER PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                alpha_beta REAL NOT NULL CHECK (alpha_beta > 0));
            CREATE TABLE prescriptions (id INTEGER PRIMARY KEY,
                tumor_id INTEGER NOT NULL REFERENCES tumors(id) ON DELETE CASCADE,
                name TEXT NOT NULL, total_gy REAL NOT NULL, fractions INTEGER NOT NULL,
                position INTEGER NOT NULL, UNIQUE(tumor_id,name));
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO tumors VALUES (7,'Retained',1.5);
            INSERT INTO prescriptions VALUES (11,7,'Reference',78,39,0);
            INSERT INTO prescriptions VALUES (12,7,'Other',30,5,1);
            INSERT INTO metadata VALUES ('default_prescriptions_sets_seeded','1');
        """)
    store = app.PrescriptionStore(path, app.DEFAULT_SETS)
    assert len(store.list_sets()) == 1
    assert store.get_set(7)["prescriptions"] == app.validate_schedules(
        [("Reference", 78, 39), ("Other", 30, 5)]
    )
    store.update_alpha_beta(7, 5)
    reopened = app.PrescriptionStore(path)
    assert reopened.get_set(7)["alpha_beta"] == 5
    app.export_prescriptions_set(reopened.get_set(7), folder / "signed.csv")
    assert app.read_prescriptions_set_csv(folder / "signed.csv")["alpha_beta"] == 5
    with reopened._connection() as con:
        assert [row[0] for row in con.execute("SELECT id FROM prescriptions ORDER BY id")] == [
            11,
            12,
        ]
        assert not con.execute("PRAGMA foreign_key_check").fetchall()
    reopened.delete_set(7)
    with reopened._connection() as con:
        assert con.execute("SELECT count(*) FROM prescriptions").fetchone()[0] == 0


def check_full_signed_profile(app, folder):
    """Check direct q-selected signs and the 15-prescription NSCLC set."""
    import numpy as np
    from matplotlib.figure import Figure

    doses = [
        (70, 35),
        (66, 33),
        (50, 20),
        (52.5, 15),
        (60, 15),
        (60, 8),
        (60, 5),
        (50, 4),
        (48, 4),
        (66, 3),
        (60, 3),
        (54, 3),
        (45, 3),
        (34, 1),
        (30, 1),
    ]
    nsclc = [
        (f"NSCLC {index + 1}", total, fractions) for index, (total, fractions) in enumerate(doses)
    ]
    result = app.analyze(10, -50, 50, 0.05, nsclc)
    assert result["ab"] == 10 and len(result["schedules"]) == 15
    assert result["q"][0] == -50 and result["q"][-1] == 50
    assert np.count_nonzero(result["q"] == 0) == 1
    assert np.all(np.isfinite(result["eqd2"])) and np.all(result["eqd2"] > 0)
    np.testing.assert_array_equal(
        result["eqd2"][result["q"] == 0][0], [total for _, total, _ in nsclc]
    )
    reserve, rate = app.rd_parameters(10, [-3, 3])
    np.testing.assert_allclose(2 * (1 - reserve) / (reserve * rate), [-10, 10], rtol=1e-13)
    for ab in (10, 20):
        zero = app.analyze(ab, 0, 0, 0.1, nsclc)
        assert zero["signed_ab"] == ab and zero["q"].tolist() == [0]

    # Around zero EQD2 approaches the same smooth rational curve from both sides.
    q = np.array([-1e-4, -1e-6, 0, 1e-6, 1e-4])
    n = np.array([fractions for _, _, fractions in nsclc])
    d = np.array([total / fractions for _, total, fractions in nsclc])
    expected = 2 * n * (d - q[:, None]) / (2 - q[:, None])
    np.testing.assert_allclose(app.evaluate(10, q, nsclc), expected, rtol=1e-13)
    h = 1e-5
    around = app.evaluate(10, [-h, 0, h], nsclc)
    derivative = (around[2] - around[0]) / (2 * h)
    np.testing.assert_allclose(derivative, n * (d - 2) / 2, rtol=2e-8, atol=1e-8)

    fig = Figure()
    ax = fig.add_subplot(111)
    app.draw_range_plot(ax, result)
    assert ax.get_xlim() == (-50, 50)
    assert ax.lines[0].get_xdata().min() == -50
    assert ax.lines[0].get_xdata().max() == 50
    app.export(result, folder / "nsclc-full-profile")
    with (folder / "nsclc-full-profile" / "OptimizationGridResults.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        q_value = float(row["Dq_Gy"])
        assert float(row["alpha_beta_Gy"]) == (10 if q_value >= 0 else -10)
    assert sum(float(row["Dq_Gy"]) == 0 for row in rows) == 1


def check_signed_reconstruction(app):
    """Recover classical descriptors from primitive r,s,k, retaining their signs."""
    import numpy as np

    for r in (-3.0, -0.8, -0.01, 0.2, 0.8):
        for s in (0.05, 0.3, 2.0):
            for k in (0.01, 1.0, 4.0):
                d0 = 1 / k
                alpha = k * (1 - r)
                beta = k * r * s / 2
                q = r / s
                actual_ab = alpha / beta
                input_ab = actual_ab if q > 0 else -actual_ab
                branch_ab, recovered_r, recovered_s = app._signed_rd_parameters(input_ab, [q])
                np.testing.assert_allclose(
                    [branch_ab[0], recovered_r[0], recovered_s[0]], [actual_ab, r, s], rtol=1e-12
                )
                direct_r = (np.sqrt(q * q + 2 * q * actual_ab) - q) / actual_ab
                np.testing.assert_allclose(recovered_r[0], direct_r, rtol=1e-12)
                np.testing.assert_allclose(recovered_s[0], direct_r / q, rtol=1e-12)
                np.testing.assert_allclose((1 - alpha * d0) ** 2 / (2 * q * d0), beta, rtol=1e-12)
                assert d0 > 0 and alpha > 0 and recovered_s[0] > 0
                if q < 0:
                    assert branch_ab[0] < 0 and recovered_r[0] < 0 and beta < 0
                else:
                    assert branch_ab[0] > 0 and 0 < recovered_r[0] < 1 and beta > 0
                doses = np.array([0.01, 2.0, 8.0])
                hazard = k * (doses + q * np.expm1(-s * doses))
                np.testing.assert_allclose(
                    app.fraction_bed(input_ab, [q], doses)[0], hazard / alpha, rtol=1e-12
                )
                expected_eqd2 = 10 * hazard / hazard[1]
                np.testing.assert_allclose(
                    app.EQD2_FN(input_ab, q, doses, 5), expected_eqd2, rtol=1e-12
                )
    _, rates = app.rd_parameters(10, [-2, 2])
    assert rates[0] > rates[1] > 0


def check_reference_prescriptions(app, folder):
    """Persist overrides and resolve automatic references outside the fitted subset."""
    import sqlite3

    import numpy as np

    rows = app.validate_schedules(
        [("Conventional", 78, 39), ("Other conventional", 60, 30), ("SBRT", 40, 5)]
    )
    store = app.PrescriptionStore(folder / "references.sqlite3")
    key = store.save_set("References", 1.5, rows)
    record = store.get_set(key)
    assert record["reference_prescription"] is None
    assert app.reference_schedule(record) == rows[0]
    state = app.PrescriptionsSelection()
    state.sync([record])
    state.set_included(record, [0], False)
    configured = state.configured_set(record)
    fitted = app.analyze_selected([configured], 0.01, 10, 0.1)["sets"][0]
    detail = app.build_analysis(fitted)
    assert detail["reference"] == 78 and detail["reference_prescription"] == rows[0]
    assert detail["models"]["RD"]["N"] == 2

    store.save_set("References", 1.5, rows, set_id=key, reference_prescription=rows[2])
    reopened = app.PrescriptionStore(store.path)
    record = reopened.get_set(key)
    assert record["reference_prescription"] == rows[2]
    state.sync([record])
    state.set_included(record, [0, 1], True)
    state.set_included(record, [2], False)
    for start, stop in ((0.01, 10), (-10, -0.01), (0, 0)):
        fitted = app.analyze_selected([state.configured_set(record)], start, stop, 0.1)["sets"][0]
        detail = app.build_analysis(fitted)
        expected = app.EQD2_FN(1.5, detail["D_q"], 8, 5)
        np.testing.assert_allclose(detail["reference"], expected, rtol=1e-13)
        assert detail["reference_prescription"] == rows[2]
        assert len(detail["prescriptions"]) == 2
    csv_path = folder / "reference-set.csv"
    app.export_prescriptions_set(record, csv_path)
    imported = app.read_prescriptions_set_csv(csv_path)
    assert imported["reference_prescription"] == rows[2]
    assert imported["prescriptions"] == record["prescriptions"]
    with csv_path.open(encoding="utf-8-sig") as stream:
        csv_rows = list(csv.DictReader(stream))
    csv_rows[0]["is_reference"] = "1"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0])
        writer.writeheader()
        writer.writerows(csv_rows)
    try:
        app.read_prescriptions_set_csv(csv_path)
    except ValueError:
        pass
    else:
        raise AssertionError("CSV accepted two reference prescriptions")

    edited = [*rows[:2], app.Prescription("Edited SBRT", 38, 4)]
    store.save_set("References", 1.5, edited, set_id=key, reference_prescription=edited[2])
    assert store.get_set(key)["reference_prescription"] == edited[2]
    store.save_set("References", 1.5, edited, set_id=key)
    assert app.reference_schedule(store.get_set(key)) == rows[0]
    try:
        store.save_set(
            "References", 1.5, rows, set_id=key, reference_prescription=("Missing", 20, 10)
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a reference outside the saved prescriptions")
    assert store.get_set(key)["prescriptions"] == edited
    no_reference = {"prescriptions": [("A", 60, 20), ("B", 40, 5)]}
    assert app.reference_schedule(no_reference) is None
    fitted = app.analyze(1.5, 0.01, 10, 0.1, no_reference["prescriptions"])
    assert app.build_analysis({"result": fitted})["reference"] is None

    # Opening an older database must add the flag without changing saved data.
    old_path = folder / "legacy-references.sqlite3"
    with sqlite3.connect(old_path) as con:
        con.executescript("""
            CREATE TABLE tumors(id INTEGER PRIMARY KEY, name TEXT, alpha_beta REAL);
            CREATE TABLE prescriptions(id INTEGER PRIMARY KEY, tumor_id INTEGER,
                name TEXT, total_gy REAL, fractions INTEGER, position INTEGER);
            INSERT INTO tumors VALUES(1, 'Legacy', 1.5);
            INSERT INTO prescriptions VALUES(11, 1, 'Conventional', 78, 39, 0);
            INSERT INTO prescriptions VALUES(12, 1, 'SBRT', 40, 5, 1);
        """)
    migrated = app.PrescriptionStore(old_path)
    assert app.reference_schedule(migrated.get_set(1)) == rows[0]
    migrated = app.PrescriptionStore(old_path)
    with migrated._connection() as con:
        assert [r[0] for r in con.execute("SELECT id FROM prescriptions ORDER BY id")] == [11, 12]


def check_prostate_preset_upgrade(app, folder):
    previous_name = "Prostate — 8 prescriptions"
    previous_rows = [
        ("Shared conventional reference", 78.0, 39),
        ("RTOG 0126 IMRT", 79.2, 44),
        ("RTOG 0415 hypofractionated", 70.0, 28),
        ("PROFIT hypofractionated", 60.0, 20),
        ("PACE-B control", 62.0, 20),
        ("Mantz SBRT", 40.0, 5),
        ("HYPO-RT-PC ultrahypofractionated", 42.7, 7),
        ("Fuller SBRT", 38.0, 4),
    ]
    previous_defaults = {previous_name: {"prescriptions": previous_rows, "alpha_beta": 1.5}}
    path = folder / "upgrade-prostate.sqlite3"
    previous = app.PrescriptionStore(path, previous_defaults)
    set_id = previous.find_set(previous_name)["id"]
    previous.save_set(
        previous_name, 1.8, previous_rows, set_id=set_id, reference_prescription=previous_rows[-1]
    )
    current = app.PrescriptionStore(path, app.DEFAULT_SETS)
    assert current.get_set(set_id) == {
        "id": set_id,
        "name": app.PROSTATE_SET_NAME,
        "prescriptions": app.PROSTATE_SET["prescriptions"],
        "alpha_beta": 1.8,
        "reference_prescription": app.PROSTATE_SET["prescriptions"][-1],
    }
    assert len(app.PrescriptionStore(path, app.DEFAULT_SETS).list_sets()) == 1

    path = folder / "upgrade-customized-prostate.sqlite3"
    previous = app.PrescriptionStore(path, previous_defaults)
    set_id = previous.find_set(previous_name)["id"]
    previous.save_set(previous_name, 1.5, previous_rows[:-1], set_id=set_id)
    current = app.PrescriptionStore(path, app.DEFAULT_SETS)
    assert current.get_set(set_id) == previous.get_set(set_id)
    assert current.find_set(app.PROSTATE_SET_NAME)["prescriptions"] == app.PROSTATE_SET["prescriptions"]
    assert len(app.PrescriptionStore(path, app.DEFAULT_SETS).list_sets()) == 2

    path = folder / "upgrade-deleted-prostate.sqlite3"
    previous = app.PrescriptionStore(path, previous_defaults)
    previous.delete_set(previous.find_set(previous_name)["id"])
    assert app.PrescriptionStore(path, app.DEFAULT_SETS).list_sets() == []


def check_prescription_model(app, folder):
    """Outcomes belong to individual rows through edits, reordering, and analysis."""
    from dataclasses import replace

    rows = [app.Prescription("A", "78", "39", "0%"),
            app.Prescription("B", 38, 4, 100), app.Prescription("C", 60, 20)]
    assert rows[0].total_gy == 78.0 and rows[0].fractions == 39
    assert rows[0].dose_per_fraction_gy == 2 and rows[0].local_control_pct == 0
    assert rows[2].local_control_pct is None
    for values in (("", 78, 39), ("A", 0, 39), ("A", 78, 1.5),
                   ("A", 78, 39, -1), ("A", 78, 39, 101), ("A", 78, 39, "NaN")):
        try:
            app.Prescription(*values)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid prescription state was accepted")
    assert app.validate_schedules([("A", 78, 39, 0), ("B", 38, 4, 100)]) == rows[:2]
    assert app.validate_schedules([("A", 78, 39), ("B", 38, 4)])[0].local_control_pct is None
    store = app.PrescriptionStore(folder / "prescription-model.sqlite3")
    key = store.save_set("Model", 1.5, rows, reference_prescription=rows[0])
    record = store.get_set(key)
    assert "local_control_pct" not in record
    assert record["prescriptions"] == rows
    selection = app.PrescriptionsSelection()
    selection.sync([record])
    selection.set_included(record, [0], False)
    edited = [replace(rows[0], local_control_pct=12.5),
              replace(rows[2], name="Renamed C"), replace(rows[1], name="Renamed B")]
    store.save_set("Model", 1.5, edited, set_id=key, reference_prescription=rows[0])
    record = store.get_set(key)
    selection.sync([record])
    assert not selection.is_included(record, 0), "Outcome edits changed a row's selection"
    assert record["reference_prescription"] == edited[0]
    assert [p.local_control_pct for p in record["prescriptions"]] == [12.5, None, 100]
    subset = selection.configured_set(record)
    assert [p.local_control_pct for p in subset["prescriptions"]] == [None, 100]
    fit = app.analyze_selected([subset], 0.01, 10, 0.1)["sets"][0]
    assert "local_control_pct" not in fit["result"]
    observations = app.build_analysis(fit)["clinical"]["observations"]
    assert len(observations) == 1 and observations[0]["prescription"] == "Renamed B"
    path = app.export_prescriptions_set(record, folder / "model.csv")
    assert app.read_prescriptions_set_csv(path)["prescriptions"] == edited
    # Clinical data must not influence the physical-dose calibration.
    with_outcomes = app.analyze(1.5, 0.01, 10, 0.1, edited)
    without_outcomes = app.analyze(1.5, 0.01, 10, 0.1,
                                   [replace(p, local_control_pct=None) for p in edited])
    import numpy as np
    np.testing.assert_array_equal(with_outcomes["eqd2"], without_outcomes["eqd2"])
    assert with_outcomes["q"][with_outcomes["idx"]] == without_outcomes["q"][without_outcomes["idx"]]
    app.export(fit["result"], folder / "model-export")
    with (folder / "model-export" / "OptimizedPrescriptionEQD2.csv").open(encoding="utf-8-sig") as fp:
        exported = list(csv.DictReader(fp))
    assert exported[-1]["local_control_pct"] == "100.0"


def check_prescription_plot_labels(app, detail):
    """Labels remain inside the drawing area at screen and export sizes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    endpoints = [app.Prescription("Zero", 52, 26, 0),
                 app.Prescription("Full", 60, 30, 100)]
    endpoint_detail = app.build_analysis({"name": "Endpoints", "result":
        app.analyze(1.5, .01, 10, .1, endpoints)})
    expected = {f"{p['D_Gy']:g}/{p['n']}" for p in detail["prescriptions"]}
    for size, dpi in (((8, 7.2), 100), ((6, 4.5), 144)):
        for kind in ("dispersion", "clinical", "endpoints"):
            fig = Figure(figsize=size, dpi=dpi)
            FigureCanvasAgg(fig)
            if kind == "dispersion":
                app.draw_dispersion_plot(fig, detail)
            else:
                clinical = (detail if kind == "clinical" else endpoint_detail)["clinical"]
                app.draw_clinical_plot(fig, clinical, show_summary=False)
            fig.canvas.draw()
            ax = fig.axes[0]
            bounds = ax.get_window_extent()
            labels = [text for text in ax.texts if text.get_gid() == "prescription-label"]
            assert labels
            if kind == "dispersion":
                assert {label.get_text() for label in labels} == expected
            else:
                assert len(labels) == len(clinical["observations"])
                legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
                assert bounds.contains(legend.x0, legend.y0)
                assert bounds.contains(legend.x1, legend.y1)
                lowest_marker = min(ax.transData.transform(clinical["points"])[:, 1])
                assert legend.y1 + 4 * fig.dpi / 72 < lowest_marker
                assert min(ax.get_yticks()) >= 0
            for label in labels:
                box = label.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
                assert bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1), (
                    kind, label.get_text(), bounds.bounds, box.bounds
                )
                assert label.get_rotation() == 0 and label.get_clip_on()
            fig.clear()
    for show_lq in (True, False):
        fig = Figure()
        app.draw_dispersion_plot(fig, detail, show_lq=show_lq, show_labels=False)
        assert not any(t.get_gid() == "prescription-label" for t in fig.axes[0].texts)
        app.draw_clinical_plot(fig, detail["clinical"], show_labels=False)
        assert not any(t.get_gid() == "prescription-label" for t in fig.axes[0].texts)
    fig = Figure()
    app.draw_dispersion_plot(fig, detail, show_lq=False)
    assert len([t for t in fig.axes[0].texts if t.get_gid() == "prescription-label"]) == len(expected)


def check_plot_presentation(app, detail):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    factory = {"format": "PDF", "ppi": 600, "width_in": 7, "height_in": 5.3,
               "tight_crop": False, "show_title": False, "font_family": "Computer Modern",
               "title_font": 11, "axis_font": 10, "tick_font": 8.5, "legend_font": 8.5,
               "summary_font": 8.5, "bold_title": True, "bold_axis_labels": False,
               "show_grid": True, "show_legend": True, "legend_location": "lower right",
               "stats_location": "upper left"}
    for kind in app.PLOT_NAMES:
        defaults = app.plot_output_defaults(kind)
        assert {key: defaults[key] for key in factory} == factory
        assert defaults["show_summary"] == (kind != "clinical")

    full = detail["source_result"]
    boundary = app.analyze(1.5, 0, 1, 0.05, full["schedules"])
    curves = [{"name": "Full set", "result": full}, {"name": "Boundary case", "result": boundary}]
    fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    app.draw_range_plot(ax, {
        "sets": curves, "method": "sse", "plot_settings": {"show_title": True},
    })
    fig.canvas.draw()
    legend = ax.get_legend()
    entries = [text.get_text() for text in legend.get_texts()]
    assert entries == [curve["name"] for curve in curves] + ["Minimum", "Profile bounds"]
    assert len(ax.texts) == 1 and ax.texts[0].get_bbox_patch().get_edgecolor()[-1] == 0
    summaries = ax.texts[0].get_text().split("\n\n")
    assert sum(line.get_marker() == "o" for line in ax.lines) == len(curves)
    assert ax.title.get_fontweight() == "bold" and ax.xaxis.label.get_fontweight() == "normal"
    assert ax.title.get_fontfamily()[0] == "cmb10"
    assert ax.xaxis.label.get_fontfamily()[0] == "cmr10"
    assert ax.xaxis.label.get_math_fontfamily() == "cm"
    for curve, statistics in zip(curves, summaries, strict=True):
        result = curve["result"]
        minimum = result["idx"]
        lines = statistics.splitlines()
        assert lines[0] == f"{curve['name']}:"
        assert lines[1] == rf"$\alpha/\beta$: {result['signed_ab']:g} Gy"
        assert lines[2] == f"$D_q$: {result['q'][minimum]:.4f} Gy"
        assert lines[3] == f"Min. SSE: {result['sse'][minimum]:.3f} Gy$^2$"
        assert lines[4].startswith(f"Profile bounds ({result['bound_pct']:g}%): ")

    app.draw_range_plot(ax, {
        "sets": curves, "method": "sse", "plot_settings": {"show_legend": False},
    })
    assert ax.get_legend() is None and len(ax.texts) == 1
    original_limits = ax.get_ylim()
    for location in app.PLOT_POSITION_CHOICES:
        app.draw_range_plot(ax, {
            "sets": curves, "method": "sse",
            "plot_settings": {"legend_location": location, "stats_location": "best", "legend_font": 17},
        })
        fig.canvas.draw()
        legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
        bounds = ax.get_window_extent()
        assert bounds.contains(legend.x0, legend.y0) and bounds.contains(legend.x1, legend.y1)
        assert ax.get_ylim() == original_limits
        assert not ax.texts[0].get_window_extent(fig.canvas.get_renderer()).overlaps(legend)
        for dataset in curves:
            result = dataset["result"]
            idx = result["idx"]
            position = ax.transData.transform((result["q"][idx], result["sse"][idx]))
            gap = 6 * fig.dpi / 72
            assert not legend.padded(gap).contains(*position)
    app.draw_range_plot(ax, {
        "sets": curves, "method": "sse",
        "plot_settings": {"show_curves": False, "show_bounds": False, "show_summary": False},
    })
    assert not ax.patches
    assert all(line.get_marker() == "o" for line in ax.lines if line.get_visible())
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [curve["name"] for curve in curves]
    for index, location in enumerate(app.PLOT_POSITIONS):
        app.draw_range_plot(ax, {
            "sets": curves[:1], "method": "sse",
            "plot_settings": {"show_minimum": False, "show_legend": False, "stats_location": location},
        })
        x, y = ax.texts[0].get_position()
        assert x == (0.025, 0.5, 0.975)[index % 3]
        assert y == (0.975, 0.5, 0.025)[index // 3]

    for kind, data, draw, display in (
        ("dispersion", detail, app.draw_dispersion_plot, {"show_lq": True, "show_ci": True}),
        ("clinical", detail["clinical"], app.draw_clinical_plot,
         {"show_logistic": True, "show_summary": False}),
    ):
        defaults = app.plot_output_defaults(kind, data, dict(display, show_labels=True))
        style = app._plot_output_style(
            dict(defaults, bold_title=False, bold_axis_labels=True, point_label_font="11.5"), defaults
        )
        draw(fig, data, style=style, **display)
        ax = fig.axes[0]
        labels = [text for text in ax.texts if text.get_gid() == "prescription-label"]
        assert labels and all(text.get_fontsize() == 11.5 for text in labels)
        assert fig.texts[0].get_fontweight() == "normal"
        assert not fig.texts[0].get_visible()
        assert ax.xaxis.label.get_fontweight() == ax.yaxis.label.get_fontweight() == "bold"
        assert ax.xaxis.label.get_fontfamily()[0] == "cmb10"
        assert ax.get_xticklabels()[0].get_fontfamily()[0] == "cmr10"
        assert ax.get_legend().get_texts()[0].get_fontfamily()[0] == "cmr10"
        assert "subtitle" not in defaults and not ax.get_title()
        if kind == "dispersion":
            stats = [text.get_text() for text in ax.texts if text.get_gid() != "prescription-label"]
            assert len(stats) == 1
            lines = stats[0].splitlines()
            assert len(lines) == 8
            for offset, model in ((0, "RD"), (4, "LQ")):
                data_stats = detail["models"][model]
                assert lines[offset] == f"{model} mean: {data_stats['mean']:.2f} Gy"
                assert lines[offset + 1] == f"{model} SD: {data_stats['SD']:.2f} Gy"
                assert lines[offset + 2] == (
                    f"{model} 95% CI: {data_stats['CI95_lower']:.2f}–{data_stats['CI95_upper']:.2f} Gy"
                )
                assert rf"\mathrm{{{model}}}" in lines[offset + 3] and " fit: " in lines[offset + 3]
        else:
            # A compact export can show the logistic curve, summary, and a large legend font.
            fig.set_size_inches(3, 2.5)
            display = {"show_logistic": True, "show_summary": True, "show_labels": False}
            draw(fig, data, style=dict(style, legend_font=25), **display)
            fig.canvas.draw()
            ax = fig.axes[0]
            assert len(ax.texts) == 1 and "Mean LTC" in ax.texts[0].get_text()
            bounds = ax.get_window_extent()
            renderer = fig.canvas.get_renderer()
            legend = ax.get_legend().get_window_extent(renderer)
            stats = ax.texts[0].get_window_extent(renderer)
            assert bounds.contains(legend.x0, legend.y0) and bounds.contains(legend.x1, legend.y1)
            assert bounds.contains(stats.x0, stats.y0) and bounds.contains(stats.x1, stats.y1)
            assert not stats.overlaps(legend)
            assert legend.y1 < min(ax.transData.transform(data["points"])[:, 1])
            lower_with_legend = ax.get_ylim()[0]
            draw(fig, data, style=dict(style, show_legend=False), **display)
            assert fig.axes[0].get_legend() is None
            assert fig.axes[0].get_ylim()[0] > lower_with_legend
        fig.set_size_inches(6, 4.5)
        for position in app.PLOT_POSITION_CHOICES:
            draw(fig, data, style=dict(style, legend_location=position, show_summary=False),
                 **{**display, "show_summary": False, "show_labels": False})
            fig.canvas.draw()
            ax = fig.axes[0]
            renderer = fig.canvas.get_renderer()
            legend = ax.get_legend().get_window_extent(renderer)
            bounds = ax.get_window_extent()
            assert bounds.contains(legend.x0, legend.y0) and bounds.contains(legend.x1, legend.y1)
            for markers in ax.collections:
                points = ax.transData.transform(markers.get_offsets())
                assert not any(legend.padded(4 * fig.dpi / 72).contains(*point) for point in points), (
                    kind, position
                )
            if kind == "clinical":
                assert all(0 <= tick <= 100 for tick in ax.get_yticks() if ax.get_ylim()[0] <= tick <= ax.get_ylim()[1])
                curve = next(line for line in ax.lines if line.get_label() == "Logistic regression fit")
                assert tuple(curve.get_xdata()[[0, -1]]) == ax.get_xlim()
        if kind == "dispersion":
            draw(fig, data, style=dict(style, legend_location="lower center", stats_location="upper left",
                                       line_style="-.", line_width=1.25, grid_style="--",
                                       grid_alpha=0.5, curve_color="navy", minimum_size=7), show_labels=False)
            fig.canvas.draw()
            ax = fig.axes[0]
            assert len(ax.texts) == 1 and ax.texts[0].get_ha() == "left" and ax.texts[0].get_va() == "top"
            assert all(line.get_linestyle() == "-." and line.get_linewidth() == 1.25 for line in ax.lines)
            assert ax.get_xgridlines()[0].get_linestyle() == "--" and ax.get_xgridlines()[0].get_alpha() == 0.5
            assert ax.collections[0].get_sizes()[0] == 49


def check_dispersion_overlays(app, detail):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    expected = {
        "show_rd_trend": "RD linear fit",
        "show_lq_trend": "LQ linear fit",
        "show_reference": "Reference EQD2",
        "show_rd_mean": "RD mean",
        "show_lq_mean": "LQ mean",
        "show_sd_band": r"RD mean $\pm$ SD",
    }
    fig = Figure()
    for option, removed in expected.items():
        ax = app.draw_dispersion_plot(fig, detail, reference=350, show_labels=False, **{option: False})
        legend = {text.get_text() for text in ax.get_legend().get_texts()}
        assert legend == (set(expected.values()) - {removed}) | {"RD EQD2", "LQ EQD2"}
        assert (ax.get_ylim()[1] >= 350) == (option != "show_reference")
        assert ("Reference EQD2: 350.00 Gy" in ax.texts[0].get_text()) == (option != "show_reference")
        assert all(rf"\mathrm{{{model}}}" in ax.texts[0].get_text() for model in ("RD", "LQ"))
    ax = app.draw_dispersion_plot(fig, detail, show_trend_equations=False)
    assert len(ax.lines) == 4 and all("\\mathrm{EQD2}" not in text.get_text() for text in ax.texts)
    for show_lq, labels in ((False, ["RD"]), (True, ["RD", "LQ"])):
        ax = app.draw_dispersion_plot(fig, detail, show_lq=show_lq, show_ci=False,
                                      show_labels=False, show_trend_equations=False,
                                      show_rd_mean=False, show_lq_mean=False)
        assert ax.texts[0].get_text().splitlines() == [
            f"{model} SD: {detail['models'][model]['SD']:.2f} Gy" for model in labels
        ]

    scaled = [app.Prescription(row.name, row.total_gy / 10, row.fractions)
              for row in app.PROSTATE_SET["prescriptions"]]
    result = app.analyze(1.5, .01, 10, .1, scaled)
    low_dose_detail = app.build_analysis({"name": "Low-dose schedules", "result": result})
    fig = Figure(figsize=(6, 4.5), dpi=144)
    FigureCanvasAgg(fig)
    ax = app.draw_dispersion_plot(fig, low_dose_detail, reference=80)
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    bounds = ax.get_window_extent()
    assert bounds.contains(legend.x0, legend.y0) and bounds.contains(legend.x1, legend.y1)
    for marker_set in ax.collections:
        positions = ax.transData.transform(marker_set.get_offsets())
        assert legend.y1 + 6 * fig.dpi / 72 < min(positions[:, 1])
    assert ax.get_ylim()[0] < 0
    assert min(ax.get_yticks()) >= 0

    clinical = detail["clinical"]
    for option, removed in zip(
        app.CLINICAL_OVERLAYS, ("Mean local tumor control", "Linear regression", "Prescription cluster"), strict=True
    ):
        app.draw_clinical_plot(fig, clinical, show_logistic=True, **{option: False})
        ax = fig.axes[0]
        labels = [entry.get_text() for entry in ax.get_legend().get_texts()]
        assert len(labels) == 4 and not any(entry.startswith(removed) for entry in labels)
        assert len(ax.collections) == 1


def check_prescription_simulation(app):
    import numpy as np

    rows = [("A", 60, 20), ("B", 62, 20), ("C", 70, 28), ("D", 70, 4)]
    total, seed = 18, 45
    assert app.DEFAULT_SIMULATION_SETS == 1_000_000
    assert app.DEFAULT_SIMULATION_SEED == 0
    for objective, bounds in (("sse", (-7, 7)), ("sse", (0, 7)), ("range", (-7, 0))):
        start, stop = bounds
        fit = app.analyze(1.5, start, stop, .25, rows, method=objective)
        detail = app.build_analysis({"name": "Multiple fraction counts", "result": fit})
        ranked = app.run_prescription_simulation(detail, total, seed=seed)
        assert app.run_prescription_simulation(detail, total, seed=seed) == ranked
        full = app.run_prescription_simulation(detail, total, seed=seed, full_distribution=True)
        generate, bounds = app._random_prescription_generator(fit["schedules"], seed)
        standalone = app.run_monte_carlo(len(rows), ranked["observed_SD_Gy"], 1.5,
                                         start, stop, .25, objective, total, seed=seed, bounds=bounds)
        assert standalone == ranked
        rng = np.random.default_rng(seed)
        assert bounds == {"min_total_dose_Gy": 60, "max_total_dose_Gy": 70,
                          "min_fraction_count": 4, "max_fraction_count": 28}
        direct_sds = []
        for _ in range(total - 1):
            doses, counts = generate()
            np.testing.assert_array_equal(doses, rng.uniform(60, 70, size=len(rows)))
            np.testing.assert_array_equal(counts, rng.integers(4, 28, size=len(rows), endpoint=True))
            generated = [(str(i), D, n) for i, (D, n) in enumerate(zip(doses, counts, strict=True))]
            refit = app.analyze(1.5, start, stop, .25, generated, method=objective)
            direct_sds.append(float(refit["sample_sd"][refit["idx"]]))

        hits = int(np.count_nonzero(np.array(direct_sds) <= full["observed_SD_Gy"] + 1e-12))
        for result in (ranked, full):
            assert result["generated_sets"] == total - 1
            assert result["total_sets"] == total
            assert result["prescriptions_per_set"] == len(rows)
            assert result["qualifying_sets"] == hits + 1
            assert result["qualifying_generated_sets"] == hits
            assert result["p_value"] == (hits + 1) / total
        assert full["simulated_SDs_Gy"] == direct_sds
        assert full["minimum_simulated_SD_Gy"] == min(direct_sds)
        assert full["median_simulated_SD_Gy"] == np.median(direct_sds)
        assert ranked["simulated_SDs_Gy"] is None

    for rows in ([("A", 40, 4), ("B", 40, 5)], [("A", 40, 20), ("B", 60, 30)],
                 [("A", 40, 20), ("B", 40, 20)]):
        fixed = app.analyze(1.5, 0, 5, .25, rows)
        generated = app.run_prescription_simulation({"source_result": fixed}, 5, full_distribution=True)
        assert generated["generated_sets"] == 4
        assert np.all(np.isfinite(generated["simulated_SDs_Gy"]))

    def cancel(fraction, _message):
        if fraction > 0:
            raise app.CalculationCancelled()

    try:
        app.run_prescription_simulation(detail, total, progress=cancel)
    except app.CalculationCancelled:
        pass
    else:
        raise AssertionError("Random prescription simulation ignored cancellation")


def check_complete_report(app, folder):
    from math import isclose
    from unittest.mock import patch

    from docx import Document

    rows = [("Reference", 78, 39, 0), ("Conventional", 79.2, 44),
            ("Hypofractionated", 70, 28, 99.4), ("SBRT", 38, 4)]
    result = app.analyze(1.5, -5, 9, .1, rows)
    detail = app.build_analysis({"name": "Report & example", "result": result})
    simulation = app.run_prescription_simulation(detail, 61, full_distribution=True)
    with patch.object(app, "run_prescription_simulation", return_value=simulation) as run:
        word = app.export_complete_report(detail, folder / "report.docx", "Word")
        assert run.call_count == 1
    document = Document(word)
    text = "\n".join(p.text for p in document.paragraphs)
    assert "Observed local tumor control was available for 2 of the 4 selected prescriptions" in text
    simulation_line = (f"{simulation['qualifying_generated_sets']:,} of {simulation['generated_sets']:,} "
                       "generated sets had a sample SD at or below the observed SD")
    probability_line = (f"B = {simulation['qualifying_sets']:,} among "
                        f"M = {simulation['total_sets']:,} sets, "
                        f"yielding p = {app._prescription_p_text(simulation)}.")
    assert simulation_line in text and probability_line in text
    completed_detail = dict(detail, simulation=simulation)
    assert "Clinical Evaluation" in text and "Logistic regression fit" not in text
    assert len(document.tables) == 5 and len(document.inline_shapes) == 3
    assert [cell.text for cell in document.tables[0].rows[0].cells[:4]] == [
        "Prescription", "D (Gy)", "n", "d (Gy)"
    ]
    loo_table = document.tables[2]
    assert loo_table.cell(0, 2).text == "Retained mean EQD2 (Gy)"
    assert loo_table.cell(3, 0).text == "Hypofractionated (70, 28)"
    robustness = app.run_robustness(dict(detail))
    recalibration = robustness["leave_one_out"][2]
    assert f"RMSE of {robustness['held_out_RMSE_Gy']:.2f} Gy" in text
    assert "held-out EQD2 values were within two sample SDs" in text
    assert len(document.tables[4].rows) == 4
    assert document.tables[4].cell(1, 3).text == "0.0"
    assert document.tables[4].cell(1, 1).text == "(78, 39)"
    assert document.tables[0].cell(1, 1).text == "78"
    values = app.evaluate(1.5, [recalibration["D_q_Gy"]], result["schedules"])[0]
    retained_mean = (values[0] + values[1] + values[3]) / 3
    assert isclose(recalibration["mean_EQD2_Gy"], retained_mean)
    assert isclose(recalibration["held_out_deviation_Gy"], values[2] - retained_mean)
    assert loo_table.cell(3, 2).text == f"{retained_mean:.2f}"
    assert loo_table.cell(3, 3).text == f"{recalibration['sample_SD_Gy']:.2f}"
    assert "gradients from the lower bound" in text and "mean BED" in text
    assert document.tables[3].cell(0, 2).text == "Dq shift (%)"
    manual = app.run_monte_carlo(4, 3.0, 1.5, 0, 5, .5, samples=6, full_distribution=True)
    assert {k: manual[k] for k in app.SIMULATION_BOUND_KEYS} == app.DEFAULT_SIMULATION_BOUNDS
    app.export_simulation_csv(folder / "simulation.csv", manual)
    data = (folder / "simulation.csv").read_text(encoding="utf-8-sig").splitlines()
    assert "p_value" in data[0] and len(data) == 9
    pdf = app.export_complete_report(completed_detail, folder / "report.pdf", "PDF", [1, 2])
    assert pdf.read_bytes().startswith(b"%PDF") and pdf.stat().st_size > 10000
    tex = app.export_complete_report(completed_detail, folder, "LaTeX")
    content = tex.read_text(encoding="utf-8")
    assert r"Report \& example" in content and r"\subsection{Clinical Evaluation}" in content
    assert probability_line in content and r"\begin{equation}\label{eq_results_EQD2_trend}" in content
    assert f"Hypofractionated (70, 28) & {recalibration['D_q_Gy']:.4f} & {retained_mean:.2f} &" in content
    figures = {"RDEQD2SumOfSquaredDeviationsMinimizationProfile.pdf",
               "RDAndLQEQD2VersusDosePerFraction.pdf", "ObservedLocalTumorControlVersusRDEQD2.pdf"}
    assert {p.name for p in tex.parent.iterdir()} == figures | {"CompleteResultsReport.tex"}
    assert all((tex.parent / name).read_bytes().startswith(b"%PDF") and name in content for name in figures)
    assert detail["robustness"] is None
    assert detail["simulation"] is None
    with patch.object(app, "run_prescription_simulation", wraps=app.run_prescription_simulation) as run:
        updated = app.export_complete_report(
            completed_detail, folder / "updated-simulation.docx", "Word", samples=17, seed=45,
        )
        run.assert_called_once()
    updated_text = "\n".join(p.text for p in Document(updated).paragraphs)
    assert "M = 17 sets" in updated_text and "random seed 45" in updated_text
    [data] = app.export_analysis_tables(completed_detail, folder, "json")
    tables = json.loads(data.read_text(encoding="utf-8"))["tables"]
    assert tables["random_prescription_simulation"][0]["total_sets"] == 61
    assert "simulated_SDs_Gy" not in tables["random_prescription_simulation"][0]
    assert [row["SD_Gy"] for row in tables["simulated_prescription_sd"]] == simulation["simulated_SDs_Gy"]
    assert len(tables["clinical_observations"]) == 2

    small = app.analyze(2.0, 0, 8, .1, [("A", 20, 10), ("B", 22, 11)])
    small_detail = app.build_analysis({"name": "No recorded outcomes", "result": small})
    small_detail["simulation"] = app.run_prescription_simulation(small_detail, 10)
    app.run_robustness(small_detail)
    blocks = app._results_report_blocks(small_detail, {"dispersion": "dispersion.pdf", "profile": "profile.pdf"})
    assert small_detail["clinical"] is None
    assert small_detail["robustness"]["held_out_RMSE_Gy"] is None
    assert not any(block[0] == "equation" for block in blocks)
    assert len([block for block in blocks if block[0] == "table"]) == 3
    assert len([block for block in blocks if block[0] == "figure"]) == 2


def check_clinical_evaluation(app, folder):
    from dataclasses import replace
    from unittest.mock import patch

    import numpy as np
    from matplotlib.figure import Figure

    old_rows = [replace(p, local_control_pct=None) for p in app.PROSTATE_SET["prescriptions"]]
    old_defaults = {app.PROSTATE_SET_NAME: {"alpha_beta": 1.5, "prescriptions": old_rows}}
    path = folder / "clinical-default-upgrade.sqlite3"
    previous = app.PrescriptionStore(path, old_defaults)
    record = previous.find_set(app.PROSTATE_SET_NAME)
    changed = [*old_rows[:-1], replace(old_rows[-1], local_control_pct=98.5)]
    previous.save_set(record["name"], 1.8, changed, set_id=record["id"],
                      reference_prescription=changed[-1])
    current = app.PrescriptionStore(path, app.DEFAULT_SETS)
    record = current.find_set(app.PROSTATE_SET_NAME)
    assert record["prescriptions"] == [*app.PROSTATE_SET["prescriptions"][:-1],
                                      replace(app.PROSTATE_SET["prescriptions"][-1], local_control_pct=98.5)]
    assert record["alpha_beta"] == 1.8
    assert record["reference_prescription"] == record["prescriptions"][-1]
    current.save_set(record["name"], 1.8, old_rows, set_id=record["id"])
    assert all(p.local_control_pct is None for p in
               app.PrescriptionStore(path, app.DEFAULT_SETS).get_set(record["id"])["prescriptions"])
    path = folder / "clinical-customized-default.sqlite3"
    previous = app.PrescriptionStore(path, old_defaults)
    record = previous.find_set(app.PROSTATE_SET_NAME)
    previous.save_set(record["name"], 1.5, old_rows[:-1], set_id=record["id"])
    assert all(p.local_control_pct is None for p in
               app.PrescriptionStore(path, app.DEFAULT_SETS).get_set(record["id"])["prescriptions"])

    extended_rates = {(78.0, 39): 91.6, (79.2, 44): 96.0, (73.8, 41): 95.3,
                      (70.0, 28): 99.4, (40.0, 5): 96.4, (38.0, 4): 99.0}
    previous_rates = extended_rates | {(79.2, 44): 97.0, (60.0, 20): 100 * 113 / 130, (40.0, 5): None}
    previous_rows = [
        replace(p, local_control_pct=previous_rates.get((p.total_gy, p.fractions)))
        for p in app.PROSTATE_SET["prescriptions"]
    ]
    path = folder / "clinical-saved-preset.sqlite3"
    previous = app.PrescriptionStore(path, {
        app.PROSTATE_SET_NAME: {"alpha_beta": 1.5, "prescriptions": previous_rows},
    })
    with previous._connection() as con:
        con.execute("INSERT INTO metadata VALUES ('prostate_local_control_seeded', '1')")
    record = previous.find_set(app.PROSTATE_SET_NAME)
    edited = [*previous_rows[:-1], replace(previous_rows[-1], local_control_pct=98.5)]
    previous.save_set(record["name"], 1.8, edited, set_id=record["id"],
                      reference_prescription=edited[-1])
    saved = app.PrescriptionStore(path, app.DEFAULT_SETS).get_set(record["id"])
    assert saved["prescriptions"] == [*app.PROSTATE_SET["prescriptions"][:-1], edited[-1]]
    assert saved["alpha_beta"] == 1.8 and saved["reference_prescription"] == edited[-1]
    assert app.PrescriptionStore(path, app.DEFAULT_SETS).get_set(record["id"]) == saved

    path = folder / "clinical-extended-follow-up.sqlite3"
    extended_rows = [replace(p, local_control_pct=extended_rates.get((p.total_gy, p.fractions)))
                     for p in app.PROSTATE_SET["prescriptions"]]
    extended_rows[3] = replace(extended_rows[3], local_control_pct=None)
    previous = app.PrescriptionStore(path, {
        app.PROSTATE_SET_NAME: {"alpha_beta": 1.5, "prescriptions": extended_rows},
    })
    with previous._connection() as con:
        con.execute("INSERT INTO metadata VALUES ('prostate_local_control_seeded', '2')")
    expected = list(app.PROSTATE_SET["prescriptions"])
    expected[3] = replace(expected[3], local_control_pct=None)
    for _ in range(2):
        upgraded = app.PrescriptionStore(path, app.DEFAULT_SETS).find_set(app.PROSTATE_SET_NAME)
        assert upgraded["prescriptions"] == expected

    store = app.PrescriptionStore(folder / "clinical.sqlite3")
    grouped_rows = [app.Prescription(f"Example {i}", 2 * n, n, observed)
                    for i, (n, observed) in enumerate(((18, 38), (20, 79), (29, 74),
                                                       (30, 81), (31, 76), (32, 85)))]
    group_id = store.save_set("Grouped examples", 1.5, grouped_rows)
    record = store.get_set(group_id)
    fit = app.analyze_selected([record], 0.01, 50, 0.01)["sets"][0]
    detail = app.build_analysis(fit)
    clinical = detail["clinical"]
    np.testing.assert_allclose(clinical["mean"], [320 / 6, 433 / 6])
    assert 0 < clinical["linear"]["r_squared"] < 1
    assert len(clinical["observations"]) == 6
    cluster = clinical["cluster"]
    np.testing.assert_array_equal(np.sort(cluster["indices"]), [2, 3, 4, 5])
    np.testing.assert_allclose(cluster["maximum"] - cluster["minimum"], [6, 11])
    np.testing.assert_allclose([cluster["rd_span"], cluster["lq_span"], cluster["lq_rd_span_ratio"]],
                               [6, 6, 1])
    study_fit = app.analyze_selected(
        [app.PROSTATE_SET], app.DEFAULT_Q_START, app.DEFAULT_Q_END, app.DEFAULT_Q_STEP
    )["sets"][0]
    study_detail = app.build_analysis(study_fit)
    study = study_detail["clinical"]
    assert [row["local_control_pct"] for row in study["observations"]] == [
        98.3, 98.2, 98.8, 99.6, 92.0, 99.7, 98.7, 100.0,
    ]
    np.testing.assert_allclose(study["mean"], [74.96013621, 98.1625], atol=1e-5)
    np.testing.assert_allclose(study["linear"]["r_squared"], 0.15529124, atol=1e-6)
    np.testing.assert_array_equal(np.sort(study["cluster"]["indices"]), [0, 1, 3, 5, 7])
    np.testing.assert_allclose(study["cluster"]["minimum"], [75.55224, 98.2], atol=1e-5)
    np.testing.assert_allclose(study["cluster"]["maximum"], [78.0, 100.0], atol=1e-5)
    np.testing.assert_allclose([study["logistic"]["bed50_Gy"], study["logistic"]["gamma50"]],
                               [114.28303, 2.53689], atol=1e-4)
    for observed, expected in ((study, [7.59904948, 49.84571429, 6.559467]),
                               (study["cluster"], [2.44776042, 44.75428571, 18.28376885])):
        np.testing.assert_allclose([observed["rd_span"], observed["lq_span"], observed["lq_rd_span_ratio"]],
                                   expected, atol=1e-6)
    pair = dict(app.clinical_comparison(study, [3, 7]))
    assert pair["RD EQD2 span"] == "0.49 Gy" and "0.40 percentage points" in pair["LTC"]
    pair = dict(app.clinical_comparison(study, [1, 5]))
    assert pair["RD EQD2 span"] == "0.46 Gy" and "1.50 percentage points" in pair["LTC"]
    cluster_stats = dict(app.clinical_comparison(study, study["cluster"]["indices"]))
    assert cluster_stats["LQ/RD span ratio"] == "18.3×"
    assert app.clinical_comparison(study, [1]) == []
    aligned = {row["metric"]: row for row in app.comparison_summary(study_detail)}
    np.testing.assert_allclose([aligned["BED mean (Gy)"][k] for k in ("rd", "lq")],
                               [161.86, 201.04], atol=.005)
    summary = dict(app.clinical_basic_summary(study))
    assert summary["LQ EQD2 span"] == "49.85 Gy" and summary["LQ-to-RD EQD2 span ratio"] == "6.6×"
    assert summary["Cluster LQ EQD2 span"] == "44.75 Gy" and summary["Cluster LQ-to-RD EQD2 span ratio"] == "18.3×"
    assert not any("area" in key.lower() for key in summary)
    study_fig = Figure()
    app.draw_clinical_plot(study_fig, study)
    axis = study_fig.axes[0]
    assert len(axis.collections[0].get_offsets()) == 8 and len(axis.patches) == 1
    np.testing.assert_allclose(axis.patches[0].get_bbox().extents,
                               [75.55224, 98.2, 78.0, 100.0], atol=1e-5)
    assert len(axis.lines) == 2
    # A change of units and reversed control order must preserve membership.
    transformed = study["points"] * [0.001, -0.01] + [0, 1]
    indices = app._clinical_cluster(transformed[::-1])
    np.testing.assert_array_equal(np.sort(len(transformed) - 1 - indices), [0, 1, 3, 5, 7])
    fit = clinical["logistic"]
    assert fit["slope_per_Gy"] > 0
    np.testing.assert_allclose(app._logistic_control_prediction(fit, fit["bed50_Gy"]), 50)
    np.testing.assert_allclose(fit["bed50_Gy"] * fit["slope_per_Gy"] / 4, fit["gamma50"])
    selection = app.PrescriptionsSelection()
    selection.sync([record])
    selection.set_included(record, [0], False)
    subset = selection.configured_set(record)
    result = app.analyze_selected([subset], 0.01, 50, 0.01)["sets"][0]
    assert len(app.build_analysis(result)["clinical"]["observations"]) == 5

    rows = [app.Prescription("A", 52, 26, 0), app.Prescription("B", 60, 30, 25),
            app.Prescription("C", 70, 35, 75), app.Prescription("D", 85, 42, 100),
            app.Prescription("E", 78, 39)]
    set_id = store.save_set("Observed", 1.5, rows)
    store.update_alpha_beta(set_id, 2)
    store.save_set("Observed", 2, rows, set_id=set_id)
    record = store.get_set(set_id)
    assert record["prescriptions"] == rows
    csv_path = app.export_prescriptions_set(record, folder / "clinical-observations.csv")
    assert app.read_prescriptions_set_csv(csv_path)["prescriptions"] == rows
    for invalid in (-0.01, 100.01, "NaN", "inf", "bad"):
        try:
            store.save_set("Observed", 2, [replace(rows[0], local_control_pct=invalid), *rows[1:]],
                           set_id=set_id)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid local tumor control")
    assert store.get_set(set_id) == record
    result = app.analyze_selected([record], 0.01, 50, 0.01)["sets"][0]
    detail_with_endpoints = app.build_analysis(result)
    clinical = detail_with_endpoints["clinical"]
    np.testing.assert_array_equal(clinical["points"][:, 1], [0, 25, 75, 100])
    assert clinical["cluster"] is None and clinical["logistic"] is not None
    with patch("scipy.optimize.minimize", side_effect=RuntimeError("Fit backend failed")):
        fallback = app.build_analysis(result)
    assert fallback["D_q"] == detail_with_endpoints["D_q"]
    np.testing.assert_array_equal(fallback["clinical"]["points"], clinical["points"])
    assert fallback["clinical"]["linear"] == clinical["linear"]
    assert fallback["clinical"]["logistic"] is None
    assert "Fit backend failed" in app.clinical_logistic_summary(fallback["clinical"])
    fallback_plot = Figure()
    app.draw_clinical_plot(fallback_plot, fallback["clinical"], show_logistic=True)
    assert len(fallback_plot.axes[0].collections[0].get_offsets()) == 4
    beds = np.array([row["RD_BED_Gy"] for row in clinical["observations"]])
    predicted = app._logistic_control_prediction(clinical["logistic"], beds)
    assert np.all((0 < predicted) & (predicted < 100))
    assert np.all(np.diff(predicted) > 0)
    np.testing.assert_allclose(predicted.mean(), 50, atol=1e-5)
    lower, upper = app._logistic_control_interval(clinical["logistic"], beds)
    assert np.all((lower >= 0) & (lower < predicted) & (predicted < upper) & (upper <= 100))
    two_point_fit, _ = app._fit_control_logistic(np.array([100, 110]), np.array([25, 75]))
    assert two_point_fit is not None
    assert app._logistic_control_interval(two_point_fit, beds) is None
    for bed, pct, message in (
        ([100, 100, 100], [25, 50, 75], "distinct RD BED"),
        ([100, 110, 120], [90, 80, 70], "increasing"),
        ([100, 110, 120], [60, 60, 60], "increasing"),
        ([100, 110, 120], [0, 0, 100], "Perfect separation"),
    ):
        fit, status = app._fit_control_logistic(np.array(bed), np.array(pct))
        assert fit is None and message in status

    published_bed = np.array([167.02, 161.78, 150.75, 166.24, 155.48, 162.77, 154.86, 165.20])
    five_year_ltc = np.array([98.3, 98.2, 98.8, 99.6, 92.0, 99.7, 98.7, 100.0])
    fit, status = app._fit_control_logistic(published_bed, five_year_ltc)
    assert not status
    np.testing.assert_allclose([fit["bed50_Gy"], fit["gamma50"]], [114.27392, 2.53618], atol=1e-4)
    assert "extrapolated" in app.clinical_logistic_summary(
        {"logistic": dict(fit, bed_per_eqd2=167.02 / 78)}
    )
    [clinical_tex] = app.export_analysis_tables(detail, folder, "tex")
    tex = clinical_tex.read_text(encoding="utf-8")
    assert r"Logistic regression fit" in tex and r"$\gamma$50" in tex

    fig = Figure()
    for show_summary, show_logistic in ((False, False), (False, True), (True, False), (True, True)):
        app.draw_clinical_plot(fig, clinical, show_labels=False,
                               show_summary=show_summary, show_logistic=show_logistic)
        texts = fig.axes[0].texts
        assert len(texts) == int(show_summary)
        if show_summary:
            expected = [
                f"Mean LTC: {clinical['mean'][1]:.2f}%",
                f"Mean RD EQD2: {clinical['mean'][0]:.2f} Gy",
                "LTC span: 100.00 pp",
                f"RD EQD2 span: {clinical['rd_span']:.2f} Gy",
            ]
            expected.append(rf"Linear fit $R^2$: {clinical['linear']['r_squared']:.3f}")
            if show_logistic:
                fit = clinical["logistic"]
                expected.extend([
                    rf"Logistic $\mathrm{{BED}}_{{50}}$: {fit['bed50_Gy']:.2f} Gy",
                    rf"Logistic $\gamma_{{50}}$: {fit['gamma50']:.3g}",
                ])
            assert texts[0].get_text().splitlines() == expected

    app.draw_clinical_plot(fig, clinical, show_logistic=True)
    assert len(fig.axes[0].patches) == 0
    curve = next(line for line in fig.axes[0].lines if line.get_label() == "Logistic regression fit")
    np.testing.assert_allclose(curve.get_xdata()[[0, -1]], fig.axes[0].get_xlim())
    assert curve.get_xdata()[0] < clinical["minimum"][0] < clinical["maximum"][0] < curve.get_xdata()[-1]
    np.testing.assert_allclose(curve.get_ydata(), app._logistic_control_prediction(
        clinical["logistic"], curve.get_xdata() * clinical["logistic"]["bed_per_eqd2"]
    ))
    for show_fit, show_band in ((False, True), (True, False), (True, True)):
        style = dict(app.plot_output_defaults("clinical"), legend_location="center right")
        app.draw_clinical_plot(fig, clinical, style=style,
                               show_logistic=show_fit, show_logistic_ci=show_band)
        ax = fig.axes[0]
        bands = [artist for artist in ax.collections if artist.get_label() == "Logistic fit 95% CI"]
        assert len(bands) == int(show_fit and show_band)
        if bands:
            x = bands[0].get_paths()[0].vertices[:, 0]
            np.testing.assert_allclose([x.min(), x.max()], ax.get_xlim())
            assert "Logistic fit 95% CI" in [text.get_text() for text in ax.get_legend().get_texts()]
    png = folder / "clinical.png"
    defaults = app.plot_output_defaults("clinical", detail["clinical"])
    settings = dict(defaults, ppi=72, show_logistic=True, show_logistic_ci=True, point_label_font=11.5)
    app._render_plot_output("clinical", detail["clinical"], {}, settings, png)
    assert png.read_bytes().startswith(b"\x89PNG")
    cleared = [replace(p, local_control_pct=None) for p in rows]
    store.save_set("Observed", 2, cleared, set_id=set_id)
    assert store.get_set(set_id)["prescriptions"] == cleared
    result = app.analyze_selected([store.get_set(set_id)], 0.01, 50, 0.01)["sets"][0]
    assert app.build_analysis(result)["clinical"] is None


def check_calculation_progress(app):
    """Progress preserves numerical results and cancellation leaves no partial result."""
    import numpy as np

    rows = app.PROSTATE_SET["prescriptions"]
    baseline = app.analyze(1.5, -.5, 10, .01, rows)
    updates = []

    def report(fraction, message):
        assert 0 <= fraction <= 1 and message
        if updates:
            assert fraction >= updates[-1][0], (fraction, updates[-1])
        updates.append((fraction, message))

    actual = app.analyze(1.5, -.5, 10, .01, rows, progress=report)
    np.testing.assert_array_equal(actual["q"], baseline["q"])
    np.testing.assert_allclose(actual["eqd2"], baseline["eqd2"], rtol=1e-13)
    assert actual["idx"] == baseline["idx"] and updates[-1][0] == 1
    updates.clear()
    detail = app.build_analysis({"name": "Progress", "result": actual}, progress=report)
    assert updates[-1][0] == 1
    assert len(detail["clinical"]["observations"]) == sum(p.local_control_pct is not None for p in rows)

    def cancel_when(message_part):
        def cancel(fraction, message):
            if message_part in message:
                raise app.CalculationCancelled("Requested by the user")
        return cancel

    for calculate in (
        lambda: app.analyze(1.5, -50, 50, .001, rows,
                            progress=cancel_when("Evaluating candidate doses")),
        lambda: app.build_analysis({"name": "Cancelled", "result": actual},
                                   progress=cancel_when("Fitting the logistic regression curve")),
    ):
        try:
            calculate()
        except app.CalculationCancelled:
            pass
        else:
            raise AssertionError("Calculation ignored cancellation")
    sentinel = {"previous": "completed robustness"}
    detail["robustness"] = sentinel
    try:
        app.run_robustness(detail, progress=cancel_when("Leave-one-out"))
    except app.CalculationCancelled:
        pass
    else:
        raise AssertionError("Robustness ignored cancellation")
    assert detail["robustness"] is sentinel
    updates.clear()
    actual_robustness = app.run_robustness(detail, [1.5], progress=report)
    assert updates[-1][0] == 1 and len(actual_robustness["leave_one_out"]) == 10


def check_progress_dialog(app, root):
    import gc
    import threading
    import time
    import tkinter as tk
    from tkinter import ttk
    from unittest.mock import patch

    main_thread = threading.get_ident()
    automatic_collection = gc.isenabled()
    previous_close = root.protocol("WM_DELETE_WINDOW")
    errors = []

    def run_progress(parent, title, work):
        # Model Windows' disabled-window state on every platform and verify that
        # all owners are enabled before the active modal is destroyed.
        disabled = {}
        original_attributes = tk.Wm.attributes
        original_destroy = tk.Toplevel.destroy
        destroyed = []

        def attributes(window, *args, **kwargs):
            if args and args[0] == "-disabled":
                if len(args) == 1:
                    return disabled.get(window, False)
                disabled[window] = bool(args[1])
                return None
            return original_attributes(window, *args, **kwargs)

        def destroy(window):
            if window.title() == title:
                destroyed.append(True)
                if any(disabled.values()):
                    errors.append("Progress modal destroyed before enabling its owners")
            return original_destroy(window)

        try:
            with patch.object(tk.Wm, "attributes", attributes), \
                    patch.object(tk.Toplevel, "destroy", destroy):
                return app.run_with_progress(parent, title, work)
        finally:
            assert destroyed and not any(disabled.values()) and not errors, errors
            assert gc.isenabled() == automatic_collection

    focus = ttk.Entry(root)
    focus.place(x=0, y=0)
    root.update()
    focus.focus_force()

    def children(widget):
        for child in widget.winfo_children():
            yield child
            yield from children(child)

    # A controlled worker lets the event loop demonstrate progress and modality.
    gate = threading.Event()
    worker_ids = []

    def work(report):
        worker_ids.append(threading.get_ident())
        assert not gc.isenabled()
        report(.42, "Evaluating test prescriptions")
        if not gate.wait(5):
            raise AssertionError("The modal dialog blocked the Tk event loop")
        return "finished"

    def observe(cancel=False):
        try:
            dialog = root.grab_current()
            assert isinstance(dialog, tk.Toplevel) and root._calculation_active
            bar = next(w for w in children(dialog) if isinstance(w, ttk.Progressbar))
            assert float(bar.cget("value")) == 42
            labels = [str(root.getvar(w.cget("textvariable"))) for w in children(dialog)
                      if isinstance(w, ttk.Label) and w.cget("textvariable")]
            assert "42%" in labels
            root.tk.call(root.protocol("WM_DELETE_WINDOW"))
            assert root.winfo_exists()
            try:
                assert root.attributes("-disabled")
            except tk.TclError:
                pass
            if cancel:
                next(w for w in children(dialog) if isinstance(w, ttk.Button)
                     and w.cget("text") == "Cancel").invoke()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            gate.set()

    def await_progress(cancel=False):
        deadline = time.monotonic() + 5

        def check():
            dialog = root.grab_current()
            if isinstance(dialog, tk.Toplevel) and root._calculation_active:
                bar = next((w for w in children(dialog) if isinstance(w, ttk.Progressbar)), None)
                if bar is not None and float(bar.cget("value")) == 42:
                    observe(cancel)
                    return
            if time.monotonic() < deadline:
                root.after(20, check)
            else:
                errors.append("The progress dialog did not display 42% within five seconds")
                gate.set()

        root.after(0, check)

    await_progress()
    assert run_progress(root, "Test progress", work) == "finished"
    assert root.focus_get() is focus
    assert worker_ids[0] != main_thread and not errors, errors
    assert not root._calculation_active and root.grab_current() is None
    assert root.protocol("WM_DELETE_WINDOW") == previous_close

    gate.clear()
    await_progress(cancel=True)
    try:
        run_progress(root, "Test cancellation", work)
    except app.CalculationCancelled:
        pass
    else:
        raise AssertionError("Cancel applied a worker's partial result")
    assert not errors and not root._calculation_active, errors
    assert root.protocol("WM_DELETE_WINDOW") == previous_close
    assert root.focus_get() is focus

    owner = tk.Toplevel(root)
    owner_focus = ttk.Entry(owner)
    owner_focus.pack()
    owner.update()
    owner.grab_set()
    try:
        gate.clear()
        owner_focus.focus_force()
        await_progress()
        assert run_progress(owner_focus, "Test nested progress", work) == "finished"
        assert root.grab_current() is owner and root.focus_get() is owner_focus

        def fail(report):
            raise ValueError("Test failure")
        # Even if focus has left the app, return to the initiating secondary window.
        with patch.object(root, "focus_get", return_value=None):
            try:
                run_progress(owner, "Test failure", fail)
            except ValueError as exc:
                assert str(exc) == "Test failure"
            else:
                raise AssertionError("Worker error was swallowed")
        assert root.grab_current() is owner and not root._calculation_active
        assert root.focus_get().winfo_toplevel() is owner
    finally:
        owner.destroy()
        focus.destroy()


def check_gui(app, db_path, result):
    import time
    import tkinter as tk
    import traceback
    from tkinter import filedialog, messagebox, ttk

    original_tk = tk.Tk
    original_error = messagebox.showerror
    original_save = filedialog.asksaveasfilename
    failures = []
    completed = []
    # A user-created fixture tests switching sets without adding another default.
    fixtures = app.PrescriptionStore(db_path, app.DEFAULT_SETS)
    fixture_rows = [(f"Schedule {i}", 20 + i, 10 + i) for i in range(15)]
    fixtures.save_set("Verification — saved set", 2.0, fixture_rows)

    def fail_dialog(title, message, **_kwargs):
        raise RuntimeError(str(title) + ": " + str(message))

    def children(widget):
        # Native Tk child windows can resolve back to the root on Windows.
        for child in widget.children.values():
            yield child
            yield from children(child)

    def test_root(*args, **kwargs):
        root = original_tk(*args, **kwargs)

        def callback_error(_kind, value, _tb):
            failures.append(str(value))

        root.report_callback_exception = callback_error

        def exercise():
            try:
                from unittest.mock import patch

                root.update()
                check_progress_dialog(app, root)

                def button(text, parent=None):
                    from types import SimpleNamespace

                    owner = parent or root
                    for widget in children(owner):
                        if isinstance(widget, ttk.Button) and str(widget.cget("text")) == text:
                            return widget
                    # Secondary actions are available through the desktop menus.
                    for menu in children(owner):
                        if not isinstance(menu, tk.Menu) or menu.index("end") is None:
                            continue
                        for index in range(menu.index("end") + 1):
                            if menu.type(index) == "command" and menu.entrycget(index, "label") == text:
                                return SimpleNamespace(invoke=lambda m=menu, i=index: m.invoke(i))
                    raise AssertionError("Action not found: " + text)

                notebook = next(
                    w
                    for w in children(root)
                    if isinstance(w, ttk.Notebook)
                    and isinstance(w.master, ttk.LabelFrame)
                    and w.master.cget("text") == "Prescription details"
                )

                workspace_tabs = notebook.master.master
                assert [workspace_tabs.tab(page, "text") for page in workspace_tabs.tabs()] == [
                    "Prescriptions", "Results", "p-value test",
                ]
                p_value_page = workspace_tabs.tabs()[2]
                assert workspace_tabs.tab(p_value_page, "state") == "normal"

                test_panel = root.nametowidget(p_value_page)
                assert test_panel.sampling_options()["bounds"] == app.DEFAULT_SIMULATION_BOUNDS

                def menu_item(label, parent=root):
                    for menu in children(parent):
                        if not isinstance(menu, tk.Menu) or menu.index("end") is None:
                            continue
                        for index in range(menu.index("end") + 1):
                            if menu.type(index) == "command" and menu.entrycget(index, "label") == label:
                                return menu, index
                    raise AssertionError("Menu action missing: " + label)

                def menu_state(label, parent=root):
                    menu, index = menu_item(label, parent)
                    return menu.entrycget(index, "state")

                def view(name):
                    workspace_tabs.select(notebook.master)
                    selector = set_radio(name)
                    if not selector.instate(["selected"]):
                        selector.invoke()
                    assert len(notebook.tabs()) == 1
                    page = notebook.tabs()[0]
                    assert notebook.tab(page, "text") == name
                    frame = root.nametowidget(page)
                    tree = next(w for w in children(frame) if isinstance(w, ttk.Treeview))
                    ab_entry = next(
                        w
                        for w in children(frame)
                        if isinstance(w, ttk.Entry) and w.master == button("Save α/β", frame).master
                    )
                    return frame, tree, ab_entry

                def set_radio(name):
                    return next(
                        w
                        for w in children(root)
                        if isinstance(w, ttk.Radiobutton)
                        and w.cget("textvariable")
                        and str(root.getvar(w.cget("textvariable"))).split("\n")[0] == name
                    )

                results = next(
                    w
                    for w in children(root)
                    if isinstance(w, ttk.Treeview) and "dq" in w.cget("columns")
                )
                settings = next(
                    w for w in children(root) if isinstance(w, ttk.LabelFrame)
                    and w.cget("text") == "Optimization settings"
                )
                step_entry = next(
                    w
                    for w in children(settings)
                    if isinstance(w, ttk.Entry)
                    and w.grid_info().get("row") == 9
                )
                combos = [w for w in children(settings) if isinstance(w, ttk.Combobox)]
                axis = next(w for w in combos if "Dq (Gy)" in w["values"])
                solver = next(w for w in combos if "Bounded Brent" in w["values"])
                axis.set("r (dimensionless)")
                solver.set("Bounded Brent")
                root.update_idletasks()
                assert step_entry.instate(["disabled"])
                axis.set("Dq (Gy)")
                solver.set("Full grid search")
                root.update_idletasks()
                assert step_entry.instate(["!disabled"])
                root.setvar(step_entry.cget("textvariable"), "0.05")
                optimize = button("Run optimization")
                root.update_idletasks()
                menubar = root.nametowidget(root.cget("menu"))
                assert [
                    menubar.entrycget(i, "label") for i in range(menubar.index("end") + 1)
                    if menubar.type(i) == "cascade"
                ] == ["File", "Edit", "Prescriptions", "Analysis", "View", "Help"]
                from tkinterweb import HtmlFrame

                button("Manual").invoke()
                root.update()
                manual = root.children["manual"]
                html = next(widget for widget in children(manual) if isinstance(widget, HtmlFrame))
                assert html.document.getElementById("contents").textContent == "RD EQD2 Optimizer Manual"
                assert html.html.yview()[0] == 0
                button("Parameter guide").invoke()
                root.update()
                assert root.children["manual"] is manual
                settings_position = html.html.yview()[0]
                assert settings_position > 0
                export_link = html.document.querySelector('a[href="#exports"]')
                html.cget("on_link_click")(html.resolve_url(export_link.getAttribute("href")))
                root.update()
                assert html.html.yview()[0] > settings_position
                button("Contents", manual).invoke()
                root.update()
                assert html.html.yview()[0] == 0
                button("Close", manual).invoke()
                assert button("Analysis…").instate(["disabled"])
                assert menu_state("Analysis…") == "disabled"
                assert optimize.instate(["!disabled"])
                assert menu_state("Run optimization") == "normal"
                file_menu = root.nametowidget(menubar.entrycget("File", "menu"))
                set_menu = root.nametowidget(menubar.entrycget("Prescriptions", "menu"))
                for label in ("New prescription set", "Import prescription set…", "Export prescription set…"):
                    menu, _index = menu_item(label)
                    assert menu is set_menu
                assert not any(
                    file_menu.type(i) == "command" and "prescriptions" in file_menu.entrycget(i, "label")
                    for i in range(file_menu.index("end") + 1)
                )
                left_panes = next(
                    w for w in children(root) if isinstance(w, ttk.Panedwindow)
                    and len(w.panes()) == 2
                    and isinstance(root.nametowidget(w.panes()[0]), ttk.LabelFrame)
                    and root.nametowidget(w.panes()[0]).cget("text") == "Prescription sets"
                )
                left_target = int(left_panes.winfo_height() * 0.45)
                left_panes.sashpos(0, left_target)
                root.update_idletasks()
                assert abs(left_panes.sashpos(0) - left_target) < 4, (
                    left_panes.sashpos(0), left_target, left_panes.winfo_height()
                )
                settings_canvas = next(w for w in children(settings) if isinstance(w, tk.Canvas))
                left_panes.sashpos(0, left_panes.winfo_height() - 120)
                root.update_idletasks()
                assert settings_canvas.yview()[0] == 0 and settings_canvas.yview()[1] < 1
                settings_canvas.event_generate("<MouseWheel>", delta=-120)
                assert settings_canvas.yview()[0] > 0
                settings_canvas.event_generate("<MouseWheel>", delta=120)
                assert settings_canvas.yview()[0] == 0
                left_panes.sashpos(0, left_target)
                root.update_idletasks()
                management = [button(text) for text in ("New set", "Edit set", "Import…", "Export…")]
                assert len({(w.winfo_width(), w.winfo_height()) for w in management}) == 1
                result_tabs = next(
                    w for w in children(root) if isinstance(w, ttk.Notebook)
                    and any(w.tab(page, "text") == "Optimization profile" for page in w.tabs())
                )
                assert all(
                    result_tabs.tab(page, "state") == "disabled"
                    for page in result_tabs.tabs()
                    if result_tabs.tab(page, "text") != "Optimization profile"
                )
                assert len(notebook.tabs()) == 1
                frame, prescriptions, ab_entry = view(app.PROSTATE_SET_NAME)
                original_count = len(app.PROSTATE_SET["prescriptions"])
                optimize_all = next(w for w in children(frame) if isinstance(w, ttk.Checkbutton)
                                    and w.cget("text") == "Include all prescriptions")
                assert optimize_all.instate(["selected", "!alternate"])
                optimize_all.invoke()
                assert optimize_all.instate(["!selected", "!alternate"])
                assert all(prescriptions.set(row, "include") == "☐" for row in prescriptions.get_children())
                assert optimize.instate(["disabled"])
                assert menu_state("p-value test") == "normal"
                workspace_tabs.select(p_value_page)
                root.update_idletasks()
                test_button = button("Run simulation", test_panel)
                totals, seed_entry = [w for w in test_button.master.winfo_children()
                                      if isinstance(w, ttk.Entry)]
                manual = next(w for w in children(test_panel) if isinstance(w, ttk.Checkbutton)
                              and w.cget("text") == "Enter reference values manually")
                assert manual.instate(["selected"])
                inputs = [w for w in children(manual.master) if isinstance(w, ttk.Entry)]
                root.setvar(inputs[-1].cget("textvariable"), "2.96")
                root.setvar(totals.cget("textvariable"), "11")
                test_button.invoke()
                assert button("Export Monte Carlo CSV…", test_panel).instate(["!disabled"])
                root.setvar(totals.cget("textvariable"), "1000000")
                assert not results.get_children() and seed_entry.get() == "0"
                workspace_tabs.select(notebook.master)
                optimize_all.invoke()
                assert manual.instate(["!selected"])
                assert test_panel.sampling_options()["bounds"] == app._prescription_set_bounds(
                    app.PROSTATE_SET["prescriptions"])
                assert all(prescriptions.set(row, "include") == "☑" for row in prescriptions.get_children())
                assert optimize.instate(["!disabled"])
                root.update_idletasks()
                x, y, width, height = prescriptions.bbox("0", "#1")
                prescriptions.event_generate("<Button-1>", x=x + width // 2, y=y + height // 2)
                assert optimize_all.instate(["alternate"])
                optimize_all.invoke()
                assert optimize_all.instate(["selected", "!alternate"])
                prescriptions.event_generate("<Button-1>", x=x + width // 2, y=y + height // 2)
                assert prescriptions.set("0", "include") == "☐"
                root.setvar(ab_entry.cget("textvariable"), "2.2")
                optimize.invoke()
                row = results.item(results.get_children()[0], "values")
                assert int(row[1]) == original_count - 1 and float(row[2]) == 2.2
                assert button("Analysis…").instate(["!disabled"])
                assert menu_state("Analysis…") == "normal"
                assert workspace_tabs.tab(workspace_tabs.select(), "text") == "Results"
                # Cancel actual optimization/clinical commands before they can replace a valid run.
                import threading
                saved_results = [results.item(item, "values") for item in results.get_children()]
                for target in ("analyze", "clinical_evaluation"):
                    entered = threading.Event()

                    def slow_calculation(*args, entered=entered, target=target, **kwargs):
                        report = kwargs.get("progress") if target == "analyze" else args[1]
                        entered.set()
                        for _ in range(500):
                            report(.25, "Testing cancellation")
                            threading.Event().wait(.01)
                        raise AssertionError("Cancellation was not delivered")

                    def cancel_running(entered=entered):
                        if not entered.is_set():
                            root.after(10, cancel_running)
                            return
                        owner = root.grab_current()
                        next(w for w in children(owner) if isinstance(w, ttk.Button)
                             and w.cget("text") == "Cancel").invoke()

                    root.after(10, cancel_running)
                    with patch.object(app, target, side_effect=slow_calculation):
                        optimize.invoke()
                    assert saved_results == [results.item(item, "values") for item in results.get_children()]
                    assert button("Analysis…").instate(["!disabled"])
                    assert not root._calculation_active and root.grab_current() is None
                optimized_selector = next(
                    w for w in children(root) if isinstance(w, ttk.Combobox)
                    and app.PROSTATE_SET_NAME in w.cget("values")
                )
                assert optimized_selector.get() == app.PROSTATE_SET_NAME
                # A failed run must never leave the previous analysis enabled.
                with patch.object(messagebox, "showerror") as invalid_input:
                    old_step = step_entry.get()
                    step_entry.insert("end", "invalid")
                    assert step_entry.get() == old_step
                    root.setvar(step_entry.cget("textvariable"), "0")
                    optimize.invoke()
                    assert invalid_input.called
                assert button("Analysis…").instate(["disabled"])
                assert menu_state("Analysis…") == "disabled"
                root.setvar(step_entry.cget("textvariable"), "0.05")
                optimize.invoke()
                assert [result_tabs.tab(page, "text") for page in result_tabs.tabs()] == [
                    "Optimization profile", "EQD2 dispersion", "Clinical evaluation", "Robustness",
                ]
                assert workspace_tabs.tab(p_value_page, "state") == "normal"
                for page in result_tabs.tabs():
                    result_tabs.select(page)
                    root.update_idletasks()
                embedded_robustness = next(
                    page for page in result_tabs.tabs()
                    if result_tabs.tab(page, "text") == "Robustness"
                )
                result_tabs.select(embedded_robustness)
                robustness_tabs = next(
                    w for w in children(root.nametowidget(embedded_robustness))
                    if isinstance(w, ttk.Notebook)
                )
                assert [robustness_tabs.tab(page, "text") for page in robustness_tabs.tabs()] == [
                    "Calibration range", "Leave-one-out robustness", "Sensitivity to α/β"
                ]
                range_table = next(
                    w for w in children(root.nametowidget(robustness_tabs.tabs()[0]))
                    if isinstance(w, ttk.Treeview)
                )
                calibration = dict(range_table.item(row, "values") for row in range_table.get_children())
                assert float(calibration["Profile tolerance (%)"]) == 5
                lower = float(calibration["Lower Dq bound (Gy)"])
                upper = float(calibration["Upper Dq bound (Gy)"])
                assert lower < float(calibration["Optimal Dq (Gy)"]) < upper
                button("p-value test").invoke()
                assert workspace_tabs.select() == p_value_page
                test_panel = root.nametowidget(p_value_page)
                assert not any(isinstance(w, ttk.Notebook) for w in children(test_panel))

                bounds_editor = next(
                    w for w in children(test_panel) if isinstance(w, ttk.LabelFrame)
                    and w.cget("text") == "Monte Carlo sampling bounds"
                )
                monte_carlo_results = next(
                    w for w in children(test_panel) if isinstance(w, ttk.LabelFrame)
                    and w.cget("text") == "Monte Carlo results"
                )
                readout = next(w for w in children(monte_carlo_results) if isinstance(w, ttk.Label))
                root.update_idletasks()
                for geometry in ("1100x780", "1440x1040"):
                    root.geometry(geometry)
                    root.update_idletasks()
                    assert bounds_editor.winfo_rooty() >= test_button.winfo_rooty() + test_button.winfo_height()
                    assert monte_carlo_results.winfo_rooty() >= bounds_editor.winfo_rooty() + bounds_editor.winfo_height()
                    for control in bounds_editor.winfo_children():
                        if isinstance(control, (ttk.Button, ttk.Label)):
                            assert control.winfo_width() >= control.winfo_reqwidth()
                            assert control.winfo_x() + control.winfo_width() <= bounds_editor.winfo_width()
                assert float(calibration["Mean gradient, lower bound to optimum (Gy/Gy)"]) < 0
                assert float(calibration["Mean gradient, optimum to upper bound (Gy/Gy)"]) > 0
                assert not any(
                    isinstance(w, ttk.LabelFrame) and w.cget("text") == "Monte Carlo sampling bounds"
                    for w in children(settings)
                )
                fields = [w for w in bounds_editor.winfo_children() if isinstance(w, ttk.Entry)]
                original_bounds = [entry.get() for entry in fields]
                assert list(map(float, original_bounds)) == [38, 80, 4, 44]
                for entry, value in zip(fields, ("42.5", "87.5", "5", "37"), strict=True):
                    root.setvar(entry.cget("textvariable"), value)
                total_sets, seed = [
                    w for w in test_button.master.winfo_children() if isinstance(w, ttk.Entry)
                ]
                assert total_sets.get() == "1000000" and seed.get() == "0"
                total_sets.delete(0, "end")
                total_sets.insert(0, "31")
                seed.delete(0, "end")
                seed.insert(0, "19")
                button("Run simulation", test_panel).invoke()
                monte_carlo = str(root.getvar(readout.cget("textvariable")))
                assert "p = B/M" in monte_carlo and "of 31" in monte_carlo
                assert "Generator seed   19" in monte_carlo
                assert f"Prescriptions per set   {original_count - 1}" in monte_carlo
                assert "Total dose bounds   42.5 to 87.5 Gy" in monte_carlo
                assert "Fraction count bounds   5 to 37" in monte_carlo
                button("Set to prescription set bounds", bounds_editor).invoke()
                assert [entry.get() for entry in fields] == original_bounds
                simulation_canvas = next(w for w in children(test_panel) if isinstance(w, tk.Canvas))
                simulation_scrollbar = next(w for w in children(test_panel) if isinstance(w, ttk.Scrollbar))
                viewport = simulation_canvas.master
                viewport.pack_configure(fill="x", expand=False)
                viewport.grid_propagate(False)
                viewport.configure(height=90)
                root.update()
                assert simulation_scrollbar.winfo_ismapped() and simulation_canvas.yview()[1] < 1
                simulation_canvas.event_generate("<MouseWheel>", delta=-120)
                assert simulation_canvas.yview()[0] > 0
                simulation_canvas.yview_moveto(1)
                assert simulation_canvas.yview()[1] == 1
                simulation_canvas.yview_moveto(0)
                viewport.configure(height=0)
                viewport.grid_propagate(True)
                viewport.pack_configure(fill="both", expand=True)
                workspace_tabs.select(result_tabs.master)
                root.update()

                embedded_clinical = next(
                    page for page in result_tabs.tabs()
                    if result_tabs.tab(page, "text") == "Clinical evaluation"
                )
                result_tabs.select(embedded_clinical)
                clinical_subtabs = next(
                    w for w in children(root.nametowidget(embedded_clinical))
                    if isinstance(w, ttk.Notebook)
                )
                assert [clinical_subtabs.tab(page, "text") for page in clinical_subtabs.tabs()] == [
                    "Analysis", "Observations", "Plot"
                ]
                root.update()
                assert menu_state("Save plot…") == "disabled"
                assert menu_state("Print plot…") == "disabled"
                clinical_subtabs.select(clinical_subtabs.tabs()[-1])
                root.update()
                assert menu_state("Save plot…") == "normal"
                assert menu_state("Print plot…") == "normal"
                clinical_subtabs.select(clinical_subtabs.tabs()[0])
                root.update()
                assert menu_state("Save plot…") == "disabled"
                result_tabs.select(result_tabs.tabs()[0])
                for geometry in ("1100x780", "1440x1040"):
                    root.geometry(geometry)
                    root.update_idletasks()
                    assert optimize.winfo_rootx() + optimize.winfo_width() <= root.winfo_rootx() + root.winfo_width()
                    assert prescriptions.winfo_width() > 500
                    assert result_tabs.winfo_height() > 80, (
                        geometry, result_tabs.winfo_height(),
                        result_tabs.master.winfo_height(),
                        result_tabs.master.master.winfo_height(),
                    )
                root.geometry("1440x1040")

                other_name = "Verification — saved set"
                _, other_tree, other_ab = view(other_name)
                assert not set_radio(app.PROSTATE_SET_NAME).instate(["selected"])
                assert len(other_tree.get_children()) == 15 and float(other_ab.get()) == 2.0
                root.setvar(other_ab.cget("textvariable"), "3.1")
                root.update_idletasks()
                x, y, width, height = other_tree.bbox("0", "#1")
                other_tree.event_generate("<Button-1>", x=x + width // 2, y=y + height // 2)
                assert other_tree.set("0", "include") == "☐"
                optimize.invoke()
                rows = results.get_children()
                assert len(rows) == 1 and results.item(rows[0], "values")[0] == other_name
                with patch.object(
                    app.PrescriptionStore,
                    "get_set",
                    side_effect=AssertionError("Switching the set loaded the database"),
                ):
                    _, tree, entry = view(app.PROSTATE_SET_NAME)
                    assert not results.get_children() and button("Analysis…").instate(["disabled"])
                    assert workspace_tabs.tab(p_value_page, "state") == "normal"
                    assert float(entry.get()) == 2.2 and tree.set("0", "include") == "☐"
                    _, tree, entry = view(other_name)
                    assert float(entry.get()) == 3.1 and tree.set("0", "include") == "☐"
                frame, prescriptions, ab_entry = view(app.PROSTATE_SET_NAME)
                assert float(ab_entry.get()) == 2.2 and prescriptions.set("0", "include") == "☐"

                button("Save α/β", frame).invoke()
                saved = app.PrescriptionStore(db_path).find_set(app.PROSTATE_SET_NAME)
                assert saved["alpha_beta"] == 2.2 and len(saved["prescriptions"]) == original_count
                export_path = Path(db_path).with_name("gui-export.csv")
                filedialog.asksaveasfilename = lambda **_kwargs: str(export_path)
                def dialog(title):
                    return next(
                        w
                        for w in children(root)
                        if isinstance(w, tk.Toplevel) and w.title() == title
                    )

                menu, index = menu_item(app.STANDARD_PLOT_ACTION)
                assert menu.entrycget(index, "state") != "disabled"
                bar = root.nametowidget(root.cget("menu"))
                assert bar.index("Edit") == bar.index("File") + 1
                assert str(menu) == bar.entrycget("Edit", "menu")
                plot_preferences_path = Path(db_path).with_name("plot_settings.json")
                previous_bytes = plot_preferences_path.read_bytes()
                menu.invoke(index)
                standardize = dialog("Standardize plots")
                assert not any(w.cget("text") in ("Plot title", "X-axis label", "Y-axis label")
                               for w in children(standardize) if isinstance(w, ttk.Label))
                assert any(w.cget("text") == "Show plot title" for w in children(standardize)
                           if isinstance(w, ttk.Label))
                button("Apply to all plots", standardize).invoke()
                assert plot_preferences_path.read_bytes() == previous_bytes

                button("Export prescription set…").invoke()
                button("Export…", dialog("Export prescription set")).invoke()
                imported = app.read_prescriptions_set_csv(export_path)
                assert len(imported["prescriptions"]) == original_count - 1
                assert imported["alpha_beta"] == 2.2
                assert imported["prescriptions"] == app.PROSTATE_SET["prescriptions"][1:]
                optimize.invoke()
                details = app.open_analysis_window(root, result)
                assert details is not None and details.winfo_exists(), (
                    "Analysis window did not open"
                )
                button("Save plot…").invoke()
                profile_dialog = dialog("Save plot — Optimization profile")
                profile_tabs = next(w for w in children(profile_dialog) if isinstance(w, ttk.Notebook))
                assert [profile_tabs.tab(page, "text") for page in profile_tabs.tabs()] == [
                    *app.PLOT_OUTPUT_GROUPS, "Plot-specific",
                ]
                button("Cancel", profile_dialog).invoke()
                root.setvar(ab_entry.cget("textvariable"), "2")
                assert button("Analysis…").instate(["disabled"])
                assert menu_state("Analysis…") == "disabled"
                optimize.invoke()
                row = results.item(results.get_children()[0], "values")
                assert float(row[2]) == 2
                button("Save α/β", frame).invoke()
                assert (
                    app.PrescriptionStore(db_path).find_set(app.PROSTATE_SET_NAME)["alpha_beta"]
                    == 2
                )
                optimize.invoke()
                button("Analysis…").invoke()
                root.update_idletasks()
                # Close earlier dialogs before exercising the reference editor.
                for child in root.winfo_children():
                    if isinstance(child, tk.Toplevel):
                        child.destroy()

                button("Edit prescription set").invoke()
                editor = dialog("Edit prescription set")
                radios = [w for w in children(editor) if isinstance(w, ttk.Radiobutton)]
                assert root.getvar(radios[0].cget("variable")) == "auto"
                control_entries = [
                    w for w in children(editor)
                    if isinstance(w, tk.Entry) and w.grid_info().get("column") == 4
                ]
                assert [entry.get() for entry in control_entries] == [
                    "" if p.local_control_pct is None else str(p.local_control_pct)
                    for p in app.PROSTATE_SET["prescriptions"]
                ]
                editor.geometry("1020x420")
                root.update()
                editor_canvas = next(w for w in children(editor) if isinstance(w, tk.Canvas))
                assert editor_canvas.yview()[0] == 0 and editor_canvas.yview()[1] < 1
                first_control = control_entries[0]
                first_control.event_generate("<MouseWheel>", delta=-120)
                assert editor_canvas.yview()[0] > 0
                first_control.event_generate("<MouseWheel>", delta=120)
                assert editor_canvas.yview()[0] == 0
                if root.tk.call("tk", "windowingsystem") == "x11":
                    first_control.event_generate("<Button-5>")
                    assert editor_canvas.yview()[0] > 0
                    first_control.event_generate("<Button-4>")
                    assert editor_canvas.yview()[0] == 0
                new_control = next(entry for entry in control_entries if not entry.get())
                root.setvar(new_control.cget("textvariable"), "80.25")
                root.setvar(control_entries[-1].cget("textvariable"), "53.25")
                radios[-1].invoke()
                button("Save prescription set", editor).invoke()
                saved = app.PrescriptionStore(db_path).find_set(app.PROSTATE_SET_NAME)
                assert saved["reference_prescription"].schedule_key == app.PROSTATE_SET["prescriptions"][-1].schedule_key
                assert any(p.local_control_pct == 80.25 for p in saved["prescriptions"])
                assert saved["prescriptions"][-1].local_control_pct == 53.25
                _, prescriptions, _ = view(app.PROSTATE_SET_NAME)
                assert prescriptions.set(str(original_count - 1), "reference") == "Yes"
                optimize.invoke()
                assert button("Analysis…").instate(["!disabled"])
                button("Analysis…").invoke()
                analysis = dialog("RD EQD2 — Detailed analysis")
                analysis_tabs = next(w for w in children(analysis) if isinstance(w, ttk.Notebook))
                clinical_tab = next(
                    page for page in analysis_tabs.tabs()
                    if analysis_tabs.tab(page, "text") == "Clinical evaluation"
                )
                analysis_tabs.select(clinical_tab)
                root.update()
                clinical_widgets = list(children(root.nametowidget(clinical_tab)))
                clinical_text = next(w for w in clinical_widgets if isinstance(w, tk.Text))
                observations = sum(p.local_control_pct is not None for p in saved["prescriptions"][1:])
                assert f"Prescriptions with recorded local control: {observations}" in clinical_text.get("1.0", "end")
                assert "Mean local tumor control" in clinical_text.get("1.0", "end")
                assert "Logistic regression fit" in clinical_text.get("1.0", "end")
                clinical_subtabs = next(w for w in clinical_widgets if isinstance(w, ttk.Notebook))
                assert [clinical_subtabs.tab(page, "text") for page in clinical_subtabs.tabs()] == [
                    "Analysis", "Observations", "Plot"
                ]
                assert clinical_text.winfo_ismapped()
                assert not any(isinstance(w, ttk.Panedwindow) for w in clinical_widgets)
                assert menu_state("Save plot…", analysis) == "disabled"
                assert menu_state("Print plot…", analysis) == "disabled"
                clinical_subtabs.select(clinical_subtabs.tabs()[-1])
                root.update()
                assert not clinical_text.winfo_ismapped()
                assert menu_state("Save plot…", analysis) == "normal"
                assert menu_state("Print plot…", analysis) == "normal"
                stats_toggle = next(w for w in children(clinical_subtabs)
                                    if isinstance(w, ttk.Checkbutton) and w.cget("text") == "Show statistics")
                assert stats_toggle.instate(["!selected"])
                stats_toggle.invoke()
                assert stats_toggle.instate(["selected"])
                save_path = Path(db_path).with_name("saved-clinical.jpg")
                filedialog.asksaveasfilename = lambda **_kwargs: str(save_path)

                def output_field(output, label):
                    caption = next(w for w in children(output)
                                   if isinstance(w, ttk.Label) and w.cget("text") == label)
                    return next(w for w in caption.master.winfo_children()
                                if isinstance(w, (ttk.Entry, ttk.Combobox))
                                and w.grid_info()["row"] == caption.grid_info()["row"])

                def preview_image(output, previous=""):
                    pane = next(w for w in children(output)
                                if isinstance(w, ttk.LabelFrame) and w.cget("text") == "Preview")
                    canvas = next(w for w in pane.winfo_children() if isinstance(w, tk.Canvas))
                    image_id = next(i for i in canvas.find_all() if canvas.type(i) == "image")
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        root.update()
                        image = canvas.itemcget(image_id, "image")
                        if image and image != previous:
                            return image
                        time.sleep(0.01)
                    raise AssertionError("Plot settings preview did not refresh")

                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — Clinical evaluation")
                initial_preview = preview_image(output)
                assert not save_path.exists()
                location = output_field(output, "Statistics position")
                assert location.get() == "Top left"
                legend_location = output_field(output, "Legend position")
                location.set("Bottom right")
                assert legend_location.get() == "Top left"
                legend_location.set("Bottom right")
                assert location.get() == "Top left"
                legend_location.set("Best")
                location.set("Best")
                assert legend_location.get() == location.get() == "Best"
                legend_location.set("Bottom right")
                location.set("Bottom center")
                assert output_field(output, "Plot title").get() == "Observed local tumor control versus RD EQD2"
                assert float(output_field(output, "Width (in)").get()) == 7
                assert float(output_field(output, "Height (in)").get()) == 5.3
                assert output_field(output, "Font family").get() == "Computer Modern"
                assert output_field(output, "Legend position").get() == "Bottom right"
                output_field(output, "File format").set("JPG")
                resolution = output_field(output, "Raster resolution (ppi)")
                resolution.delete(0, "end")
                resolution.insert(0, "96")
                resolution.insert("end", ".5")
                assert resolution.get() == "96"
                clinical_overlays = [w for w in children(output) if isinstance(w, ttk.Checkbutton)
                                     and w.cget("text") in app.CLINICAL_OVERLAYS.values()]
                assert len(clinical_overlays) == len(app.CLINICAL_OVERLAYS)
                trend_label = app.CLINICAL_OVERLAYS["show_clinical_trend"]
                for control in clinical_overlays:
                    expect_selected = control.cget("text") != trend_label
                    assert control.instate(["selected"]) == expect_selected
                    if expect_selected:
                        control.invoke()
                updated_preview = preview_image(output, initial_preview)
                assert not save_path.exists()
                with patch.object(filedialog, "asksaveasfilename", return_value=""):
                    button("Save plot…", output).invoke()
                assert output.winfo_exists() and preview_image(output) == updated_preview
                assert output_field(output, "Raster resolution (ppi)").get() == "96"
                with patch.object(filedialog, "asksaveasfilename", return_value=str(save_path)) as save:
                    button("Save plot…", output).invoke()
                assert save.call_args.kwargs["initialfile"] == "ObservedLocalTumorControlVersusRDEQD2.jpg"
                assert save_path.read_bytes().startswith(b"\xff\xd8")
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — Clinical evaluation")
                assert output_field(output, "File format").get() == "JPG"
                assert output_field(output, "Raster resolution (ppi)").get() == "96"
                assert output_field(output, "Statistics position").get() == "Bottom center"
                clinical_overlays = [w for w in children(output) if isinstance(w, ttk.Checkbutton)
                                     and w.cget("text") in app.CLINICAL_OVERLAYS.values()]
                assert all(w.instate(["!selected"]) for w in clinical_overlays)
                button("Factory defaults", output).invoke()
                for control in clinical_overlays:
                    assert control.instate(["selected"]) == (control.cget("text") != trend_label)
                assert output_field(output, "File format").get() == "PDF"
                assert output_field(output, "Raster resolution (ppi)").get() == "600"
                assert output_field(output, "Font family").get() == "Computer Modern"
                assert output_field(output, "Tick label font size (pt)").get() == "8.5"
                button("Cancel", output).invoke()

                def inspect_print(parent, path, title):
                    assert title == "Clinical evaluation"
                    assert Path(path).read_bytes().startswith(b"\x89PNG")

                with patch.object(app, "open_system_print_dialog", side_effect=inspect_print) as printer:
                    button("Print plot…", analysis).invoke()
                    print_settings = dialog("Print plot — Clinical evaluation")
                    preview_image(print_settings)
                    assert not printer.called
                    button("Print plot…", print_settings).invoke()
                    assert printer.call_count == 1

                dispersion_tab = next(page for page in analysis_tabs.tabs()
                                      if analysis_tabs.tab(page, "text") == "EQD2 dispersion")
                analysis_tabs.select(dispersion_tab)
                root.update()
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — EQD2 dispersion")
                initial_preview = preview_image(output)

                def overlay_controls(dialog_window):
                    return [w for w in children(dialog_window) if isinstance(w, ttk.Checkbutton)
                            and w.cget("text") in app.DISPERSION_OVERLAYS.values()]

                controls = overlay_controls(output)
                assert len(controls) == len(app.DISPERSION_OVERLAYS)
                assert all(w.instate(["selected"]) for w in controls)
                for control in controls:
                    control.invoke()
                dispersion_path = Path(db_path).with_name("dispersion-no-lines.pdf")
                filedialog.asksaveasfilename = lambda **_kwargs: str(dispersion_path)
                draw_dispersion = app.draw_dispersion_plot
                rendered = []

                def verify_dispersion(fig, detail, **options):
                    ax = draw_dispersion(fig, detail, **options)
                    if options.get("style") is not None:
                        assert not ax.lines and not ax.patches and len(ax.collections) == 2
                        rendered.append(True)
                    return ax

                with patch.object(app, "draw_dispersion_plot", side_effect=verify_dispersion):
                    preview_image(output, initial_preview)
                    button("Save plot…", output).invoke()
                assert len(rendered) == 2 and dispersion_path.read_bytes().startswith(b"%PDF")
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — EQD2 dispersion")
                assert all(w.instate(["!selected"]) for w in overlay_controls(output))
                button("Factory defaults", output).invoke()
                assert all(w.instate(["selected"]) for w in overlay_controls(output))
                button("Cancel", output).invoke()

                previous = app._plot_preferences(plot_preferences_path)
                menu, index = menu_item(app.STANDARD_PLOT_ACTION, analysis)
                menu.invoke(index)
                standardize = dialog("Standardize plots")
                assert all(not widget.get() for widget in children(standardize)
                           if isinstance(widget, (ttk.Entry, ttk.Combobox)))
                output_field(standardize, "Font family").set("DejaVu Serif")
                output_field(standardize, "Title font size (pt)").insert(0, "14")
                output_field(standardize, "Show grid").set("No")
                output_field(standardize, "Legend position").set("center right")
                output_field(standardize, "Statistics position").set("Top right")
                button("Apply to all plots", standardize).invoke()
                preferences = app._plot_preferences(plot_preferences_path)
                for kind in app.PLOT_NAMES:
                    assert preferences[kind] == {
                        **previous.get(kind, {}), "font_family": "DejaVu Serif",
                        "title_font": 14.0, "show_grid": False, "legend_location": "center right",
                        "stats_location": "upper right",
                    }
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — EQD2 dispersion")
                assert output_field(output, "Font family").get() == "DejaVu Serif"
                assert float(output_field(output, "Title font size (pt)").get()) == 14
                assert output_field(output, "Legend position").get() == "Center right"
                assert output_field(output, "Statistics position").get() == "Top right"
                for label in ("Legend position", "Statistics position"):
                    assert tuple(output_field(output, label).cget("values")) == (
                        "Best", "Top left", "Top center", "Top right", "Center left", "Center", "Center right",
                        "Bottom left", "Bottom center", "Bottom right",
                    )
                button("Cancel", output).invoke()

                analysis_tabs.select(clinical_tab)
                clinical_subtabs.select(clinical_subtabs.tabs()[0])
                root.update()
                assert menu_state("Save plot…", analysis) == "disabled"
                assert menu_state("Print plot…", analysis) == "disabled"
                clinical_subtabs.select(clinical_subtabs.tabs()[-1])
                root.update()
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — Clinical evaluation")
                assert output_field(output, "File format").get() == "JPG"
                assert float(output_field(output, "Title font size (pt)").get()) == 14
                output_field(output, "Title font size (pt)").delete(0, "end")
                output_field(output, "Title font size (pt)").insert(0, "15")
                filedialog.asksaveasfilename = lambda **_kwargs: str(save_path)
                button("Save plot…", output).invoke()
                assert app._plot_preferences(plot_preferences_path)["clinical"]["title_font"] == 15
                menu, index = menu_item(app.STANDARD_PLOT_ACTION, analysis)
                menu.invoke(index)
                standardize = dialog("Standardize plots")
                assert output_field(standardize, "Title font size (pt)").get() == ""
                output_field(standardize, "Bold title").set("Yes")
                button("Apply to all plots", standardize).invoke()
                preferences = app._plot_preferences(plot_preferences_path)
                assert all(prefs["bold_title"] for prefs in preferences.values())
                assert preferences["clinical"]["title_font"] == 15
                assert preferences["profile"]["title_font"] == preferences["dispersion"]["title_font"] == 14

                preferences["dispersion"].update(title="Dispersion title", y_min=10)
                preferences["profile"]["y_max"] = 150
                app._write_plot_preferences(plot_preferences_path, preferences)
                button("Save plot…", analysis).invoke()
                output = dialog("Save plot — Clinical evaluation")
                output_field(output, "File format").set("PDF")
                for label, value in (("Width (in)", "6"), ("Plot title", "Clinical title")):
                    field = output_field(output, label)
                    field.delete(0, "end")
                    field.insert(0, value)
                button("Apply to all plots", output).invoke()
                assert output.winfo_exists() and output.grab_current() == output
                assert output_field(output, "Plot title").get() == "Clinical title"
                applied = app._plot_preferences(plot_preferences_path)
                for kind, prefs in applied.items():
                    assert prefs["format"] == "PDF" and prefs["width_in"] == 6
                    assert prefs["title_font"] == 15 and not prefs["show_grid"]
                    assert prefs["y_min"] == prefs["y_max"] == ""
                    assert {key: value for key, value in prefs.items()
                            if key not in app._common_plot_settings()} == {
                        key: value for key, value in preferences[kind].items()
                        if key not in app._common_plot_settings()
                    }
                shared_path = Path(db_path).with_name("shared-settings.pdf")
                with patch.object(filedialog, "asksaveasfilename", return_value=str(shared_path)):
                    button("Save plot…", output).invoke()
                assert shared_path.read_bytes().startswith(b"%PDF")
                applied = app._plot_preferences(plot_preferences_path)
                assert applied["clinical"]["format"] == "PDF"
                assert applied["clinical"]["title"] == "Clinical title"

                applied["profile"]["format"] = "SVG"
                app._write_plot_preferences(plot_preferences_path, applied)
                button("Print plot…", analysis).invoke()
                output = dialog("Print plot — Clinical evaluation")
                field = output_field(output, "Raster resolution (ppi)")
                field.delete(0, "end")
                field.insert(0, "144")
                button("Apply to all plots", output).invoke()
                assert output.winfo_exists()
                button("Cancel", output).invoke()
                applied = app._plot_preferences(plot_preferences_path)
                assert all(prefs["ppi"] == 144 for prefs in applied.values())
                assert applied["profile"]["format"] == "SVG"

                dispersion_subtabs = next(
                    w for w in children(root.nametowidget(dispersion_tab)) if isinstance(w, ttk.Notebook)
                )
                analysis_tabs.select(dispersion_tab)
                dispersion_subtabs.select(dispersion_subtabs.tabs()[1])
                root.update()
                assert menu_state("Save plot…", analysis) == "disabled"
                assert menu_state("Print plot…", analysis) == "disabled"
                analysis_tabs.select(clinical_tab)
                analysis_tabs.event_generate("<<NotebookTabChanged>>")
                reference_entry = next(
                    w
                    for w in children(analysis)
                    if isinstance(w, ttk.Entry) and w.cget("width") == 9
                )
                expected = app.build_analysis(
                    app.analyze_selected(
                        [dict(saved, alpha_beta=2.0, prescriptions=saved["prescriptions"][1:])],
                        app.DEFAULT_Q_START,
                        app.DEFAULT_Q_END,
                        float(step_entry.get()),
                        solver="grid",  # The desktop test selected Full grid search above.
                    )["sets"][0]
                )["reference"]
                assert abs(float(reference_entry.get()) - expected) < 1e-8
                for owner in (analysis, root):
                    menu, index = menu_item("Export results…", owner)
                    menu.invoke(index)
                    table_dialog = dialog("Export results")
                    assert any(isinstance(w, ttk.Combobox) and "Excel" in w.cget("values")
                               for w in children(table_dialog))
                    assert not any("plot" in str(w.cget("text")).lower() for w in children(table_dialog)
                                   if isinstance(w, ttk.Checkbutton))
                    button("Export complete report…", table_dialog).invoke()
                    report_dialog = dialog("Complete report")
                    formats = next(w for w in children(report_dialog) if isinstance(w, ttk.Combobox))
                    assert tuple(formats.cget("values")) == ("Word", "PDF", "LaTeX")
                    button("Cancel", report_dialog).invoke()
                analysis.destroy()

                # Reopening restores the explicit choice; returning to automatic uses 78 Gy.
                button("Edit prescription set").invoke()
                editor = dialog("Edit prescription set")
                radios = [w for w in children(editor) if isinstance(w, ttk.Radiobutton)]
                assert root.getvar(radios[0].cget("variable")) == str(radios[-1].cget("value"))
                radios[0].invoke()
                button("Save prescription set", editor).invoke()
                optimize.invoke()
                button("Analysis…").invoke()
                analysis = dialog("RD EQD2 — Detailed analysis")
                reference_entry = next(
                    w
                    for w in children(analysis)
                    if isinstance(w, ttk.Entry) and w.cget("width") == 9
                )
                assert float(reference_entry.get()) == 78
                analysis.destroy()
                button("New prescription set").invoke()
                editor = dialog("New prescription set")
                entries = [w for w in children(editor) if isinstance(w, tk.Entry)]
                values = ["New observed set", "1.5", "A", "50", "25", "0", "B", "27", "3", "100"]
                assert len(entries) == len(values)
                for entry, value in zip(entries, values, strict=True):
                    root.setvar(entry.cget("textvariable"), value)
                button("Save prescription set", editor).invoke()
                assert [p.local_control_pct for p in app.PrescriptionStore(db_path).find_set(
                    "New observed set")["prescriptions"]] == [0, 100]
                if failures:
                    raise RuntimeError("; ".join(failures))
                completed.append(True)
            except Exception as error:
                failures.append(f"{type(error).__name__}: {error}\n" + traceback.format_exc())
            finally:
                root.destroy()

        root.after(150, exercise)
        return root

    try:
        tk.Tk = test_root
        messagebox.showerror = fail_dialog
        app.launch_gui(db_path=db_path)
    finally:
        tk.Tk = original_tk
        messagebox.showerror = original_error
        filedialog.asksaveasfilename = original_save
    if not completed or failures:
        raise RuntimeError("GUI verification failed: " + "; ".join(failures))


def run_checks(report_path, include_gui=True):
    import sys

    import numpy as np

    import rd_eqd2_optimizer as app

    report_path = Path(report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "gui": "not run", "checks": []}

    def passed(name):
        report["checks"].append(name)

    try:
        # Isolate verification from saved user prescriptions and preferences.
        with tempfile.TemporaryDirectory(prefix="rd-eqd2-check-") as temporary:
            folder = Path(temporary)
            if not getattr(sys, "frozen", False):
                root = Path(__file__).resolve().parents[1]
                assert Path(app.__file__).resolve() == root / "rd_eqd2_optimizer.py"
                assert not (root / "src" / "rd_eqd2_optimizer.py").exists()
                passed("Standalone and project use one application source")
                sample = app.read_prescriptions_set_csv(root / "samples" / "prostate.csv")
                assert sample["prescriptions"] == app.PROSTATE_SET["prescriptions"]
                assert sample["alpha_beta"] == app.PROSTATE_ALPHA_BETA
                assert app.reference_schedule(sample) == app.PROSTATE_SET["prescriptions"][0]
                passed("Sample CSV matches the built-in prostate set")
            result = app.analyze(
                1.5, app.DEFAULT_Q_START, app.DEFAULT_Q_END, app.DEFAULT_Q_STEP,
                app.PROSTATE_SET["prescriptions"],
            )
            assert result["q"][0] == app.DEFAULT_Q_STEP == 0.001
            assert result["q"][-1] == 50
            i = result["idx"]
            # Expected calibration for the ten-prescription prostate set.
            np.testing.assert_allclose(result["q"][i], 3.4832728, atol=2e-5, rtol=0)
            np.testing.assert_allclose(result["mean"][i], 75.5906074, atol=2e-5, rtol=0)
            np.testing.assert_allclose(result["rsd"][i], 3.9191122, atol=2e-5, rtol=0)
            report.update(
                Dq_Gy=float(result["q"][i]),
                mean_EQD2_Gy=float(result["mean"][i]),
                RSD_percent=float(result["rsd"][i]),
            )
            passed("Prostate calibration")

            doses = np.array([p.dose_per_fraction_gy for p in app.PROSTATE_SET["prescriptions"]])
            fractions = np.array([p.fractions for p in app.PROSTATE_SET["prescriptions"]])
            symbolic = app.EQD2_FN(1.5, result["q"][i], doses, fractions)
            np.testing.assert_allclose(symbolic, result["eqd2"][i], rtol=1e-10)
            passed("SymPy lambdify and NumPy runtime")

            assert set(app.OBJECTIVES) == {"sse", "range"}
            for solver in app.SOLVERS:
                checked = app.analyze(1.5, 0., .999, .0001, app.PROSTATE_SET["prescriptions"], coordinate="r", solver=solver)
                np.testing.assert_allclose(checked["q"][checked["idx"]], result["q"][i], atol=.002 if solver=="grid" else 2e-5)
            range_fit = app.analyze(1.5, 0.01, 50, 0.01, app.PROSTATE_SET["prescriptions"], method="range")
            assert np.isfinite(range_fit["spread"][range_fit["idx"]])
            passed("SSE and range optimization with fixed alpha-beta")
            check_signed_model(app, folder)
            passed(
                "Q-selected branches, zero limit, independent hazard integration, storage and exports"
            )
            check_math_and_plot_interval(app, folder)
            passed(
                "High-precision RD arithmetic, connected profile bounds, and requested graph intervals"
            )
            check_full_signed_profile(app, folder)
            passed("Full 15-prescription NSCLC profile, q-dependent signs, and smooth unique zero")
            check_signed_reconstruction(app)
            passed("Primitive RD parameters, signed classical descriptors, and direct H/BED/EQD2")
            check_reference_prescriptions(app, folder)
            passed(
                "Automatic and chosen reference prescriptions, subsets, CSV, and legacy migration"
            )

            store = app.PrescriptionStore(folder / "prescriptions.sqlite3", app.DEFAULT_SETS)
            assert len(store.list_sets()) == 1, "Only prostate may be seeded by default"
            prostate = store.find_set(app.PROSTATE_SET_NAME)
            assert len(prostate["prescriptions"]) == 10
            assert prostate["prescriptions"] == app.PROSTATE_SET["prescriptions"]
            assert prostate["alpha_beta"] == 1.5
            reopened = app.PrescriptionStore(store.path, app.DEFAULT_SETS)
            assert reopened.list_sets() == store.list_sets(), "Defaults must not duplicate"

            existing = app.PrescriptionStore(folder / "existing.sqlite3")
            preserved_id = existing.save_set(
                "Saved user set", 3.0, [("Reference", 20, 10), ("Schedule", 12, 3)]
            )
            preserved = existing.get_set(preserved_id)
            seeded = app.PrescriptionStore(existing.path, app.DEFAULT_SETS)
            assert seeded.get_set(preserved_id) == preserved
            assert len(seeded.list_sets()) == 2
            default_id = seeded.find_set(app.PROSTATE_SET_NAME)["id"]
            seeded.update_alpha_beta(default_id, 1.8)
            reopened = app.PrescriptionStore(existing.path, app.DEFAULT_SETS)
            assert reopened.get_set(default_id)["alpha_beta"] == 1.8
            reopened.delete_set(default_id)
            reopened = app.PrescriptionStore(existing.path, app.DEFAULT_SETS)
            assert reopened.find_set(app.PROSTATE_SET_NAME) is None
            passed("Prostate-only defaults, idempotent initialization, and saved-set preservation")
            check_prostate_preset_upgrade(app, folder)
            passed("Existing prostate preset upgrade and preservation of customized or deleted sets")
            check_prescription_model(app, folder)
            passed("Prescription objects retain outcomes through edits, selections, storage and exports")
            check_calculation_progress(app)
            passed("Calculation progress, cancellation, numerical equivalence and atomic results")
            check_clinical_evaluation(app, folder)
            passed("Observed local tumor control storage, CSV round trip, clustering, logistic regression fit and plot")
            custom = store.save_set(
                "Verification — custom", 1.5, [("Reference", 78, 39), ("SBRT", 38, 4)]
            )
            assert len(store.get_set(custom)["prescriptions"]) == 2
            store.save_set(
                "Verification — edited",
                2.0,
                [("Reference", 78, 39), ("SBRT", 40, 5)],
                set_id=custom,
            )
            assert store.get_set(custom)["alpha_beta"] == 2.0
            assert store.delete_set(custom)
            passed("SQLite initial data, create, edit, and delete")

            state = app.PrescriptionsSelection()
            records = [store.get_set(row["id"]) for row in store.list_sets()]
            state.sync(records)
            state.set_included(prostate, [0, 2], False)
            state.alpha_beta_text[str(prostate["id"])] = "2.2"
            configured = state.configured_set(prostate)
            assert len(configured["prescriptions"]) == len(prostate["prescriptions"]) - 2
            assert configured["alpha_beta"] == 2.2
            fitted_subset = app.analyze_selected([configured], 0.01, 50, 0.02)["sets"][0]["result"]
            assert (
                fitted_subset["schedules"] == configured["prescriptions"]
                and fitted_subset["ab"] == 2.2
            )
            state.sync(records)
            assert state.configured_set(prostate) == configured
            for bad in ("", "0", "-1", "nan", "inf", "abc"):
                state.alpha_beta_text[str(prostate["id"])] = bad
                try:
                    state.configured_set(prostate)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid alpha/beta was accepted")
            state.alpha_beta_text[str(prostate["id"])] = "2.2"
            with store._connection() as connection:
                ids_before = [
                    tuple(row)
                    for row in connection.execute(
                        "SELECT id,name,total_gy,fractions FROM prescriptions ORDER BY id"
                    )
                ]
            store.update_alpha_beta(prostate["id"], 2.2)
            with store._connection() as connection:
                ids_after = [
                    tuple(row)
                    for row in connection.execute(
                        "SELECT id,name,total_gy,fractions FROM prescriptions ORDER BY id"
                    )
                ]
            assert ids_before == ids_after
            assert store.get_set(prostate["id"])["alpha_beta"] == 2.2
            state.set_included(prostate, range(len(prostate["prescriptions"])), False)
            state.set_included(prostate, [0], True)
            try:
                state.configured_set(prostate)
            except ValueError:
                pass
            else:
                raise AssertionError("A one-prescription optimization was accepted")
            subset_path = folder / "selected-set.csv"
            app.export_prescriptions_set(configured, subset_path)
            subset = app.read_prescriptions_set_csv(subset_path)
            assert subset["prescriptions"] == configured["prescriptions"]
            assert subset["alpha_beta"] == configured["alpha_beta"]
            assert subset["name"] == configured["name"]
            passed(
                "Prescription subsets, independent alpha/beta drafts, validation, and CSV round trip"
            )

            csv_path = folder / "prescriptions.csv"
            with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["name", "total_gy", "fractions", "tumor", "alpha_beta"])
                for p in app.PROSTATE_SET["prescriptions"]:
                    writer.writerow([p.name, p.total_gy, p.fractions, "Prostate", 1.5])
            imported = app.read_prescriptions_set_csv(csv_path)
            assert [p.schedule_key for p in imported["prescriptions"]] == [
                p.schedule_key for p in app.PROSTATE_SET["prescriptions"]
            ]
            assert all(p.local_control_pct is None for p in imported["prescriptions"])
            passed("CSV import with Unicode and UTF-8 BOM")

            app.export(result, folder / "results")
            assert list(app.IMAGE_FORMATS) == ["PDF", "JPG", "PNG", "EPS", "SVG"]
            for extension in app.IMAGE_FORMATS.values():
                app.export_image(result, folder / ("profile" + extension), ppi=72)
            details = app.build_analysis({"name": "Prostate", "result": result})
            check_prescription_plot_labels(app, details)
            passed("Point labels and clinical legend stay inside the plot without covering points")
            check_plot_presentation(app, details)
            passed("Plot typography, profile legend clearance, and independent statistics blocks")
            check_dispersion_overlays(app, details)
            passed("Dispersion legend clearance and independent dispersion and clinical overlays")
            check_prescription_simulation(app)
            passed("Random prescription simulations are reproducible and agree with direct refits")
            check_complete_report(app, folder)
            passed("Complete Word, PDF, and LaTeX reports with calculated robustness and prescription simulation")
            robustness = app.run_robustness(details)
            profile = dict(app.profile_summary(details))
            np.testing.assert_allclose(
                [profile["Calibration span (Gy)"],
                 profile["Mean gradient, lower bound to optimum (Gy/Gy)"],
                 profile["Mean gradient, optimum to upper bound (Gy/Gy)"]],
                [.793426, -.396842, .352535], atol=2e-5)
            np.testing.assert_allclose([row["D_q_change_percent"] for row in
                                        robustness["alpha_beta_sensitivity"]], [-21.269, 0, 28.483], atol=.002)
            np.testing.assert_allclose(
                [robustness["ranges"]["min_D_q_Gy"], robustness["ranges"]["max_D_q_Gy"],
                 robustness["held_out_RMSE_Gy"]], [3.3141, 3.7641, 3.4227], atol=.0001)
            assert robustness["within_two_SD"] == 9
            assert len(robustness["leave_one_out"]) == len(prostate["prescriptions"])
            for extension in app.IMAGE_FORMATS.values():
                app.export_dispersion_plot(details, folder / ("dispersion" + extension), ppi=72)
            for format_name in ("csv", "tsv", "json", "tex", "xlsx"):
                paths = app.export_analysis_tables(details, folder / "tables", format=format_name)
                assert paths and all(p.is_file() and p.stat().st_size for p in paths)
                if format_name == "xlsx":
                    from openpyxl import load_workbook

                    workbook = load_workbook(paths[0], read_only=True)
                    assert "prescriptions" in workbook.sheetnames and "clinical_evaluation" in workbook.sheetnames
                    workbook.close()
            signatures = {
                ".pdf": b"%PDF",
                ".jpg": b"\xff\xd8",
                ".png": b"\x89PNG",
                ".eps": b"%!PS",
                ".svg": b"<?xml",
            }
            for stem in ("profile", "dispersion"):
                for extension, signature in signatures.items():
                    data = (folder / (stem + extension)).read_bytes()
                    assert len(data) > 100 and data.startswith(signature)
            passed("Both plot exports: PDF, JPG, PNG, EPS, SVG with correct file signatures")
            passed("Analysis, robustness, and CSV/TSV/JSON/LaTeX export")

            store.save_set(
                "Verification — user set", 2.0, [("Reference", 20, 10), ("Schedule", 12, 3)]
            )
            selected = app.analyze_selected(
                [store.get_set(t["id"]) for t in store.list_sets()], 0.01, 50, 0.02
            )
            assert len(selected["sets"]) == 2
            app.export(selected, folder / "multiple")
            passed("Independent prescription sets with combined export")

            preferences = folder / "plot_settings.json"
            app.write_plot_settings(preferences, {"title": "Verification", "width_in": 9.0})
            assert app.read_plot_settings(preferences)["width_in"] == 9.0
            position_preferences = folder / "plot_position_settings.json"
            app._save_plot_preferences(position_preferences, "dispersion", {"stats_location": "upper right"})
            app._save_plot_preferences(position_preferences, "clinical", {"stats_location": "best"})
            defaults = app.plot_output_defaults("clinical")
            saved = app._plot_preferences(position_preferences)["clinical"]
            assert app._plot_output_style({**defaults, **saved}, defaults)["stats_location"] == "best"
            swapped = app._standardize_plot_preferences(position_preferences, {"legend_location": "Top right"})
            assert swapped["dispersion"]["stats_location"] == "lower right"
            assert swapped["clinical"]["stats_location"] == "best"
            updated = app._standardize_plot_preferences(
                position_preferences, {"show_summary": True, "stats_location": "Bottom center",
                                       "legend_location": "Center"}
            )
            assert all(updated[kind]["stats_location"] == "lower center" for kind in app.PLOT_NAMES)
            assert all(updated[kind]["legend_location"] == "center" for kind in app.PLOT_NAMES)
            assert all(updated[kind]["show_summary"] for kind in app.PLOT_NAMES)
            passed("Plot preference persistence and shared legend and statistics position choices")
            if include_gui:
                check_gui(app, folder / "gui.sqlite3", result)
                report["gui"] = "passed"
                passed("Bundled HTML manual, Help menu, and section navigation")
                passed("Modal progress, worker threads, Cancel, failure recovery and restored input")
                passed("Main GUI, optimization, detailed analysis, settings, and export dialogs")
            else:
                report["gui"] = "skipped explicitly (--no-gui)"
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Verification passed: " + str(report_path))
    return report
