"""Real DCA budget tracking — monthly core spend (user-set, not from ТЗ)."""
from services import db


def test_core_buy_total_since_sums_only_core_buys_in_window():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "XLV", 151.95, 0.13162584, sector="healthcare_medtech_pharma",
                  mode="core", executed_at="2026-07-01T10:00:00")
    db.record_buy(conn, "MDT", 80.93, 0.24786218, sector="healthcare_medtech_pharma",
                  mode="core", executed_at="2026-07-03T10:00:00")
    db.record_buy(conn, "IONQ", 10.0, 5.0, sector="quantum_speculative",
                  mode="speculative", executed_at="2026-07-03T10:00:00")   # excluded: not core
    db.record_buy(conn, "URA", 41.47, 1.0, sector="energy_nuclear_grid_datacenters",
                  mode="core", executed_at="2026-06-15T10:00:00")          # excluded: prior month

    total = db.core_buy_total_since(conn, "2026-07-01T00:00:00")
    assert round(total, 2) == 40.06     # 20.00 (XLV) + 20.06 (MDT)
    conn.close()


def test_core_buy_total_since_zero_when_no_transactions():
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert db.core_buy_total_since(conn, "2026-07-01T00:00:00") == 0.0
    conn.close()
