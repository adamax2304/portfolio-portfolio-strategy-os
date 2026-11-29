from services import db


def test_file_database_schema_initializes_once_per_process(tmp_path, monkeypatch):
    path = tmp_path / "runtime-once.db"
    calls = []
    original = db._initialize_schema

    def counted(conn):
        calls.append(1)
        return original(conn)

    monkeypatch.setattr(db, "_initialize_schema", counted)
    first = db.connect(path)
    second = db.connect(path)
    try:
        db.init_db(first)
        db.init_db(second)
    finally:
        first.close()
        second.close()

    assert len(calls) == 1


def test_file_database_schema_version_skips_migrations_in_a_new_process_cache(
        tmp_path, monkeypatch):
    path = tmp_path / "runtime-version.db"
    first = db.connect(path)
    try:
        db.init_db(first)
        assert first.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
    finally:
        first.close()

    db._INITIALIZED_DB_FILES.discard(str(path.resolve()))

    def unexpected(_conn):
        raise AssertionError("current schema version must not rerun migrations")

    monkeypatch.setattr(db, "_initialize_schema", unexpected)
    lock_owner = db.connect(path)
    lock_owner.execute("BEGIN IMMEDIATE")
    second = db.connect(path)
    try:
        db.init_db(second)
    finally:
        second.close()
        lock_owner.rollback()
        lock_owner.close()


def test_in_memory_database_still_initializes_each_connection(monkeypatch):
    calls = []
    original = db._initialize_schema

    def counted(conn):
        calls.append(1)
        return original(conn)

    monkeypatch.setattr(db, "_initialize_schema", counted)
    first = db.connect(":memory:")
    second = db.connect(":memory:")
    try:
        db.init_db(first)
        db.init_db(second)
    finally:
        first.close()
        second.close()

    assert len(calls) == 2
