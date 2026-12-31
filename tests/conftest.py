import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

URL = os.environ.get("SLUICE_TEST_URL", "postgresql://sluice:sluice@127.0.0.1:54329/sluice")


@pytest.fixture
def url() -> Iterator[str]:
    """A database URL whose tables only this test sees."""
    schema = f"test_{uuid.uuid4().hex[:12]}"
    try:
        db = psycopg.connect(URL, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.fail("these tests need Postgres; start it with `docker compose up -d --wait`")
    with db:
        db.execute(f"create schema {schema}")  # type: ignore[call-overload]
        yield f"{URL}?options=-csearch_path%3D{schema}"
        db.execute(f"drop schema {schema} cascade")  # type: ignore[call-overload]
