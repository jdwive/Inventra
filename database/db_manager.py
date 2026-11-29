"""Database utilities - SQLite behind a small abstract base class."""

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, TypeVar
from contextlib import contextmanager
import pandas as pd

from config.settings import get_settings
from config.logger import get_logger

logger = get_logger(__name__)


def _log_sql(kind: str, sql: str, params: Optional[tuple]) -> None:
    """Log a DB access (context fetch) in one compact line."""
    flat = " ".join(sql.split())
    if len(flat) > 200:
        flat = flat[:200] + "..."
    logger.info(f"DB {kind}: {flat} | params={params or ()}")


T = TypeVar('T')


def get_db_path() -> Path:
    """Get the database path from settings."""
    return get_settings().db_path_resolved


class BaseDBManager(ABC):
    """Abstract base for ANY database backend, relational or not.

    Only the connection contract is universal. Query helpers live in
    SQLDBManager (SQL) because their shape (SQL string + params) doesn't
    apply to document stores like Mongo.
    """

    @staticmethod
    @abstractmethod
    def connect(db_path: Optional[Path] = None):
        """Return a raw driver connection/client. Subclass-specific."""
        raise NotImplementedError

    @classmethod
    @contextmanager
    def get_connection(cls, db_path: Optional[Path] = None):
        """Open a connection, always close it. No commit semantics here."""
        conn = cls.connect(db_path)
        try:
            yield conn
        finally:
            conn.close()


class SQLDBManager(BaseDBManager):
    """Shared logic for DB-API 2.0 (SQL) backends: SQLite, Postgres, etc.

    Assumes the driver exposes conn.execute(sql, params) and commit/rollback.
    """

    @classmethod
    @contextmanager
    def get_connection(cls, db_path: Optional[Path] = None):
        """Connection context manager with auto commit/rollback/close."""
        conn = cls.connect(db_path)
        try:
            yield conn
            conn.commit()
        except:
            conn.rollback()
            raise
        finally:
            conn.close()

    @classmethod
    def query(cls, sql: str, params: Optional[tuple] = None,
              db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Run SELECT, return list of dicts."""
        _log_sql("query", sql, params)
        with cls.get_connection(db_path) as conn:
            cursor = conn.execute(sql, params or ())
            columns = [c[0] for c in cursor.description] if cursor.description else []
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        logger.info(f"DB query -> {len(rows)} row(s)")
        return rows

    @classmethod
    def execute(cls, sql: str, params: Optional[tuple] = None,
                db_path: Optional[Path] = None) -> int:
        """Run INSERT/UPDATE/DELETE, return affected row count."""
        _log_sql("execute", sql, params)
        with cls.get_connection(db_path) as conn:
            rowcount = conn.execute(sql, params or ()).rowcount
        logger.info(f"DB execute -> {rowcount} row(s) affected")
        return rowcount

    @classmethod
    def to_dataframe(cls, sql: str, params: Optional[tuple] = None,
                     db_path: Optional[Path] = None) -> pd.DataFrame:
        """Run query, return DataFrame."""
        _log_sql("to_dataframe", sql, params)
        with cls.get_connection(db_path) as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        logger.info(f"DB to_dataframe -> {len(df)} row(s) x {len(df.columns)} col(s)")
        return df

    @classmethod
    def with_transaction(cls, func: Callable[[Any], T],
                         db_path: Optional[Path] = None) -> T:
        """Run func(conn) inside a transaction, return its result."""
        with cls.get_connection(db_path) as conn:
            return func(conn)


class SQLiteManager(SQLDBManager):
    """SQLite backend."""

    @staticmethod
    def connect(db_path: Optional[Path] = None):
        path = db_path or get_db_path()
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def execute_script(cls, script_path: Path, db_path: Optional[Path] = None) -> None:
        """Execute a SQL script file (SQLite-specific)."""
        script_content = Path(script_path).read_text()
        with cls.get_connection(db_path) as conn:
            conn.executescript(script_content)


# Back-compat module-level API (delegates to SQLiteManager).
get_connection = SQLiteManager.get_connection
query = SQLiteManager.query
execute = SQLiteManager.execute
to_dataframe = SQLiteManager.to_dataframe
execute_script = SQLiteManager.execute_script
with_transaction = SQLiteManager.with_transaction
