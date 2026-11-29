"""SQLAlchemy 2.0 ORM models + a thin manager for one-liner CRUD.

Coexists with the raw-SQL API in db_manager.py. Complex JOIN/aggregate
queries stay on raw SQL (services/*); use the ORM here for simple
per-table create/read/update/delete.

Where the app uses the ORM (compare each with its raw-SQL neighbour):
  - services/ticket_manager.py : create_reorder_ticket  (INSERT, id via flush)
  - services/ticket_manager.py : update_ticket_status   (UPDATE + model validation)
  - agents/report_agent.py     : get_inventory_by_region (SELECT ... WHERE ... ORDER BY)
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, Optional, Type, TypeVar

from sqlalchemy import create_engine, text, String, Integer, Float, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker, Session, validates

from config.settings import get_settings


class Base(DeclarativeBase):
    def to_dict(self) -> Dict[str, Any]:
        """Row as a plain dict, same shape db_manager.query() returns."""
        return {a.key: getattr(self, a.key) for a in self.__mapper__.column_attrs}


class Inventory(Base):
    __tablename__ = "inventory"
    sku: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[Optional[str]] = mapped_column(String)
    category: Mapped[Optional[str]] = mapped_column(String, index=True)
    region: Mapped[Optional[str]] = mapped_column(String, index=True)
    qty: Mapped[Optional[int]] = mapped_column(Integer)
    reorder_threshold: Mapped[Optional[int]] = mapped_column(Integer)
    unit_cost: Mapped[Optional[float]] = mapped_column(Float)
    vendor_id: Mapped[Optional[str]] = mapped_column(String, index=True)


TICKET_STATUSES = ("pending", "approved", "rejected", "completed")
TICKET_PRIORITIES = ("low", "medium", "high")


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[Optional[str]] = mapped_column(String, index=True)
    reason: Mapped[Optional[str]] = mapped_column(Text)
    recommended_qty: Mapped[Optional[int]] = mapped_column(Integer)
    vendor_id: Mapped[Optional[str]] = mapped_column(String, index=True)
    priority: Mapped[Optional[str]] = mapped_column(String, default="medium")
    status: Mapped[Optional[str]] = mapped_column(String, default="pending", index=True)
    # Same format as SQLite's datetime('now') so raw-SQL and ORM rows sort together.
    created_at: Mapped[Optional[str]] = mapped_column(
        String, default=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))

    # Business rule lives on the model: EVERY write path (UI, MCP, agents) gets it.
    # Raw SQL would happily store status='shiped'.
    @validates("status", "priority")
    def _check_allowed(self, key: str, value: str) -> str:
        allowed = TICKET_STATUSES if key == "status" else TICKET_PRIORITIES
        if value not in allowed:
            raise ValueError(f"invalid {key} {value!r}; allowed: {', '.join(allowed)}")
        return value


# Global engine, built from settings.sqlalchemy_url — works for SQLite,
# Postgres, MySQL, etc. Set DATABASE_URL in .env to switch backends.
_engine = None
_Session: Optional[sessionmaker] = None


def get_engine():
    """Lazily build (once) and return the shared engine."""
    global _engine
    if _engine is None:
        url = get_settings().sqlalchemy_url
        is_sqlite = url.startswith("sqlite")
        # SQLite: allow cross-thread use. Server DBs: pre-ping dead pooled
        # connections and recycle hourly to survive server-side timeouts.
        kwargs = (
            {"connect_args": {"check_same_thread": False}}
            if is_sqlite
            else {"pool_pre_ping": True, "pool_recycle": 3600}
        )
        _engine = create_engine(url, **kwargs)
        if is_sqlite:
            # WAL = concurrent reads during a write; big win for this app's
            # read-heavy services running alongside ticket/forecast writes.
            with _engine.begin() as conn:
                conn.execute(text("PRAGMA journal_mode=WAL"))
    return _engine


def _get_session_factory() -> Session:
    global _Session
    if _Session is None:
        # expire_on_commit=False: attributes stay usable after the session
        # closes, so callers read obj.field without a re-SELECT and without
        # us hand-expunging every returned object.
        _Session = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _Session()


M = TypeVar("M", bound=Base)


class ORMManager:
    """One-liner CRUD over any model. Session per call, auto commit/rollback.

    Uses expire_on_commit=False, so returned objects stay readable after the
    session closes — no per-object expunge/refresh needed.
    """

    @staticmethod
    @contextmanager
    def session() -> Generator[Session, None, None]:
        s = _get_session_factory()
        try:
            yield s
            s.commit()
        except:
            s.rollback()
            raise
        finally:
            s.close()

    @classmethod
    def add(cls, obj: M) -> M:
        """Insert one row, return it (with generated id)."""
        with cls.session() as s:
            s.add(obj)
            s.flush()  # populates autoincrement id before commit
            return obj

    @classmethod
    def update(cls, model: Type[M], pk, **values) -> Optional[M]:
        """Update row by pk, return updated object."""
        with cls.session() as s:
            obj = s.get(model, pk)
            if obj is None:
                return None
            for k, v in values.items():
                setattr(obj, k, v)
            s.flush()
            return obj
