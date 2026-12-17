"""The one read/write path for build progress (ADR D11).

The view's HTTP endpoints and Bob's chat turns both call ``read``, ``start`` and
``confirm``. Every call reads the database again; nothing is cached.

Pattern: repository plus compare-and-swap, so of two concurrent confirmations
of the same step exactly one writes.
"""

import datetime
import logging
from typing import Optional

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.app import db
from model.build_progress_model import PROGRESS_ID, BuildProgress
from service import bob_service
from service.book_catalog import catalog

PROJECT = "EDU/head"


class StaleState(Exception):
    """The caller acted on a progress that is no longer current."""


class WriteFailed(Exception):
    """The record could not be written; nothing changed."""


class BookMissing(Exception):
    """Without a verified book there is no known next step to confirm."""


def _error(component: str, code: str) -> dict:
    return {"component": component, "code": code}


class BuildProgressRepository:
    """Transactional access to the single record."""

    def get(self) -> Optional[tuple]:
        """``(step, date)``, or None when the build has not started."""
        db.session.expire_all()
        row = db.session.get(BuildProgress, PROGRESS_ID)
        return None if row is None else (row.step, row.date)

    def start(self) -> None:
        self._write(
            "INSERT OR IGNORE INTO build_progress (id, step, date) "
            "VALUES (:id, NULL, NULL)",
            {},
        )

    def advance(self, expected: Optional[str], step: str, date: str) -> None:
        changed = self._write(
            "UPDATE build_progress SET step = :step, date = :date "
            "WHERE id = :id AND step IS :expected",
            {"expected": expected, "step": step, "date": date},
        )
        if changed != 1:
            raise StaleState()

    def _write(self, statement: str, values: dict) -> int:
        try:
            result = db.session.execute(text(statement), {"id": PROGRESS_ID, **values})
            db.session.commit()
            return result.rowcount
        except SQLAlchemyError as exc:
            db.session.rollback()
            logging.error("build progress write failed: %s", type(exc).__name__)
            raise WriteFailed() from exc


class BuildService:

    def __init__(self, repository: Optional[BuildProgressRepository] = None):
        self.repository = repository or BuildProgressRepository()

    def read(
        self, bob_error_override: Optional[str] = None, held: Optional[tuple] = None
    ) -> dict:
        """The state document; a failing component is named in ``errors``.

        ``bob_error_override`` carries the concrete reason a provisioning
        attempt just failed with, instead of the generic "not created".
        ``held`` is a ``(snapshot, error)`` pair the caller already took from
        ``catalog.current()``, so one chat turn quotes one book state.
        """
        errors = []
        snapshot, book_error = held if held is not None else catalog.current()
        if book_error:
            errors.append(_error("book", book_error))
        try:
            bob_id, bob_error = bob_service.bob_status()
        except Exception as exc:  # noqa: BLE001 - one component, not the document
            logging.error("bob status failed: %s", type(exc).__name__)
            bob_id, bob_error = None, "readFailed"
        if bob_error:
            errors.append(_error("bob", bob_error_override or bob_error))

        started, last, following = None, None, None
        try:
            record = self.repository.get()
            started = record is not None
        except SQLAlchemyError:
            db.session.rollback()
            record = None
            errors.append(_error("progress", "readFailed"))
        if record is not None and snapshot is not None:
            step, date = record
            try:
                index = self._confirmed_index(snapshot, step, date)
            except ValueError:
                errors.append(_error("progress", "invalidRecord"))
            else:
                if index >= 0:
                    last = self._card(snapshot, index, date)
                if index + 1 < len(snapshot.steps):
                    following = self._card(snapshot, index + 1)
        return {
            "project": PROJECT,
            "started": started,
            "last": last,
            "next": following,
            "sourceCommit": snapshot.source_commit if snapshot else None,
            "bobId": bob_id,
            "errors": errors,
        }

    def start(self) -> dict:
        """Start the build; repeating it changes nothing."""
        self.repository.start()
        return self.read()

    def confirm(self, expected_step: Optional[str], step: str) -> dict:
        """Confirm ``step``, the successor of ``expected_step`` (the last confirmed)."""
        snapshot, _ = catalog.current()
        if snapshot is None:
            raise BookMissing()
        record = self.repository.get()
        if record is None or record[0] != expected_step:
            raise StaleState()
        try:
            index = self._confirmed_index(snapshot, *record)
        except ValueError as exc:
            raise StaleState() from exc
        if index + 1 >= len(snapshot.steps) or snapshot.steps[index + 1] != step:
            raise StaleState()
        today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        self.repository.advance(expected_step, step, today)
        return self.read()

    @staticmethod
    def _confirmed_index(snapshot, step, date) -> int:
        """Position of the last confirmed step, -1 for none; ValueError if damaged."""
        if step is None and date is None:
            return -1
        datetime.date.fromisoformat(date or "")
        return snapshot.steps.index(step)

    @staticmethod
    def _card(snapshot, index: int, date: Optional[str] = None) -> dict:
        card = dict(snapshot.entries[snapshot.steps[index]])
        card["number"] = index + 1
        card["date"] = date
        return card


build_service = BuildService()
