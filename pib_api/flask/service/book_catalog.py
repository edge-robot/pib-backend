"""Read-only, hash-checked EDU head book bundle (ADR D12).

The bundle lives outside Git in ``PIB_BOOK_CATALOG_DIR``::

    BUILD-INFO.json   from the book build; names the source commit
    SHA256SUMS.txt    from the book build; every listed file must match
    catalog.json      {"schemaVersion": 1, "variant": "EDU", "part": "head",
                       "sourceCommit": "...", "steps": ["id", ...],
                       "entries": [{"id","book","section","page","excerpt",
                                    "imageId"}],
                       "images": {"imageId": "images/file.png"}}
    CATALOG.sha256    sha256sum lines for catalog.json and every image

``catalog.json`` is written only after pages and pictures were checked by a
person; this module never derives or invents content.

A bundle is only taken when it is bound to a released state (ADR D12):

* its commit is listed in ``APPROVED_STEPS`` together with the step ids of that
  release (ids only, no book content). A bundle that merely agrees with itself
  is not enough;
* the build manifest covers BUILD-INFO.json and both EDU PDFs, and every
  listed file matches;
* every entry names one of the two known books;
* the steps equal the approved sequence, and when another snapshot is loaded
  its steps must stay an exact prefix (append only), so a stored step id never
  changes its meaning and nothing a builder confirmed disappears.

Pattern: immutable snapshot, swapped only after full validation. A broken
refresh keeps the previous snapshot and reports ``refreshFailed``. Callers that
need several facts (classify, then quote) hold one ``Snapshot`` and read
everything from it, never from ``current()`` twice.
"""

import hashlib
import json
import logging
import os
import threading
from typing import NamedTuple, Optional

CATALOG_DIR_ENV = "PIB_BOOK_CATALOG_DIR"
DEFAULT_CATALOG_DIR = "/data/books"
_CONTROL_FILES = (
    "catalog.json",
    "CATALOG.sha256",
    "BUILD-INFO.json",
    "SHA256SUMS.txt",
)
_ENTRY_TEXT_FIELDS = ("id", "book", "section", "excerpt")
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

#: Released book states: source commit -> approved step ids in order. A new
#: release is added here only after its pages and pictures were checked.
APPROVED_STEPS = {
    "cb0190d632a7343cd7069768cf8d890372907e89": (
        "print-head-A01-face",
        "print-head-A03-face-plate",
        "print-head-A04-L-side-left",
        "print-head-A04-R-side-right",
        "print-head-A05-mic-array-insert",
        "print-head-A06-mic-array-knob",
        "print-neck-A02-face-neck-clamp",
        "wiring-neck-bricklet-2",
        "wiring-servo-pin-map",
        "wiring-power-supply-in-pib",
    ),
}
#: The two EDU books an entry may cite, and the manifest line each one needs.
BOOK_FILES = {
    "print-book": "pib5_Edu_Print_Book.pdf",
    "wiring-book": "pib5_Edu_Wiring_Book.pdf",
}
_REQUIRED_MANIFEST = ("BUILD-INFO.json", *BOOK_FILES.values())


class CatalogError(Exception):
    """The bundle cannot be trusted. The message is a fixed code."""


class Snapshot(NamedTuple):
    source_commit: str
    steps: tuple
    entries: dict
    images: dict  # imageId -> (bytes, mime type)

    def lookup(self, entry_id: str):
        """``(status, entry)`` from this snapshot only; status is found or unknown."""
        entry = self.entries.get(entry_id)
        if entry is None:
            return "unknown", None
        return "found", dict(entry)


def _read(root: str, name: str) -> bytes:
    path = os.path.realpath(os.path.join(root, name))
    if not path.startswith(os.path.realpath(root) + os.sep):
        raise CatalogError("path_outside_bundle")
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise CatalogError("file_missing") from exc


def _checksums(root: str, name: str) -> dict:
    sums = {}
    for line in _read(root, name).decode("utf-8").splitlines():
        if line.strip():
            digest, _, listed = line.strip().partition(" ")
            sums[listed.strip().lstrip("*").removeprefix("./")] = digest.lower()
    if not sums:
        raise CatalogError("checksums_empty")
    return sums


def _verified(root: str, sums: dict, name: str) -> bytes:
    data = _read(root, name)
    if sums.get(name) != hashlib.sha256(data).hexdigest():
        raise CatalogError("checksum_mismatch")
    return data


def load_snapshot(root: str, previous: Optional[Snapshot] = None) -> Snapshot:
    """Validate the whole bundle under ``root``; raises CatalogError.

    ``previous`` is the snapshot being replaced, if any: the new steps must
    extend its steps without removing or reordering one.
    """
    try:
        build_sums = _checksums(root, "SHA256SUMS.txt")
        # A partial list of hashes is not a check: the manifest must cover the
        # build record and both EDU books, not just whatever it happens to name.
        if any(name not in build_sums for name in _REQUIRED_MANIFEST):
            raise CatalogError("manifest_incomplete")
        for name in build_sums:
            _verified(root, build_sums, name)
        build_info = json.loads(_read(root, "BUILD-INFO.json"))
        own_sums = _checksums(root, "CATALOG.sha256")
        catalog = json.loads(_verified(root, own_sums, "catalog.json"))

        if (
            catalog["schemaVersion"] != 1
            or catalog["variant"] != "EDU"
            or catalog["part"] != "head"
        ):
            raise CatalogError("wrong_catalog_variant")
        commit = catalog["sourceCommit"]
        # scripts/build_books.py records {"source": {"commit", "dirty"}}.
        source = build_info["source"]
        if not commit or source["commit"] != commit or source["dirty"] is not False:
            raise CatalogError("source_commit_mismatch")
        approved = APPROVED_STEPS.get(commit)
        if approved is None:
            raise CatalogError("commit_not_approved")
        built_books = build_info["books"]
        if not isinstance(built_books, list) or any(
            book not in built_books for book in BOOK_FILES
        ):
            raise CatalogError("books_not_built")

        images = {}
        for image_id, name in catalog["images"].items():
            mime = _IMAGE_TYPES.get(os.path.splitext(name)[1].lower())
            if mime is None:
                raise CatalogError("image_type")
            images[image_id] = (_verified(root, own_sums, name), mime)

        entries = {}
        for entry in catalog["entries"]:
            if any(
                not isinstance(entry[key], str) or not entry[key].strip()
                for key in _ENTRY_TEXT_FIELDS
            ):
                raise CatalogError("entry_text")
            if entry["book"] not in BOOK_FILES:
                raise CatalogError("entry_book")
            if type(entry["page"]) is not int or entry["page"] < 1:
                raise CatalogError("entry_page")
            if entry["imageId"] is not None and entry["imageId"] not in images:
                raise CatalogError("entry_image")
            if entry["id"] in entries:
                raise CatalogError("entry_duplicate")
            entries[entry["id"]] = {
                key: entry[key] for key in (*_ENTRY_TEXT_FIELDS, "page", "imageId")
            }

        steps = tuple(catalog["steps"])
        if not steps or len(set(steps)) != len(steps):
            raise CatalogError("steps_invalid")
        if any(step not in entries for step in steps):
            raise CatalogError("step_unknown")
        if steps != tuple(approved):
            raise CatalogError("steps_not_approved")
        if previous is not None and steps[: len(previous.steps)] != previous.steps:
            raise CatalogError("steps_incompatible")
        return Snapshot(commit, steps, entries, images)
    except CatalogError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CatalogError("bundle_malformed") from exc


class BookCatalog:
    """Cached access to the current snapshot."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stamp = None
        self._root = None
        self._snapshot: Optional[Snapshot] = None
        self._error: Optional[str] = None

    def current(self):
        """``(snapshot or None, error code or None)`` for the configured bundle."""
        configured = os.environ.get(CATALOG_DIR_ENV) or DEFAULT_CATALOG_DIR
        root = os.path.realpath(configured)
        stamp = [root]
        for name in _CONTROL_FILES:
            try:
                info = os.stat(os.path.join(root, name))
                stamp.append((info.st_mtime_ns, info.st_size, info.st_ino))
            except OSError:
                stamp.append(None)
        with self._lock:
            if configured != self._root:
                # Another bundle location: nothing of the old one carries over.
                self._root, self._snapshot, self._stamp = configured, None, None
            if stamp != self._stamp:
                self._stamp = stamp
                try:
                    self._snapshot = load_snapshot(root, self._snapshot)
                    self._error = None
                except CatalogError as exc:
                    logging.error("book catalog rejected: %s", exc)
                    self._error = (
                        "refreshFailed" if self._snapshot else "bookUnavailable"
                    )
            return self._snapshot, self._error

    def lookup(self, entry_id: str):
        """``(status, entry)``; status is found, unknown or unavailable.

        Reads the current snapshot once. A caller that also quotes its commit
        must use ``Snapshot.lookup`` on the snapshot it already holds.
        """
        snapshot, _ = self.current()
        if snapshot is None:
            return "unavailable", None
        return snapshot.lookup(entry_id)


catalog = BookCatalog()
