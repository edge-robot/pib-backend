"""The single build-progress record (ADR D11).

No row: the build has not started. Row with both values NULL: started. Otherwise
``step`` is the last confirmed catalogue id and ``date`` its UTC day. Nothing
else about the builder is stored.
"""

from app.app import db

#: The one and only primary key: a second project cannot be inserted.
PROGRESS_ID = 1


class BuildProgress(db.Model):

    __tablename__ = "build_progress"
    __table_args__ = (db.CheckConstraint("id = 1", name="ck_build_progress_single"),)

    id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    step = db.Column(db.String(255), nullable=True)
    date = db.Column(db.String(10), nullable=True)
