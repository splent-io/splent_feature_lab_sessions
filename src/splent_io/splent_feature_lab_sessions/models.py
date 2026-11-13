"""What each machine's agent last said about the session of a booking.

A session is what runs on a machine while a booking is on: the model (for a
model booking) and the JupyterLab its owner opens in the browser. The
booking says what should run; this row says what is actually running.
"""

from splent_framework.db import db

from splent_io.splent_feature_auth.models import utcnow

STARTING = "starting"
READY = "ready"
FAILED = "failed"
#: States of each part (model, console) as the agent reports them.
STATES = (STARTING, READY, FAILED)


class LabSession(db.Model):
    __tablename__ = "lab_session"

    reservation_id = db.Column(
        db.Integer,
        db.ForeignKey("reservation.id", ondelete="CASCADE"),
        primary_key=True,
    )
    node = db.Column(db.Integer, nullable=False)
    #: None for a booking that runs no model (code on the GPU).
    model_state = db.Column(db.String(10), nullable=True)
    console_state = db.Column(db.String(10), nullable=False, default=STARTING)
    #: The last thing the model's server said while it was not ready yet.
    detail = db.Column(db.String(300), nullable=False, default="")
    updated_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    reservation = db.relationship("Reservation")

    def __repr__(self):
        return f"LabSession<{self.reservation_id} model={self.model_state} console={self.console_state}>"
