"""What each machine's agent last said about the session of a booking.

A session is what runs on a machine while a booking is on: the model (for a
model booking) and the JupyterLab its owner opens in the browser. The
booking says what should run; this row says what is actually running.
"""

from sqlalchemy.dialects.mysql import MEDIUMTEXT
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
    #: How far the model's start is (0-99) and the seconds it should still
    #: take, as the agent guesses them; None when it cannot tell.
    progress = db.Column(db.SmallInteger, nullable=True)
    eta = db.Column(db.Integer, nullable=True)
    updated_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    #: When its owner was told it is ready, and for which end they were told
    #: it is about to finish (an extended booking is told again).
    ready_told_at = db.Column(db.DateTime, nullable=True)
    ending_told_for = db.Column(db.DateTime, nullable=True)
    #: The first time its owner went in (console, API or chat).
    used_at = db.Column(db.DateTime, nullable=True)
    #: What a running notebook uses, in RAM and on the GPU, and the memory
    #: its container has, in MiB; None while the agent has not said it.
    memory_used_mb = db.Column(db.Integer, nullable=True)
    gpu_memory_mb = db.Column(db.Integer, nullable=True)
    memory_limit_mb = db.Column(db.Integer, nullable=True)

    reservation = db.relationship("Reservation")

    def __repr__(self):
        return f"LabSession<{self.reservation_id} model={self.model_state} console={self.console_state}>"


class CachedModel(db.Model):
    """A model whose download is complete in a machine's shared cache, as
    its agent last listed them: a booking of it starts without downloading."""

    __tablename__ = "lab_cached_model"

    node = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), primary_key=True)
    seen_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    #: The GiB of its weights, as the agent measured them (None until it says).
    gib = db.Column(db.Float, nullable=True)

    def __repr__(self):
        return f"CachedModel<{self.node} {self.name}>"


class StartTime(db.Model):
    """How long a model took to start on a machine the last time, as its
    agent keeps it: from the disk, or (``first``) downloading it first. With
    the size of its weights, what any other model would take is worked out.
    The booking form shows it."""

    __tablename__ = "lab_start_time"

    node = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), primary_key=True)
    first = db.Column(db.Boolean, primary_key=True, default=False)
    seconds = db.Column(db.Integer, nullable=False)
    gib = db.Column(db.Float, nullable=True)

    def __repr__(self):
        return f"StartTime<{self.node} {self.name} {'first ' if self.first else ''}{self.seconds}>"


class NodeRuntime(db.Model):
    """A model server a machine runs (vLLM, llama.cpp...), in the order the
    agent tries them, with what its image can serve (``capabilities``, JSON:
    the architectures it knows...) as the agent read it from the image: a
    model is booked only where one of them can serve it."""

    __tablename__ = "lab_node_runtime"

    node = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(40), primary_key=True)
    position = db.Column(db.Integer, nullable=False, default=0)
    family = db.Column(db.String(20), nullable=False)
    serves = db.Column(db.String(20), nullable=False)
    label = db.Column(db.String(100), nullable=False, default="")
    image = db.Column(db.String(300), nullable=False)
    version = db.Column(db.String(60), nullable=True)
    capabilities = db.Column(
        db.Text().with_variant(MEDIUMTEXT(), "mysql"), nullable=True
    )
    seen_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def __repr__(self):
        return f"NodeRuntime<{self.node} {self.name} {self.version}>"


class ModelInstall(db.Model):
    """A model a machine is installing (copying from another machine or
    downloading from the Hub), or could not, as its agent last said."""

    __tablename__ = "lab_model_install"

    node = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), primary_key=True)
    state = db.Column(db.String(20), nullable=False)
    done = db.Column(db.BigInteger, nullable=False, default=0)
    total = db.Column(db.BigInteger, nullable=False, default=0)
    source = db.Column(db.String(100), nullable=False, default="")
    error = db.Column(db.String(300), nullable=False, default="")
    seen_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def __repr__(self):
        return f"ModelInstall<{self.node} {self.name} {self.state}>"


class NodeImage(db.Model):
    """An image a machine runs sessions with (``kind``: lab, or a runtime's
    name such as vllm, vllm_next, llama), as its agent last said: for the
    technical sheet."""

    __tablename__ = "lab_node_image"

    node = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(20), primary_key=True)
    image = db.Column(db.String(300), nullable=False)
    seen_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def __repr__(self):
        return f"NodeImage<{self.node} {self.kind} {self.image}>"


class SavedSession(db.Model):
    """A session whose home its agent kept in the owner's storage when it
    ended (``folder``, relative to it): it can be continued."""

    __tablename__ = "lab_saved_session"

    reservation_id = db.Column(
        db.Integer,
        db.ForeignKey("reservation.id", ondelete="CASCADE"),
        primary_key=True,
    )
    folder = db.Column(db.String(120), nullable=False)
    saved_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def __repr__(self):
        return f"SavedSession<{self.reservation_id} {self.folder}>"


class SessionResume(db.Model):
    """A booking that continues an earlier session: its home starts with the
    files kept from ``from_id``."""

    __tablename__ = "lab_session_resume"

    reservation_id = db.Column(
        db.Integer,
        db.ForeignKey("reservation.id", ondelete="CASCADE"),
        primary_key=True,
    )
    from_id = db.Column(db.Integer, nullable=False)

    def __repr__(self):
        return f"SessionResume<{self.reservation_id} from {self.from_id}>"


#: What went wrong, as the agents name it.
INCIDENT_KINDS = (
    "model",  # the model's server died while starting or running
    "slow_load",  # the fast load failed and the model was loaded plainly
    "start",  # docker could not start a container
    "save",  # the home could not be kept in the owner's storage
    "reshard",  # a big model could not be rewritten in small files
    "agent",  # the agent itself failed a round
    "mining",  # a lab ran a miner or talked to a mining pool; it was killed
    "gpu",  # the GPU ran flat out for long with no code session
    "unsupported",  # no runtime on the machine can serve a model
    "install",  # a model could not be installed (copied or downloaded)
    "runtime",  # what a runtime's image serves could not be read
)


class LabIncident(db.Model):
    """Something that went wrong on a machine, as its agent reported it, for
    the admin to look at. Kept after the booking is gone (no foreign key)."""

    __tablename__ = "lab_incident"

    id = db.Column(db.Integer, primary_key=True)
    at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)
    node = db.Column(db.Integer, nullable=False)
    kind = db.Column(db.String(20), nullable=False)
    reservation_id = db.Column(db.Integer, nullable=True)
    #: Who had the booking, as it was then.
    email = db.Column(db.String(256), nullable=True)
    model = db.Column(db.String(200), nullable=True)
    summary = db.Column(db.String(300), nullable=False, default="")
    #: The last lines of the log, if any.
    detail = db.Column(db.Text, nullable=False, default="")
    reviewed_at = db.Column(db.DateTime, nullable=True, index=True)

    def __repr__(self):
        return f"LabIncident<{self.id} {self.node} {self.kind}>"
