from splent_framework.db import db
from splent_framework.repositories.BaseRepository import BaseRepository

from splent_io.splent_feature_lab_sessions.models import (
    CachedModel,
    LabIncident,
    LabSession,
    ModelInstall,
    NodeImage,
    NodeRuntime,
    SavedSession,
    SessionResume,
    StartTime,
)
from splent_io.splent_feature_reservations.models import (
    CONFIRMED,
    LIVE,
    MODE_MODEL,
    Reservation,
)


class LabSessionRepository(BaseRepository):
    """The sessions, the homes kept from them and the ones that continue
    another: each under the id of its booking."""

    def __init__(self):
        super().__init__(LabSession)

    def used_at(self, reservation_ids) -> dict:
        """When the owner of each first went in, None if they have not."""
        return dict(
            db.session.query(LabSession.reservation_id, LabSession.used_at)
            .filter(LabSession.reservation_id.in_(reservation_ids))
            .all()
        )

    def mark_used(self, reservation_id: int, moment) -> None:
        LabSession.query.filter(
            LabSession.reservation_id == reservation_id,
            LabSession.used_at.is_(None),
        ).update({"used_at": moment}, synchronize_session=False)

    def claim_ready(self, reservation_id: int, moment) -> bool:
        """Note that its owner is told it is ready, unless they were: of
        several workers at once, True for one."""
        won = LabSession.query.filter(
            LabSession.reservation_id == reservation_id,
            LabSession.ready_told_at.is_(None),
        ).update({"ready_told_at": moment}, synchronize_session=False)
        return won == 1

    def claim_ending(self, reservation_id: int, end) -> bool:
        """The same for being told that it finishes at ``end``."""
        won = LabSession.query.filter(
            LabSession.reservation_id == reservation_id,
            db.or_(
                LabSession.ending_told_for.is_(None),
                LabSession.ending_told_for != end,
            ),
        ).update({"ending_told_for": end}, synchronize_session=False)
        return won == 1

    def saved(self, reservation_id: int) -> SavedSession | None:
        return db.session.get(SavedSession, reservation_id)

    def saved_among(self, reservation_ids) -> list[SavedSession]:
        return SavedSession.query.filter(
            SavedSession.reservation_id.in_(reservation_ids)
        ).all()

    def resume(self, reservation_id: int) -> SessionResume | None:
        return db.session.get(SessionResume, reservation_id)

    def resumes_among(self, reservation_ids) -> list[SessionResume]:
        return SessionResume.query.filter(
            SessionResume.reservation_id.in_(reservation_ids)
        ).all()


class BookingRepository(BaseRepository):
    def __init__(self):
        super().__init__(Reservation)

    def on_at(self, moment) -> list[Reservation]:
        """The confirmed ones that are on, oldest first."""
        return (
            Reservation.query.filter(
                Reservation.status == CONFIRMED,
                Reservation.start <= moment,
                Reservation.end > moment,
            )
            .order_by(Reservation.start, Reservation.id)
            .all()
        )

    def started_of(self, user_id: int, moment, limit: int) -> list[Reservation]:
        """The person's confirmed ones that have started, newest first."""
        return (
            Reservation.query.filter(
                Reservation.user_id == user_id,
                Reservation.status == CONFIRMED,
                Reservation.start <= moment,
            )
            .order_by(Reservation.start.desc(), Reservation.id.desc())
            .limit(limit)
            .all()
        )

    def confirmed_between(self, since, until) -> list[Reservation]:
        """Those with any part in the period, oldest first."""
        return (
            Reservation.query.filter(
                Reservation.status == CONFIRMED,
                Reservation.start < until,
                Reservation.end > since,
            )
            .order_by(Reservation.start, Reservation.id)
            .all()
        )

    def of_models_between(self, since, until) -> list[Reservation]:
        """The live ones of a model, the soonest first."""
        return (
            Reservation.query.filter(
                Reservation.status.in_(LIVE),
                Reservation.mode == MODE_MODEL,
                Reservation.end > since,
                Reservation.start < until,
            )
            .order_by(Reservation.start, Reservation.id)
            .all()
        )


class NodeRepository(BaseRepository):
    """What the machines' agents say of them: rows by machine and name."""

    def of_node(self, node: int) -> list:
        return self.model.query.filter_by(node=node).all()


class CachedModelRepository(NodeRepository):
    def __init__(self):
        super().__init__(CachedModel)

    def in_node_order(self) -> list[CachedModel]:
        return CachedModel.query.order_by(CachedModel.node).all()


class StartTimeRepository(NodeRepository):
    def __init__(self):
        super().__init__(StartTime)

    def of_every_node(self) -> list[StartTime]:
        return StartTime.query.all()


class NodeImageRepository(NodeRepository):
    def __init__(self):
        super().__init__(NodeImage)

    def in_kind_order(self, node: int) -> list[NodeImage]:
        return NodeImage.query.filter_by(node=node).order_by(NodeImage.kind).all()


class NodeRuntimeRepository(NodeRepository):
    def __init__(self):
        super().__init__(NodeRuntime)

    def in_agent_order(self, node: int) -> list[NodeRuntime]:
        return (
            NodeRuntime.query.filter_by(node=node).order_by(NodeRuntime.position).all()
        )


class ModelInstallRepository(NodeRepository):
    def __init__(self):
        super().__init__(ModelInstall)

    def in_name_order(self, node: int) -> list[ModelInstall]:
        return ModelInstall.query.filter_by(node=node).order_by(ModelInstall.name).all()


class LabIncidentRepository(BaseRepository):
    def __init__(self):
        super().__init__(LabIncident)

    def latest(self, limit: int) -> list[LabIncident]:
        return (
            LabIncident.query.order_by(LabIncident.at.desc(), LabIncident.id.desc())
            .limit(limit)
            .all()
        )

    def how_many_unreviewed(self) -> int:
        return LabIncident.query.filter(LabIncident.reviewed_at.is_(None)).count()

    def review_all(self, moment) -> int:
        """Mark those not reviewed yet; returns how many they were."""
        return LabIncident.query.filter(LabIncident.reviewed_at.is_(None)).update(
            {LabIncident.reviewed_at: moment}, synchronize_session=False
        )

    def delete_before(self, moment) -> None:
        LabIncident.query.filter(LabIncident.at < moment).delete(
            synchronize_session=False
        )
