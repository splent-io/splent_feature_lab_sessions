from splent_io.splent_feature_lab_sessions.models import LabSessions
from splent_framework.repositories.BaseRepository import BaseRepository


class LabSessionsRepository(BaseRepository):
    def __init__(self):
        super().__init__(LabSessions)
