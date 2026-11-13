from splent_framework.repositories.BaseRepository import BaseRepository

from splent_io.splent_feature_lab_sessions.models import LabSession


class LabSessionRepository(BaseRepository):
    def __init__(self):
        super().__init__(LabSession)
