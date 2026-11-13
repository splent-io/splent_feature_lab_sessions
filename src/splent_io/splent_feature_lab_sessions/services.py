from splent_io.splent_feature_lab_sessions.repositories import LabSessionsRepository
from splent_framework.services.BaseService import BaseService


class LabSessionsService(BaseService):
    def __init__(self):
        super().__init__(LabSessionsRepository())
