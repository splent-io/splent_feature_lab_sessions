from splent_framework.blueprints.base_blueprint import create_blueprint
from splent_framework.services.service_locator import register_service

from splent_io.splent_feature_lab_sessions.services import LabSessionsService

lab_sessions_bp = create_blueprint(__name__)


def init_feature(app):
    register_service(app, "LabSessionsService", LabSessionsService)


def inject_context_vars(app):
    return {}
