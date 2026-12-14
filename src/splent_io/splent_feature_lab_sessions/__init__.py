"""lab_sessions: what runs on a machine while a booking is on, and the way
in from the browser.

While a confirmed booking is on, its machine runs a JupyterLab for its owner
and, for a model booking, the model behind an OpenAI-compatible API. An
agent on each machine (``agent/spark_sessions.py``) asks the portal what
should run and reports how it goes. The portal's gateway (``gateway/``)
forwards ``/console/<id>/`` and ``/v1/`` to the machine only while the
booking is on and only for its owner, so nobody reaches a machine directly
and nobody needs SSH. Everything stops when the booking ends.
"""

from splent_framework.blueprints.base_blueprint import create_blueprint
from flask_babel import lazy_gettext as _l
from splent_framework.hooks.template_hooks import register_template_hook
from splent_framework.nav.menu_registry import register_menu_item, register_menu_section
from splent_framework.services.service_locator import register_service

from splent_io.splent_feature_lab_sessions.services import LabSessionService

lab_sessions_bp = create_blueprint(__name__)


def init_feature(app):
    register_service(app, "LabSessionService", LabSessionService)
    from splent_io.splent_feature_reservations import register_cached_models

    from splent_io.splent_feature_lab_sessions.services import cached_names

    # The machines' agents say what they have downloaded: the booking form
    # marks those models, which start without a download.
    register_cached_models(cached_names)
    # And how long each model took to start: the form says it, roughly.
    from splent_io.splent_feature_reservations import registry

    if hasattr(registry, "register_start_times"):
        from splent_io.splent_feature_lab_sessions.services import start_times

        registry.register_start_times(start_times)
    if hasattr(registry, "register_start_estimator"):
        # And what a model not started yet (or not downloaded) will take.
        from splent_io.splent_feature_lab_sessions.services import start_estimates

        registry.register_start_estimator(start_estimates)
    if hasattr(registry, "register_model_nodes"):
        # A model is booked only where a runtime can serve it (what each
        # machine's runtimes know, as its agent read them from the images).
        from splent_io.splent_feature_lab_sessions.services import servable_nodes

        registry.register_model_nodes(servable_nodes)
    if hasattr(registry, "register_memory_floor"):
        # A notebook that is on gets less memory only down to what it uses.
        from splent_io.splent_feature_lab_sessions.services import memory_floor

        registry.register_memory_floor(memory_floor)
    from splent_io.splent_feature_lab_sessions.hooks import machine_images, navbar_chip

    register_template_hook("layout.navbar.items", navbar_chip, order=90)
    # The images each machine runs sessions with, in its technical sheet.
    register_template_hook("node_monitor.machine.specs", machine_images, order=50)
    # In «My space», right after «My bookings»: the way in to the booking
    # that is on now. reservations registers the same section.
    register_menu_section("mine", _l("My space"), 150)
    register_menu_item(
        "lab_sessions_mine",
        _l("My sessions"),
        endpoint="lab_sessions.mine",
        icon="terminal",
        section="mine",
        order=20,
        match="lab_sessions.",
    )
    # What went wrong on the machines, with how many the admin has not seen.
    register_menu_item(
        "lab_sessions_incidents",
        _l("Incidents"),
        endpoint="lab_sessions.admin_incidents",
        icon="alert-triangle",
        section="admin",
        order=18,
        badge=_unreviewed,
        match="lab_sessions.admin_incidents",
    )

    # Who used the machines, for what and how busy they were.
    register_menu_item(
        "lab_sessions_usage",
        _l("Usage"),
        endpoint="lab_sessions.admin_usage",
        icon="bar-chart-2",
        section="admin",
        order=19,
        match="lab_sessions.admin_usage",
    )


def _unreviewed():
    from splent_io.splent_feature_lab_sessions.services import unreviewed_incidents

    return unreviewed_incidents()


def inject_context_vars(app):
    from splent_io.splent_feature_lab_sessions.hooks import row_entry

    return {"row_entry": row_entry}
