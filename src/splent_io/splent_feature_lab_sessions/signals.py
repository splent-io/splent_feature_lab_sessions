"""Signals of the lab_sessions feature.

``lab-incident``
    Sent after the incidents a machine's agent reported are committed, with
    ``incidents``, the LabIncident rows. Nothing to write: a receiver tells
    someone (the alerts feature mails the administrators).
"""

from splent_framework.signals.signal_utils import define_signal

lab_incident = define_signal("lab-incident", "splent_feature_lab_sessions")
