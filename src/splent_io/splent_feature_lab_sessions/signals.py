"""Signals of the lab_sessions feature. A receiver tells someone; nothing
to write.

``lab-incident``
    Sent after the incidents a machine's agent reported are committed, with
    ``incidents``, the LabIncident rows (the alerts feature mails the
    administrators).
``session-ready``
    Sent once per booking, when what it runs is ready to use, with
    ``reservation`` (the alerts feature mails its owner).
``session-ending``
    Sent once per end of a booking, a few minutes before it, with
    ``reservation``, ``minutes`` left and ``options``: the minutes it can
    still be extended by, each with the end it would have.
"""

from splent_framework.signals.signal_utils import define_signal

lab_incident = define_signal("lab-incident", "splent_feature_lab_sessions")
session_ready = define_signal("session-ready", "splent_feature_lab_sessions")
session_ending = define_signal("session-ending", "splent_feature_lab_sessions")
