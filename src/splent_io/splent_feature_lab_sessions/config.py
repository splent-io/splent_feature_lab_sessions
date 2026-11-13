"""lab_sessions feature configuration.

LAB_SESSIONS_NODE_ADDRESSES: the address the portal's gateway reaches each
machine at, in machine order (the WireGuard tunnel: 10.200.0.11 for the
first, 10.200.0.12 for the second). Each session listens on that address
only, on a port derived from the booking (see ``ports``).

LAB_SESSIONS_MACHINE_GB: the memory one machine gives a model server, the
share vLLM is told to take is the booking's GB over this.
"""

import os


def inject_config(app):
    app.config.update(
        {
            "LAB_SESSIONS_NODE_ADDRESSES": os.getenv(
                "LAB_SESSIONS_NODE_ADDRESSES", "10.200.0.11,10.200.0.12"
            ),
            "LAB_SESSIONS_MACHINE_GB": os.getenv("LAB_SESSIONS_MACHINE_GB", "128"),
        }
    )
