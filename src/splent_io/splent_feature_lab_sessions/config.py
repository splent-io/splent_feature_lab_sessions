"""lab_sessions feature configuration.

LAB_SESSIONS_NODE_ADDRESSES: the address the portal's gateway reaches each
machine at, in machine order (the WireGuard tunnel: 10.200.0.11 for the
first, 10.200.0.12 for the second). Each session listens on that address
only, on a port derived from the booking (see ``ports``).

LAB_SESSIONS_MACHINE_GB: the memory one machine gives a model server, the
share vLLM is told to take is the booking's GB over this.

LAB_SESSIONS_SEARCH_URL: a SearXNG with its JSON format on, which the
chat's web search asks. Empty, the chat has no web search.

LAB_SESSIONS_VSCODE_TUNNELS (declared in [tool.splent.config_schema], bound
at runtime: the settings panel may change it): whether a session's owner
may open it in their desktop VS Code, through a VS Code tunnel. Off by
default; turning it off closes the tunnels that are open.
"""

import os


def inject_config(app):
    app.config.update(
        {
            "LAB_SESSIONS_NODE_ADDRESSES": os.getenv(
                "LAB_SESSIONS_NODE_ADDRESSES", "10.200.0.11,10.200.0.12"
            ),
            "LAB_SESSIONS_MACHINE_GB": os.getenv("LAB_SESSIONS_MACHINE_GB", "128"),
            "LAB_SESSIONS_SEARCH_URL": os.getenv("LAB_SESSIONS_SEARCH_URL", ""),
        }
    )
