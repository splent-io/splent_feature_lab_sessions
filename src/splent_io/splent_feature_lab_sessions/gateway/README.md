# Sessions: gateway and machine agent

A booking that is on gets, on its machine, a JupyterLab and (model bookings)
a vLLM serving the booked model. Users reach both only through the portal:

```
browser ──https──> outer proxy ──> gateway (nginx, :80) ──> portal (:5745)
                                      │  /console/<id>/  ──WireGuard──> machine:45000+id
                                      └─ /v1/            ──WireGuard──> machine:30000+id
```

Before forwarding `/console/` or `/v1/`, the gateway asks the portal
(`/sessions/gate`, `auth_request`): a console needs its owner signed in, or
the console key of that booking (`spark-lab-<id>-...`, shown on the session
page as an address for VS Code's Jupyter extension: it comes as
`Authorization: token ...` and, on websockets, as `?token=...`, which the
gateway takes out of the query and of its log). The API needs the booking's
API key (`sk-spark-<id>-...`), which opens no console. The portal answers
where to and with what credential; neither reaches the client.

One way in does not pass this gateway: with LAB_SESSIONS_VSCODE_TUNNELS on
(off by default, a runtime setting), an owner may open their session in
their desktop VS Code. The agent then runs a VS Code tunnel in the lab, as
the owner, which their VS Code reaches through Microsoft's tunnel service
once they sign in with GitHub. The agent stops it and takes it off their
account when they close it, when the setting is turned off and when the
session ends.

## The portal's machine

Copy `nginx.conf` and `forwarded.conf` to `deploy/gateway/` and add `docker-compose.gateway.yml`
to `docker-compose.override.yml`, then `docker compose up -d`.

## Each machine

```
sudo sh ../agent/install.sh <machine address on the tunnel>   # e.g. 10.200.0.11
```

It needs `/etc/spark-agent.env` (spark-agent's, with the node number, the
portal and the token). A Hugging Face token for gated models goes in
`/etc/spark-sessions.env` as `HF_TOKEN=...`. The agent asks the portal every
10 s what should run, starts and stops the containers, and reports how they
are doing: that is what the session page shows.
