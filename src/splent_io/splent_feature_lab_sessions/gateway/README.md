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
page as an address for a Jupyter client on the owner's computer: it comes as
`Authorization: token ...` and, on websockets, as `?token=...`, which the
gateway takes out of the query and of its log). Anything else a request
brings as a credential is not a key and the owner's session decides: the
JupyterLab in the browser sends its console's own token (its page carries
it) as `Authorization: token ...` on every API call. The API needs the
booking's API key (`sk-spark-<id>-...`), which opens no console. The portal
answers where to and with what credential. The address never reaches the
client; the console's token reaches only its owner's JupyterLab, and opens
nothing from outside the tunnel, as the gateway always sets its own.

A helper another feature runs in the lab (register_lab_helper) may open
another way in that does not pass this gateway: its feature says which and
how it closes it.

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
