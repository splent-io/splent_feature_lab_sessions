#!/bin/sh
# Install or update spark-sessions on this machine (run as root):
#   sudo sh install.sh <address the portal reaches this machine at> [NAME=value ...]
# It uses /etc/spark-agent.env (node, portal and token), which spark-agent's
# install.sh writes. A Hugging Face token for gated models goes, if needed,
# in /etc/spark-sessions.env as HF_TOKEN=... (this script keeps it).
# Settings given after the address go in /etc/spark-sessions.env too, such
# as the machines' own link, which models are copied over:
#   sudo sh install.sh 10.200.0.11 SPARK_SESSIONS_LINK=10.100.80.2 SPARK_SESSIONS_PEERS=10.100.80.1
set -eu
here=$(dirname "$0")
address=${1:?address of this machine on the portal tunnel}
shift
[ -f /etc/spark-agent.env ] || { echo "install spark-agent first" >&2; exit 1; }
for setting in "$@"; do
  case "$setting" in
    SPARK_SESSIONS_[A-Z_]*=*) ;;
    *) echo "not a SPARK_SESSIONS_ setting: $setting" >&2; exit 2 ;;
  esac
done
install -d -m 755 /opt/spark-sessions
# What a model is and which runtime serves it (shared with the portal),
# and the runtimes as data: they go beside the agent, which reads them.
install -m 644 "$here/spark_sessions.py" /opt/spark-sessions/spark_sessions.py
install -m 644 "$here/modelspec.py" /opt/spark-sessions/modelspec.py
install -m 644 "$here/runtimes.json" /opt/spark-sessions/runtimes.json
# Helpers other features ship (their agent/<name>.py) go in here, root's.
install -d -m 755 /opt/spark-sessions/helpers
install -m 644 "$here/spark-sessions.service" /etc/systemd/system/spark-sessions.service
install -d -m 711 /var/lib/spark-sessions
install -d -m 755 /var/lib/spark-models /var/lib/spark-models/hub
umask 077
touch /etc/spark-sessions.env
keep=$(mktemp)
grep -v '^SPARK_SESSIONS_ADDRESS=' /etc/spark-sessions.env > "$keep" || true
for setting in "$@"; do
  grep -v "^${setting%%=*}=" "$keep" > "$keep.new" || true
  mv "$keep.new" "$keep"
done
{
  cat "$keep"
  printf 'SPARK_SESSIONS_ADDRESS=%s\n' "$address"
  for setting in "$@"; do printf '%s\n' "$setting"; done
} > /etc/spark-sessions.env.new
rm -f "$keep"
mv /etc/spark-sessions.env.new /etc/spark-sessions.env
chmod 600 /etc/spark-sessions.env
systemctl daemon-reload
systemctl enable --now spark-sessions
systemctl restart spark-sessions
systemctl --no-pager --lines=3 status spark-sessions
