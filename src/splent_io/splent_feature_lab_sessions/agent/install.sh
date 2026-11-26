#!/bin/sh
# Install or update spark-sessions on this machine (run as root):
#   sudo sh install.sh <address the portal reaches this machine at>
# It uses /etc/spark-agent.env (node, portal and token), which spark-agent's
# install.sh writes. A Hugging Face token for gated models goes, if needed,
# in /etc/spark-sessions.env as HF_TOKEN=... (this script keeps it).
set -eu
here=$(dirname "$0")
address=${1:?address of this machine on the portal tunnel}
[ -f /etc/spark-agent.env ] || { echo "install spark-agent first" >&2; exit 1; }
install -d -m 755 /opt/spark-sessions
install -m 644 "$here/spark_sessions.py" /opt/spark-sessions/spark_sessions.py
# Helpers other features ship (their agent/<name>.py) go in here, root's.
install -d -m 755 /opt/spark-sessions/helpers
install -m 644 "$here/spark-sessions.service" /etc/systemd/system/spark-sessions.service
install -d -m 711 /var/lib/spark-sessions
install -d -m 755 /var/lib/spark-models /var/lib/spark-models/hub
umask 077
touch /etc/spark-sessions.env
grep -v '^SPARK_SESSIONS_ADDRESS=' /etc/spark-sessions.env > /etc/spark-sessions.env.new || true
printf 'SPARK_SESSIONS_ADDRESS=%s\n' "$address" >> /etc/spark-sessions.env.new
mv /etc/spark-sessions.env.new /etc/spark-sessions.env
chmod 600 /etc/spark-sessions.env
systemctl daemon-reload
systemctl enable --now spark-sessions
systemctl restart spark-sessions
systemctl --no-pager --lines=3 status spark-sessions
