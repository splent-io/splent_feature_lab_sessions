from flask import render_template
from splent_io.splent_feature_lab_sessions import lab_sessions_bp


@lab_sessions_bp.route("/lab_sessions", methods=["GET"])
def index():
    return render_template("lab_sessions/index.html")
