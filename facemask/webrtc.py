"""WebRTC ICE server configuration from runtime environment variables."""

from __future__ import annotations

import os
from typing import Mapping


def rtc_configuration(environ: Mapping[str, str] | None = None) -> dict:
    """Use public STUN by default and optional TURN credentials from the environment."""
    variables = os.environ if environ is None else environ
    ice_servers = []
    stun_url = variables.get("WEBRTC_STUN_URL", "stun:stun.l.google.com:19302").strip()
    if stun_url:
        ice_servers.append({"urls": [stun_url]})

    turn_url = variables.get("WEBRTC_TURN_URL", "").strip()
    if turn_url:
        turn_server = {"urls": [turn_url]}
        username = variables.get("WEBRTC_TURN_USERNAME")
        credential = variables.get("WEBRTC_TURN_PASSWORD")
        if username:
            turn_server["username"] = username
        if credential:
            turn_server["credential"] = credential
        ice_servers.append(turn_server)

    return {"iceServers": ice_servers}
