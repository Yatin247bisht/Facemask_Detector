import unittest

from facemask.webrtc import rtc_configuration


class WebRtcConfigurationTests(unittest.TestCase):
    def test_uses_public_stun_by_default(self) -> None:
        self.assertEqual(
            rtc_configuration({}),
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )

    def test_includes_optional_turn_credentials(self) -> None:
        self.assertEqual(
            rtc_configuration(
                {
                    "WEBRTC_STUN_URL": "",
                    "WEBRTC_TURN_URL": "turn:relay.example:3478",
                    "WEBRTC_TURN_USERNAME": "demo-user",
                    "WEBRTC_TURN_PASSWORD": "demo-password",
                }
            ),
            {
                "iceServers": [
                    {
                        "urls": ["turn:relay.example:3478"],
                        "username": "demo-user",
                        "credential": "demo-password",
                    }
                ]
            },
        )


if __name__ == "__main__":
    unittest.main()
