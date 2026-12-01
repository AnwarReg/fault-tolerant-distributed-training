"""Verify Google-signed Compute Engine identity tokens without VM packages."""

import base64
import binascii
import hashlib
import hmac
import json
import time
from urllib.request import urlopen


GOOGLE_JWKS = "https://www.googleapis.com/oauth2/v3/certs"
SHA256_DER_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


def _decode(part):
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _signed_by_google(message, signature, key):
    # RS256 is RSA PKCS#1 v1.5 over a SHA-256 digest; reject malformed padding.
    modulus = int.from_bytes(_decode(key["n"]), "big")
    exponent = int.from_bytes(_decode(key["e"]), "big")
    length = (modulus.bit_length() + 7) // 8
    if length < 256 or exponent < 3 or len(signature) != length:
        return False
    encoded = pow(int.from_bytes(signature, "big"), exponent, modulus).to_bytes(length, "big")
    digest = SHA256_DER_PREFIX + hashlib.sha256(message).digest()
    padding = b"\xff" * (length - len(digest) - 3)
    expected = b"\x00\x01" + padding + b"\x00" + digest
    return len(padding) >= 8 and hmac.compare_digest(encoded, expected)


class GoogleVmIdentityVerifier:
    def __init__(self, audience, project_id, zone, service_account,
                 fetch_keys=None, clock=time.time):
        self.audience = audience
        self.project_id = project_id
        self.zone = zone
        self.service_account = service_account
        self.fetch_keys = fetch_keys or self._fetch_keys
        self.clock = clock

    @staticmethod
    def _fetch_keys():
        # The public signing keys are fetched from Google's HTTPS JWKS endpoint.
        with urlopen(GOOGLE_JWKS, timeout=10) as response:
            return json.load(response)["keys"]

    def verify(self, token, worker_id):
        if not isinstance(token, str) or len(token) > 8192:
            raise ValueError("invalid VM identity token")
        try:
            parts = token.split(".")
            if len(parts) != 3:
                raise ValueError("invalid JWT layout")
            header = json.loads(_decode(parts[0]))
            payload = json.loads(_decode(parts[1]))
            signature = _decode(parts[2])
            if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
                raise ValueError("unexpected token signing algorithm")
            key = next(key for key in self.fetch_keys()
                       if key.get("kid") == header["kid"] and key.get("kty") == "RSA")
            if not _signed_by_google(".".join(parts[:2]).encode("ascii"), signature, key):
                raise ValueError("invalid token signature")
            now = self.clock()
            instance = payload["google"]["compute_engine"]
            if (payload.get("iss") != "https://accounts.google.com" or
                    payload.get("aud") != self.audience or
                    payload.get("email") != self.service_account or
                    payload.get("email_verified") is not True or
                    not (now - 3600 <= int(payload["iat"]) <= now + 60) or
                    int(payload["exp"]) <= now or
                    instance.get("project_id") != self.project_id or
                    instance.get("zone") != self.zone or
                    instance.get("instance_name") != f"training-{worker_id}" or
                    not instance.get("instance_id")):
                raise ValueError("VM identity does not match this worker")
            return str(instance["instance_id"])
        except (AttributeError, binascii.Error, KeyError, TypeError, IndexError,
                StopIteration, UnicodeError) as exc:
            raise ValueError("invalid VM identity token") from exc
