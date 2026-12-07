"""Minimal, dependency-free JWT (HS256) and password hashing for the single-admin login.

Why hand-rolled instead of PyJWT or python-jose: HS256 is simple enough -- base64url(header) +
"." + base64url(payload), signed with HMAC-SHA256 -- that the standard library is enough, and
writing it ourselves means every line here is something this project owns and tests, not a black
box pulled in as a dependency. It deliberately supports only HS256 and deliberately refuses
anything else: a token whose header claims ``"alg": "none"`` is a well-known JWT forgery (the
caller claims no signature was used, and a careless verifier agrees). See test_auth.py's
test_alg_none_is_rejected and test_alg_confusion_is_rejected.

Password hashing uses PBKDF2-HMAC-SHA256 (``hashlib.pbkdf2_hmac``), a NIST-recommended algorithm
that is also in the standard library, rather than bcrypt/argon2, which need a C extension that is
occasionally painful to install on Windows -- this project's own development machine.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Mapping

PBKDF2_ITERATIONS = 390_000  # OWASP's 2023 minimum recommendation for PBKDF2-HMAC-SHA256


class AuthError(ValueError):
    """Raised for a malformed or invalid token, or for credentials that do not match."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _json_encode(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def encode_jwt(claims: Mapping[str, Any], *, secret: str, expires_in_seconds: int) -> str:
    """A signed token carrying ``claims`` plus standard ``iat``/``exp`` fields."""
    if not secret:
        raise ValueError("secret must not be empty")
    if expires_in_seconds <= 0:
        raise ValueError("expires_in_seconds must be positive")
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {**claims, "iat": now, "exp": now + expires_in_seconds}
    signing_input = f"{_b64url_encode(_json_encode(header))}.{_b64url_encode(_json_encode(payload))}"
    signature = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(signature)}"


def decode_jwt(token: str, *, secret: str) -> dict[str, Any]:
    """Verifies the signature and the expiry and returns the payload. Raises ``AuthError`` for
    anything wrong: a malformed token, a bad or absent signature, an unsupported algorithm, a
    missing expiry, or a token whose expiry has passed."""
    if not secret:
        raise ValueError("secret must not be empty")
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError("malformed token")
    header_b64, payload_b64, signature_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64))
        payload = json.loads(_b64url_decode(payload_b64))
        signature = _b64url_decode(signature_b64)
    except Exception as exc:
        raise AuthError("malformed token") from exc
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        # The algorithm is never something the token itself gets to choose; refuses "none" too.
        raise AuthError("unsupported or missing token algorithm")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected_signature):
        raise AuthError("bad signature")
    if not isinstance(payload, dict):
        raise AuthError("malformed token")
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise AuthError("token has no expiry")
    if time.time() >= exp:
        raise AuthError("token has expired")
    return payload


def hash_password(password: str) -> str:
    """``"pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>"`` -- self-describing, so the
    iteration count can be raised later without invalidating hashes stored with a lower one."""
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """True if ``password`` matches a hash produced by ``hash_password``. Never raises: a
    malformed stored hash just means "cannot possibly match", not a crash on every login attempt."""
    try:
        algorithm, iterations_text, salt_hex, digest_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    if iterations <= 0:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(digest, expected)
