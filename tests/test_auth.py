import time

import pytest

from backend.core.auth import AuthError, decode_jwt, encode_jwt, hash_password, verify_password

SECRET = "s" * 32


# ---------------------------------------------------------------- JWT round trip

def test_a_token_decodes_to_the_claims_it_was_made_with():
    token = encode_jwt({"sub": "admin"}, secret=SECRET, expires_in_seconds=60)
    payload = decode_jwt(token, secret=SECRET)
    assert payload["sub"] == "admin"
    assert "iat" in payload and "exp" in payload


def test_a_token_has_the_three_dot_separated_parts():
    token = encode_jwt({"sub": "admin"}, secret=SECRET, expires_in_seconds=60)
    assert len(token.split(".")) == 3


def test_wrong_secret_is_rejected():
    token = encode_jwt({"sub": "admin"}, secret=SECRET, expires_in_seconds=60)
    with pytest.raises(AuthError):
        decode_jwt(token, secret="t" * 32)


def test_a_tampered_payload_is_rejected():
    token = encode_jwt({"sub": "admin"}, secret=SECRET, expires_in_seconds=60)
    header, payload, signature = token.split(".")
    tampered = f"{header}.{payload}x.{signature}"
    with pytest.raises(AuthError):
        decode_jwt(tampered, secret=SECRET)


def test_an_expired_token_is_rejected():
    token = encode_jwt({"sub": "admin"}, secret=SECRET, expires_in_seconds=1)
    time.sleep(1.1)
    with pytest.raises(AuthError):
        decode_jwt(token, secret=SECRET)


@pytest.mark.parametrize("garbage", ["", "notatoken", "a.b", "a.b.c.d", "...", "a.b.c"])
def test_malformed_tokens_are_rejected_not_crashed_on(garbage):
    with pytest.raises(AuthError):
        decode_jwt(garbage, secret=SECRET)


def test_alg_none_is_rejected():
    """The classic JWT forgery: a header claiming no signature was used at all."""
    import base64
    import json

    header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "admin", "exp": time.time() + 60}).encode()).rstrip(b"=").decode()
    forged = f"{header}.{payload}."
    with pytest.raises(AuthError):
        decode_jwt(forged, secret=SECRET)


def test_alg_confusion_is_rejected():
    """A header naming a different algorithm must not be trusted either; only HS256 is implemented."""
    import base64
    import json

    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS512", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "admin", "exp": time.time() + 60}).encode()).rstrip(b"=").decode()
    forged = f"{header}.{payload}.fakesignature"
    with pytest.raises(AuthError):
        decode_jwt(forged, secret=SECRET)


def test_a_token_without_an_expiry_claim_is_rejected():
    import base64
    import json

    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    payload_json = json.dumps({"sub": "admin"}).encode()
    payload = base64.urlsafe_b64encode(payload_json).rstrip(b"=").decode()
    signing_input = f"{header}.{payload}"
    import hashlib
    import hmac as hmac_module
    sig = hmac_module.new(SECRET.encode(), signing_input.encode(), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        decode_jwt(f"{signing_input}.{sig_b64}", secret=SECRET)


@pytest.mark.parametrize("bad_kwargs", [dict(expires_in_seconds=0), dict(expires_in_seconds=-5)])
def test_encode_rejects_bad_expiry(bad_kwargs):
    with pytest.raises(ValueError):
        encode_jwt({"sub": "admin"}, secret=SECRET, **bad_kwargs)


def test_encode_and_decode_reject_an_empty_secret():
    with pytest.raises(ValueError):
        encode_jwt({"sub": "admin"}, secret="", expires_in_seconds=60)
    with pytest.raises(ValueError):
        decode_jwt("a.b.c", secret="")


# ---------------------------------------------------------------- password hashing

def test_a_hashed_password_verifies_against_the_right_password():
    stored = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", stored) is True


def test_a_hashed_password_rejects_the_wrong_password():
    stored = hash_password("correct horse battery staple")
    assert verify_password("wrong password", stored) is False


def test_the_same_password_hashes_differently_each_time():
    """A fresh random salt every time, so a leaked hash cannot be directly compared across users."""
    assert hash_password("same password") != hash_password("same password")


def test_hash_password_rejects_empty():
    with pytest.raises(ValueError):
        hash_password("")


@pytest.mark.parametrize("stored", ["", "not-a-valid-hash", "bcrypt$10$abc$def", "pbkdf2_sha256$abc$00$00",
                                    "pbkdf2_sha256$0$00$00", "pbkdf2_sha256$-5$00$00"])
def test_verify_password_never_crashes_on_a_malformed_stored_hash(stored):
    assert verify_password("anything", stored) is False


def test_the_stored_hash_format_is_self_describing():
    stored = hash_password("x")
    algorithm, iterations, salt_hex, digest_hex = stored.split("$")
    assert algorithm == "pbkdf2_sha256"
    assert int(iterations) >= 100_000
    bytes.fromhex(salt_hex)
    bytes.fromhex(digest_hex)
