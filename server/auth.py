"""Password hashing and login tokens, using only the standard library."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

COOKIE = "session"

# scrypt is deliberately slow and memory-hungry, which makes guessing stolen hashes expensive.
# These are OWASP's recommended settings for 32 MB per hash.
_N, _R, _P = 2**15, 8, 3
_MAXMEM = 64 * 1024 * 1024


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=_MAXMEM, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _N, _R, _P)
    # Settings are stored with the hash, so they can be raised later without breaking old accounts.
    return "$".join(["scrypt", str(_N), str(_R), str(_P),
                     base64.b64encode(salt).decode(), base64.b64encode(digest).decode()])


def verify_password(password: str, stored: str) -> bool:
    _, n, r, p, salt, digest = stored.split("$")
    actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    return hmac.compare_digest(actual, base64.b64decode(digest))


# Checked when an email is unknown, so a wrong email takes as long as a wrong password.
DUMMY_HASH = hash_password(secrets.token_hex(16))


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Only this hash is stored: a leaked database can't be used to log in as anyone."""
    return hashlib.sha256(token.encode()).hexdigest()
