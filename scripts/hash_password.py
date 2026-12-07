"""Generate the VG_ADMIN_PASSWORD_HASH value for the admin login (docs: backend/core/config.py).

    python -m scripts.hash_password

Prompts for the password twice (it is never echoed to the screen, and never passed on the command
line, where it would end up in your shell history) and prints the line to put in your .env file.
"""
from __future__ import annotations

import getpass
import sys

from backend.core.auth import hash_password


def main() -> int:
    password = getpass.getpass("New admin password: ")
    confirm = getpass.getpass("Confirm: ")
    if password != confirm:
        print("Passwords did not match.", file=sys.stderr)
        return 1
    if len(password) < 8:
        print("Use at least 8 characters.", file=sys.stderr)
        return 1
    print()
    print(f"VG_ADMIN_PASSWORD_HASH={hash_password(password)}")
    print("Put that line (and a VG_JWT_SECRET of at least 32 random characters) in your .env file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
