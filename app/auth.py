"""API-key authentication. Raw keys are never stored - only HMAC-SHA256 digests.

Why HMAC-SHA256 and not bcrypt/argon2? Gateway keys are 256-bit random tokens, not
human passwords, so brute-forcing a digest is infeasible without a slow KDF; and the
lookup must be O(1) on every request (a slow KDF would add ~100 ms per call and
force a per-key scan). The server-side *pepper* (from a secret store) means a leaked
key table alone cannot be used to verify guesses offline.

CLI::

    python -m app.auth new --tenant acme --team search   # mint a key, print its record
    python -m app.auth hash <raw-key>                    # digest for an existing key
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
from pathlib import Path
from typing import Any

from app.domain import AuthError, Tenant

KEY_PREFIX = "gw_"


def hash_key(raw_key: str, pepper: str) -> str:
    return hmac.new(pepper.encode(), raw_key.encode(), hashlib.sha256).hexdigest()


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


class KeyStore:
    def __init__(self, pepper: str, records: list[dict[str, Any]]) -> None:
        self._pepper = pepper
        self._by_hash: dict[str, Tenant] = {}
        for r in records:
            self._by_hash[r["key_hash"]] = Tenant(
                tenant_id=r["tenant"],
                team=r.get("team", "default"),
                role=r.get("role", "member"),
                rpm=r.get("rpm"),
                daily_token_budget=r.get("daily_token_budget"),
                monthly_usd_budget=r.get("monthly_usd_budget"),
            )

    @classmethod
    def from_file(cls, pepper: str, path: str) -> KeyStore:
        file = Path(path)
        records = json.loads(file.read_text()) if file.exists() else []
        return cls(pepper, records)

    def add(self, raw_key: str, tenant: Tenant) -> None:
        """Register a key at runtime (tests, admin tooling); only the digest is kept."""
        self._by_hash[hash_key(raw_key, self._pepper)] = tenant

    def authenticate(self, raw_key: str | None) -> Tenant:
        if not raw_key:
            raise AuthError("missing API key (send 'x-api-key' or 'Authorization: Bearer')")
        tenant = self._by_hash.get(hash_key(raw_key, self._pepper))
        if tenant is None:
            raise AuthError("invalid API key")
        return tenant


def _main() -> None:
    from app.config import get_settings

    parser = argparse.ArgumentParser(prog="python -m app.auth")
    sub = parser.add_subparsers(dest="cmd", required=True)
    mint = sub.add_parser("new", help="mint a new key")
    mint.add_argument("--tenant", required=True)
    mint.add_argument("--team", default="default")
    mint.add_argument("--role", choices=["member", "admin"], default="member")
    digest = sub.add_parser("hash", help="hash an existing key")
    digest.add_argument("key")
    args = parser.parse_args()
    pepper = get_settings().key_pepper

    if args.cmd == "hash":
        print(hash_key(args.key, pepper))
        return
    raw = new_key()
    record = {"key_hash": hash_key(raw, pepper), "tenant": args.tenant, "team": args.team, "role": args.role}
    print(f"API key (shown once, store it in your secret manager): {raw}")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    _main()
