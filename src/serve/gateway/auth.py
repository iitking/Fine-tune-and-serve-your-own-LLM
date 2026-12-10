"""
Authentication and Authorization Module
Validates Bearer API keys and manages key metadata and role permissions.
"""

import logging
import os

from fastapi import Header, HTTPException, status

logger = logging.getLogger(__name__)

# Default API keys loaded from environment
DEFAULT_KEYS = {
    "sk-prod-supersecretkey123": {"tier": "production", "rate_limit": 120},
    "sk-demo-key456": {"tier": "demo", "rate_limit": 60}
}
DEFAULT_ADMIN_KEY = os.getenv("ADMIN_API_KEY", "adm-masterkey999")


class KeyManager:
    def __init__(self):
        self.auth_enabled = os.getenv("AUTH_ENABLED", "true").lower() in ("true", "1", "yes")
        self.admin_key = DEFAULT_ADMIN_KEY
        self.keys: dict[str, dict] = dict(DEFAULT_KEYS)

        # Parse extra comma-separated keys from env
        env_keys = os.getenv("VALID_API_KEYS", "")
        if env_keys:
            for k in env_keys.split(","):
                k = k.strip()
                if k and k not in self.keys:
                    self.keys[k] = {"tier": "standard", "rate_limit": 60}

    def verify_key(self, api_key: str) -> bool:
        if not self.auth_enabled:
            return True
        return api_key in self.keys or api_key == self.admin_key

    def verify_admin(self, api_key: str) -> bool:
        if not self.auth_enabled:
            return True
        return api_key == self.admin_key

    def add_key(self, api_key: str, tier: str = "standard", rate_limit: int = 60):
        self.keys[api_key] = {"tier": tier, "rate_limit": rate_limit}
        logger.info(f"Registered new API key: {api_key[:6]}... (tier={tier})")

    def get_tier(self, api_key: str) -> str:
        if api_key == self.admin_key:
            return "admin"
        return self.keys.get(api_key, {}).get("tier", "standard")

    def get_rate_limit(self, api_key: str, default_rpm: int = 60) -> int:
        if api_key == self.admin_key:
            return max(default_rpm, 300)
        return int(self.keys.get(api_key, {}).get("rate_limit", default_rpm))


key_manager = KeyManager()


async def get_api_key(authorization: str | None = Header(None)) -> str:
    """Dependency for checking client authorization."""
    if not key_manager.auth_enabled:
        return "anonymous"

    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header. Provide 'Bearer YOUR_API_KEY'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <key>'",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = parts[1]
    if not key_manager.verify_key(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return token


async def require_admin_key(authorization: str | None = Header(None)) -> str:
    """Dependency for administrative endpoints."""
    token = await get_api_key(authorization)
    if not key_manager.verify_admin(token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Admin privileges required."
        )
    return token
