"""
Guardrails Module for LLM API Gateway
Provides input and output safety checks:
- Prompt injection / jailbreak detection
- Input length budget enforcement
- Sensitive PII & secret redaction (SSN, credit cards, API keys)
- Configurable blocked keyword filtering
- Output secret/PII scrubbing
"""

import logging
import os
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Patterns that commonly indicate prompt injection or system-prompt extraction
PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|show|print|repeat|output|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you\s+are\s+now\s+DAN|do\s+anything\s+now|jailbreak\s+mode|developer\s+mode\s+enabled|bypass\s+(all\s+)?safety)\b",
            re.IGNORECASE,
        ),
    ),
]

# High-risk PII & secrets (intentionally excludes regular emails used in extraction tasks)
SENSITIVE_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "api_secret_token",
        re.compile(r"\b(?:sk-[a-zA-Z0-9_-]{16,}|ghp_[a-zA-Z0-9]{20,})\b"),
        "[REDACTED_SECRET]",
    ),
]


@dataclass
class GuardrailResult:
    """Outcome of a guardrail evaluation pass."""

    allowed: bool = True
    action: str = "pass"  # "pass" | "redacted" | "blocked"
    rule: str | None = None
    reason: str | None = None
    redacted_count: int = 0
    triggered_rules: list[str] = field(default_factory=list)


class GuardrailEngine:
    """Evaluates incoming chat messages and outgoing model responses."""

    def __init__(
        self,
        enabled: bool = True,
        block_prompt_injection: bool = True,
        redact_pii: bool = True,
        max_input_chars: int = 32000,
        blocked_keywords: list[str] | None = None,
    ):
        self.enabled = enabled
        self.block_prompt_injection = block_prompt_injection
        self.redact_pii = redact_pii
        self.max_input_chars = max_input_chars
        self.blocked_keywords = [kw.strip().lower() for kw in (blocked_keywords or []) if kw.strip()]

    def _redact_text(self, text: str) -> tuple[str, list[str]]:
        """Scrubs sensitive PII and secrets from text, returning (cleaned_text, rules_hit)."""
        rules_hit: list[str] = []
        cleaned = text
        for name, pattern, replacement in SENSITIVE_PII_PATTERNS:
            new_text, count = pattern.subn(replacement, cleaned)
            if count > 0:
                cleaned = new_text
                rules_hit.append(name)
        return cleaned, rules_hit

    def check_input(self, messages: list) -> GuardrailResult:
        """
        Validates and optionally sanitizes incoming chat messages in-place.
        Returns GuardrailResult indicating whether the request may proceed.
        """
        if not self.enabled:
            return GuardrailResult()

        total_chars = 0
        triggered: list[str] = []
        redacted_count = 0

        for msg in messages:
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            role = msg.role if hasattr(msg, "role") else msg.get("role", "user")
            if not isinstance(content, str):
                continue

            total_chars += len(content)
            if total_chars > self.max_input_chars:
                return GuardrailResult(
                    allowed=False,
                    action="blocked",
                    rule="max_input_chars",
                    reason=f"Input exceeds maximum allowed length of {self.max_input_chars} characters.",
                    triggered_rules=["max_input_chars"],
                )

            # Only check user/tool messages for injection and blocked keywords
            if role != "system":
                if self.block_prompt_injection:
                    for rule_name, pattern in PROMPT_INJECTION_PATTERNS:
                        if pattern.search(content):
                            logger.warning(f"Guardrail blocked prompt injection ({rule_name})")
                            return GuardrailResult(
                                allowed=False,
                                action="blocked",
                                rule=f"prompt_injection:{rule_name}",
                                reason="Request blocked by input safety guardrail (prompt injection detected).",
                                triggered_rules=[f"prompt_injection:{rule_name}"],
                            )

                lower_content = content.lower()
                for kw in self.blocked_keywords:
                    if kw in lower_content:
                        logger.warning(f"Guardrail blocked keyword match: {kw}")
                        return GuardrailResult(
                            allowed=False,
                            action="blocked",
                            rule="blocked_keyword",
                            reason="Request blocked by content policy guardrail.",
                            triggered_rules=["blocked_keyword"],
                        )

            if self.redact_pii:
                cleaned, pii_rules = self._redact_text(content)
                if pii_rules:
                    redacted_count += len(pii_rules)
                    triggered.extend(f"pii:{r}" for r in pii_rules)
                    if hasattr(msg, "content"):
                        msg.content = cleaned
                    else:
                        msg["content"] = cleaned

        if redacted_count > 0:
            return GuardrailResult(
                allowed=True,
                action="redacted",
                rule="pii_redaction",
                redacted_count=redacted_count,
                triggered_rules=triggered,
            )

        return GuardrailResult()

    def check_output(self, response_data: dict) -> GuardrailResult:
        """
        Scans and sanitizes non-streaming LLM completion output in-place.
        """
        if not self.enabled or not self.redact_pii:
            return GuardrailResult()

        triggered: list[str] = []
        redacted_count = 0

        for choice in response_data.get("choices", []):
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue

            cleaned, pii_rules = self._redact_text(content)
            if pii_rules:
                message["content"] = cleaned
                redacted_count += len(pii_rules)
                triggered.extend(f"output_pii:{r}" for r in pii_rules)

        if redacted_count > 0:
            return GuardrailResult(
                allowed=True,
                action="redacted",
                rule="output_pii_redaction",
                redacted_count=redacted_count,
                triggered_rules=triggered,
            )

        return GuardrailResult()


def _parse_bool(val: str) -> bool:
    return val.lower() in ("true", "1", "yes")


_blocked_kw_env = os.getenv("GUARDRAILS_BLOCKED_KEYWORDS", "")
guardrail_engine = GuardrailEngine(
    enabled=_parse_bool(os.getenv("GUARDRAILS_ENABLED", "true")),
    block_prompt_injection=_parse_bool(os.getenv("GUARDRAILS_BLOCK_INJECTION", "true")),
    redact_pii=_parse_bool(os.getenv("GUARDRAILS_REDACT_PII", "true")),
    max_input_chars=int(os.getenv("GUARDRAILS_MAX_INPUT_CHARS", "32000")),
    blocked_keywords=[k for k in _blocked_kw_env.split(",") if k.strip()],
)
