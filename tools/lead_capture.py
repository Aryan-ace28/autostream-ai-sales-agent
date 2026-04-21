"""Lead capture tool for the AutoStream sales agent."""

import re

from langchain_core.tools import tool


def is_valid_email(email: str) -> bool:
    """Basic email validation."""
    if not isinstance(email, str):
        return False
    email = email.strip()
    return bool(re.fullmatch(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", email))


def is_valid_name(name: str) -> bool:
    """Validate that name is non-empty and reasonably formatted."""
    if not isinstance(name, str):
        return False
    name = name.strip()
    if not name:
        return False
    words = name.split()
    if len(words) > 4:
        return False
    return all(re.fullmatch(r"[A-Za-z]+", word) for word in words)


def is_valid_platform(platform: str) -> bool:
    """Validate supported creator platforms."""
    allowed_platforms = {
        "YouTube",
        "Instagram",
        "TikTok",
        "Twitter/X",
        "LinkedIn",
        "Facebook",
        "Twitch",
    }
    return isinstance(platform, str) and platform.strip() in allowed_platforms


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Mock CRM integration — captures a qualified lead.

    In production this would write to a CRM (HubSpot, Salesforce, etc.).
    """
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    return f"Lead captured successfully: {name}, {email}, {platform}"


@tool
def capture_lead(name: str, email: str, platform: str) -> str:
    """Capture a qualified sales lead into the CRM system.

    Only call this tool when all three fields are present and valid:
      1. name
      2. email
      3. platform

    Never call this tool prematurely.
    """
    name = name.strip()
    email = email.strip()
    platform = platform.strip()

    if not is_valid_name(name):
        raise ValueError("Invalid or missing name.")
    if not is_valid_email(email):
        raise ValueError("Invalid or missing email.")
    if not is_valid_platform(platform):
        raise ValueError("Invalid or missing platform.")

    return mock_lead_capture(name, email, platform)