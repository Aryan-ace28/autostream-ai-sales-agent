"""RAG module — loads knowledge base and exports it as a formatted text constant."""

import json
import os

_KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")


def _load_knowledge_base() -> str:
    """Load knowledge_base.json and convert it to a clean, readable text block."""
    with open(_KB_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)

    lines: list[str] = []

    # Company info
    company = kb["company"]
    lines.append(f"=== {company['name']} ===")
    lines.append(f"Tagline: {company['tagline']}")
    lines.append(f"Description: {company['description']}")
    lines.append("")

    # Plans
    lines.append("=== PRICING PLANS ===")
    for plan in kb["plans"]:
        lines.append(f"\n— {plan['name']} Plan ({plan['price']}) —")
        for feature in plan["features"]:
            lines.append(f"  • {feature}")
    lines.append("")

    # Policies
    lines.append("=== POLICIES ===")
    for key, value in kb["policies"].items():
        lines.append(f"  • {key.title()}: {value}")
    lines.append("")

    # Supported platforms
    lines.append("=== SUPPORTED PLATFORMS ===")
    lines.append("  " + ", ".join(kb["supported_platforms"]))
    lines.append("")

    # File formats
    lines.append("=== SUPPORTED FILE FORMATS ===")
    lines.append("  " + ", ".join(kb["supported_file_formats"]))
    lines.append("")

    # FAQ
    lines.append("=== FREQUENTLY ASKED QUESTIONS ===")
    for faq in kb["faq"]:
        lines.append(f"\nQ: {faq['question']}")
        lines.append(f"A: {faq['answer']}")

    return "\n".join(lines)


# Module-level constant — import this wherever KB context is needed
KB_CONTEXT: str = _load_knowledge_base()
