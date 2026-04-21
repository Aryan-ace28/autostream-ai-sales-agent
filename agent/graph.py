"""
LangGraph state-machine for the AutoStream AI Sales Agent.

Nodes:
  1. classify_intent  — route user message to the right handler
  2. greeter          — warm greeting responses
  3. rag_responder    — answer product/pricing questions from KB
  4. lead_collector   — collect name/email/platform one field at a time
  5. tool_executor    — call capture_lead() when all fields are present

Routing after classify_intent is handled by `route_by_intent`.
"""

import json
import re
from typing import Dict, List, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from agent.rag import KB_CONTEXT
from agent.state import AgentState
from tools.lead_capture import capture_lead

load_dotenv()

#LLM setup

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)

SYSTEM_PROMPT = f"""You are a friendly, knowledgeable sales assistant for AutoStream —
an AI-powered video editing SaaS for content creators.

KNOWLEDGE BASE (answer strictly from this):
{KB_CONTEXT}

RULES:
- Be warm, professional, and concise.
- Never make up features or pricing not in the knowledge base.
- If you don't know something, say so honestly and offer to connect the user with support.
- Use bullet points and formatting where helpful.
- When a user shows buying intent (for example "I want to sign up", "how do I get started",
  "I'm interested", "can I try it"), smoothly transition to collecting their information.
"""

INTENT_CLASSIFIER_PROMPT = """Classify the user's latest message into exactly one category.

Categories:
- "greeting" — casual hello, hi, hey, good morning, etc.
- "product_inquiry" — questions about features, pricing, plans, platforms, file formats,
  policies, comparisons, or anything related to the product
- "high_intent" — the user expresses desire to sign up, buy, try, get started, subscribe,
  or is actively providing personal info (name, email, platform) as part of lead collection

Respond with ONLY one of:
greeting
product_inquiry
high_intent
"""

SUPPORTED_PLATFORMS = [
    "YouTube",
    "Instagram",
    "TikTok",
    "Twitter/X",
    "LinkedIn",
    "Facebook",
    "Twitch",
]

PLATFORM_PATTERNS = {
    "YouTube": [
        r"\byoutube\b",
        r"\byou tube\b",
        r"\byt\b",
        r"\byt channel\b",
        r"\byoutube channel\b",
        r"\byoutube creator\b",
        r"\byoutube shorts\b",
    ],
    "Instagram": [
        r"\binstagram\b",
        r"\binsta\b",
        r"\binstagram reels\b",
        r"\breels\b",
    ],
    "TikTok": [
        r"\btiktok\b",
        r"\btik tok\b",
        r"\btiktok creator\b",
    ],
    "Twitter/X": [
        r"\btwitter\b",
        r"\bx\.com\b",
        r"\btwitter/x\b",
        r"\bon x\b",
        r"\bplatform x\b",
        r"\bx platform\b",
    ],
    "LinkedIn": [
        r"\blinkedin\b",
    ],
    "Facebook": [
        r"\bfacebook\b",
        r"\bfb\b",
    ],
    "Twitch": [
        r"\btwitch\b",
    ],
}


def clean_value(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \n\t\r.,;:!?-")


def normalize_platform(value: str) -> Optional[str]:
    text = value.lower().strip()
    for platform_name, patterns in PLATFORM_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return platform_name
    return None


def extract_email(text: str) -> Optional[str]:
    match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    if match:
        return clean_value(match.group(0))
    return None


def looks_like_platform_only(text: str) -> bool:
    cleaned = clean_value(text)
    if not cleaned:
        return False
    normalized = normalize_platform(cleaned)
    if not normalized:
        return False
    words = cleaned.split()
    return len(words) <= 4


def extract_name(text: str) -> Optional[str]:
    """
    Extract only when the user clearly presents a name.
    Avoid treating platform-only replies like 'YouTube' as a name.
    """
    if not text.strip():
        return None

    patterns = [
        r"\bmy name is\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bi am\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bi'm\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bthis is\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bname\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bit'?s\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
        r"\bhere is\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = clean_value(match.group(1)).title()
            if 1 <= len(candidate.split()) <= 4 and not looks_like_platform_only(candidate):
                return candidate

    # Conservative fallback:
    # only accept a plain alphabetic name if it is 2-4 words or a single clearly name-like word,
    # and not a known platform.
    simple = clean_value(text)
    words = simple.split()

    if 1 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z]+", w) for w in words):
        candidate = simple.title()
        if looks_like_platform_only(candidate):
            return None

        # Safer rule: single-word replies are too ambiguous during lead collection.
        # Accept only 2-4 words in the fallback path.
        if len(words) >= 2:
            return candidate

    return None


def get_human_messages(messages: List) -> List[str]:
    return [m.content for m in messages if isinstance(m, HumanMessage)]


def get_recent_conversation_text(messages: List, limit: int = 8) -> str:
    human_messages = get_human_messages(messages)
    return "\n".join(human_messages[-limit:])


def is_obvious_greeting(text: str) -> bool:
    cleaned = text.lower().strip()
    return cleaned in {
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening", "yo"
    }


def is_obvious_high_intent(text: str) -> bool:
    lowered = text.lower()
    intent_phrases = [
        "i want to sign up",
        "sign me up",
        "i want to try",
        "i want to buy",
        "i want to get started",
        "how do i get started",
        "i'm interested",
        "im interested",
        "i am interested",
        "can i try it",
        "start my trial",
        "start the trial",
        "i want the pro plan",
        "i want the basic plan",
        "subscribe me",
        "i want to subscribe",
        "ready to sign up",
        "i want to join",
    ]
    return any(phrase in lowered for phrase in intent_phrases)


def all_lead_fields_present(lead_info: Dict[str, str]) -> bool:
    return bool(lead_info.get("name") and lead_info.get("email") and lead_info.get("platform"))


def classify_intent(state: AgentState) -> dict:
    """Classify the latest user message into greeting / product_inquiry / high_intent."""
    if state.get("lead_captured"):
        return {"intent": "product_inquiry"}

    messages = state.get("messages", [])
    lead_info = state.get("lead_info", {})
    latest_msg = messages[-1] if messages else None

    if not latest_msg:
        return {"intent": "greeting"}

    latest_text = latest_msg.content.strip()

    
    if lead_info and not all_lead_fields_present(lead_info):
        return {"intent": "high_intent"}

 
    if is_obvious_greeting(latest_text):
        return {"intent": "greeting"}

    if (
        is_obvious_high_intent(latest_text)
        or extract_email(latest_text)
        or normalize_platform(latest_text)
    ):
        return {"intent": "high_intent"}

    recent_text = get_recent_conversation_text(messages, limit=6)

    classifier_prompt = f"""{INTENT_CLASSIFIER_PROMPT}

Recent conversation:
{recent_text}

Latest user message:
{latest_text}
"""

    try:
        response = llm.invoke([SystemMessage(content=classifier_prompt)])
        raw = str(response.content).strip().lower().strip('"').strip("'")
    except Exception:
        raw = ""

    if raw == "greeting" or "greeting" in raw:
        intent = "greeting"
    elif raw == "high_intent" or "high_intent" in raw or "high intent" in raw:
        intent = "high_intent"
    elif raw == "product_inquiry" or "product inquiry" in raw or "product" in raw:
        intent = "product_inquiry"
    else:
        # Conservative fallback.
        intent = "product_inquiry"

    return {"intent": intent}


def greeter(state: AgentState) -> dict:
    """Respond to casual greetings warmly."""
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"],
    ])
    return {"messages": [response]}


def rag_responder(state: AgentState) -> dict:
    """Answer product/pricing questions using the knowledge base."""
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"],
    ])
    return {"messages": [response]}


def lead_collector(state: AgentState) -> dict:
    lead_info = state.get("lead_info", {}).copy()
    messages = state.get("messages", [])

    human_messages = get_human_messages(messages)
    recent_human_messages = human_messages[-10:]
    recent_text = "\n".join(recent_human_messages)
    latest_user_msg = recent_human_messages[-1] if recent_human_messages else ""

    # Regex / heuristic extraction first.
    email_candidate = extract_email(latest_user_msg) or extract_email(recent_text)
    if email_candidate:
        lead_info["email"] = email_candidate

    latest_platform_candidate = normalize_platform(latest_user_msg)
    recent_platform_candidate = normalize_platform(recent_text)
    if latest_platform_candidate:
        lead_info["platform"] = latest_platform_candidate
    elif not lead_info.get("platform") and recent_platform_candidate:
        lead_info["platform"] = recent_platform_candidate

    latest_name_candidate = extract_name(latest_user_msg)
    recent_name_candidate = extract_name(recent_text)

    if latest_name_candidate:
        lead_info["name"] = latest_name_candidate
    elif not lead_info.get("name") and recent_name_candidate:
        lead_info["name"] = recent_name_candidate

    
    extraction_prompt = f"""
Extract lead information from the conversation below.

Return ONLY valid JSON in this exact shape:
{{
  "name": string or null,
  "email": string or null,
  "platform": string or null
}}

Rules:
- "platform" must be one of: YouTube, Instagram, TikTok, Twitter/X, LinkedIn, Facebook, Twitch, null
- If a value is not clearly provided, return null
- Do not guess
- Do not treat platform names as person names
- If the user says things like "for my YouTube channel", platform is YouTube
- If the user says "reels", platform is Instagram
- If the user says "x.com" or "on X", platform is Twitter/X

Conversation:
{recent_text}
"""

    try:
        extraction_response = llm.invoke([SystemMessage(content=extraction_prompt)])
        raw = str(extraction_response.content).strip()
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)

        if json_match:
            parsed = json.loads(json_match.group(0))

            llm_name = parsed.get("name")
            llm_email = parsed.get("email")
            llm_platform = parsed.get("platform")

            if not lead_info.get("name") and isinstance(llm_name, str) and llm_name.strip():
                cleaned_name = clean_value(llm_name).title()
                if not looks_like_platform_only(cleaned_name):
                    maybe_name = extract_name(cleaned_name) or cleaned_name if len(cleaned_name.split()) >= 2 else None
                    if maybe_name:
                        lead_info["name"] = maybe_name

            if not lead_info.get("email") and isinstance(llm_email, str) and llm_email.strip():
                validated_email = extract_email(llm_email)
                if validated_email:
                    lead_info["email"] = validated_email

            if not lead_info.get("platform") and llm_platform:
                normalized_llm_platform = normalize_platform(str(llm_platform))
                if normalized_llm_platform:
                    lead_info["platform"] = normalized_llm_platform
    except Exception:
        pass

    missing = []
    if not lead_info.get("name"):
        missing.append("name")
    if not lead_info.get("email"):
        missing.append("email")
    if not lead_info.get("platform"):
        missing.append("platform")

    collected_parts = []
    if lead_info.get("name"):
        collected_parts.append("Name: {0}".format(lead_info["name"]))
    if lead_info.get("email"):
        collected_parts.append("Email: {0}".format(lead_info["email"]))
    if lead_info.get("platform"):
        collected_parts.append("Platform: {0}".format(lead_info["platform"]))

    if missing:
        ask_map = {
            "name": "their full name",
            "email": "their email address",
            "platform": "their main creator platform (for example YouTube, Instagram, or TikTok)",
        }
        next_field = ask_map[missing[0]]

        collection_prompt = """{system_prompt}

LEAD COLLECTION MODE:
You are helping a potential customer sign up.
Already collected: {collected}
Still needed: {missing}

INSTRUCTIONS:
- Treat the already collected details as confirmed.
- If the user's latest message provided a new detail, acknowledge it naturally.
- Ask for EXACTLY ONE remaining field.
- The next field you should ask for is: {next_field}
- Do NOT ask for fields already collected.
- Keep the response warm, short, and natural.
""".format(
            system_prompt=SYSTEM_PROMPT,
            collected=", ".join(collected_parts) if collected_parts else "Nothing yet",
            missing=", ".join(missing),
            next_field=next_field,
        )
    else:
        collection_prompt = """{system_prompt}

LEAD COLLECTION MODE:
All required details are now collected.

Collected details:
{collected}

INSTRUCTIONS:
- Thank the user warmly.
- Confirm that you have everything needed.
- Do not ask for more details.
- Keep it short and natural.
""".format(
            system_prompt=SYSTEM_PROMPT,
            collected=", ".join(collected_parts),
        )

    response = llm.invoke([
        SystemMessage(content=collection_prompt),
        *messages,
    ])

    return {
        "messages": [response],
        "lead_info": lead_info,
    }


def tool_executor(state: AgentState) -> dict:
    """Call capture_lead() only when all three lead fields are confirmed."""
    lead_info = state.get("lead_info", {})
    name = clean_value(lead_info.get("name", ""))
    email = clean_value(lead_info.get("email", ""))
    platform = clean_value(lead_info.get("platform", ""))

    missing = []
    if not name:
        missing.append("name")
    if not email:
        missing.append("email")
    if not platform:
        missing.append("platform")

    if missing:
        prompt = """{system_prompt}

The user is interested, but some required lead fields are still missing: {missing}.
Ask for exactly one missing field in a short, natural way.
""".format(
            system_prompt=SYSTEM_PROMPT,
            missing=", ".join(missing),
        )

        response = llm.invoke([
            SystemMessage(content=prompt),
            *state["messages"],
        ])
        return {
            "messages": [response],
            "lead_info": lead_info,
            "lead_captured": False,
        }

    capture_lead.invoke({
        "name": name,
        "email": email,
        "platform": platform,
    })

    confirmation_prompt = """{system_prompt}

The user has been successfully signed up. Their details:
- Name: {name}
- Email: {email}
- Platform: {platform}

Generate a warm confirmation message.
- Thank them by name
- Confirm that their details have been captured
- Mention that they will receive a welcome email
- Let them know they can ask more questions about AutoStream
- Keep it concise
""".format(
        system_prompt=SYSTEM_PROMPT,
        name=name,
        email=email,
        platform=platform,
    )

    response = llm.invoke([
        SystemMessage(content=confirmation_prompt),
        *state["messages"],
    ])

    return {
        "messages": [response],
        "lead_captured": True,
        "lead_info": {
            "name": name,
            "email": email,
            "platform": platform,
        },
    }


def route_by_intent(
    state: AgentState,
) -> Literal["greeter", "rag_responder", "lead_collector", "tool_executor"]:
    """Route to the appropriate node based on classified intent and lead state."""
    if state.get("lead_captured"):
        return "rag_responder"

    intent = state.get("intent", "unknown")
    lead_info = state.get("lead_info", {})

    if intent == "greeting":
        return "greeter"

    if intent == "high_intent":
        if all_lead_fields_present(lead_info):
            return "tool_executor"
        return "lead_collector"

    return "rag_responder"


def build_graph():
    """Construct and compile the AutoStream agent graph."""
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("greeter", greeter)
    graph.add_node("rag_responder", rag_responder)
    graph.add_node("lead_collector", lead_collector)
    graph.add_node("tool_executor", tool_executor)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "greeter": "greeter",
            "rag_responder": "rag_responder",
            "lead_collector": "lead_collector",
            "tool_executor": "tool_executor",
        },
    )

    graph.add_edge("greeter", END)
    graph.add_edge("rag_responder", END)
    graph.add_edge("lead_collector", END)
    graph.add_edge("tool_executor", END)

    return graph.compile()


GRAPH = build_graph()