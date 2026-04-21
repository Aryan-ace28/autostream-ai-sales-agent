"""AgentState definition for the AutoStream sales agent."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class LeadInfo(TypedDict, total=False):
    """Optional lead information collected during conversation."""
    name: str
    email: str
    platform: str


class AgentState(TypedDict):
    """
    Full state for the AutoStream sales agent graph.

    Attributes:
        messages: Conversation history managed by LangGraph's add_messages reducer.
        intent: Classified intent of the latest user message.
        lead_info: Partially or fully collected lead information.
        lead_captured: Whether the lead has been successfully captured via the tool.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    intent: Literal["greeting", "product_inquiry", "high_intent", "unknown"]
    lead_info: LeadInfo
    lead_captured: bool
