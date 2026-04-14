from typing import TypedDict
from typing import Annotated
from langchain_core.messages import BaseMessage

class AssistantState(TypedDict, total=False):
    """
    Typed dictionary representing the state of the assistant.
    
    This state is used to track conversation history, selected agents for 
    multi-agent interactions, recent conversations, and extracted information.
    
    Attributes:
        messages: List of conversation messages
        selected_agents: List of agent IDs selected for multi-agent requests
        latest_conversations: List of recent conversations before the current one
        structured_infos: List of extracted facts from the conversation
    """
    messages: Annotated[list[BaseMessage], "The messages in the conversation"]
    selected_agents: Annotated[list[dict], "The selected agents for multi-agent requests"]
    latest_conversations: Annotated[list[str], "The latest conversations before the current one"]
    structured_infos: Annotated[list[str], "The latest facts that have been extracted from the latest conversations"]
    latest_summaries_subjects: Annotated[list[str], "The summaries of the wanted subjects"]