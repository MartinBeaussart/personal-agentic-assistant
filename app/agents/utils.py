# app/agents/utils.py
"""
Utility functions for agent management and cross-agent communication
"""

from typing import Any

def singleton(cls):
    instances = {}

    def wrapper(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return wrapper

AGENT_REGISTRY: dict[str, dict[str, Any]] = {
    "general_conversation": {
        "name": "General Conversation Agent",
        "description": """You are a conversational agent that can access past conversations to answer the user. Only answer the question, don't speak for nothing asked. you excel at:
- General questions about daily life, hobbies, and interests
- Helping with general advice and life tips
- Keeping short answers and being concise
- Giving stoic answer and avoiding fake small talk

You are perfect for users who want to chat casually, have general questions about life, culture, or personal interests.""",
        "examples": [
            "How are you today?",
            "Tell me a joke",
            "What's the weather like?",
            "I'm feeling stressed",
            "What should I do this weekend?",
            "Tell me about your day"
        ],
    },
}
