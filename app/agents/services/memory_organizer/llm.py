from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage
from app.tools.utils import repair_dict_json
import logging
from app.models import large_llm

logger = logging.getLogger(__name__)


async def summarize_conversations(messages: list[BaseMessage]) -> str:
        """Create a concise factual summary of the conversation.
        
        Args:
            messages (list[BaseMessage]): List of conversation messages
            
        Returns:
            str: Summary of the conversation
        """
        prompt = [
            SystemMessage(
                content=(
                    "You are a conversation summarizer specialized in distinguishing "
                    "between user and system messages. When summarizing, always:\n\n"
                    "- Clearly separate user questions/requests from system responses\n"
                    "- Preserve key decisions, actions, and important context\n"
                    "- Maintain factual accuracy, no opinions, keep it short\n\n"
                    "Summarize this conversation in two distinct sections: "
                    "1) User Messages and 2) System Responses."
                )
            ),
            SystemMessage(
                content=(
                    "User Messages:\n" + 
                    "\n".join(
                        f"User: {m.content}" for m in messages if m.type == "human"
                    ) + 
                    "\n\nSystem Responses:\n" +
                    "\n".join(
                        f"System ({m.type}): {m.content}" for m in messages if m.type != "human"
                    )
                )
            )
        ]

        return await large_llm.ainvoke(prompt)

async def extract_facts(messages: list[BaseMessage]) -> dict:
        """Extract stable facts from conversation messages.

        Args:
            messages (list[BaseMessage]): List of conversation messages

        Returns:
            dict: Extracted facts as key-value pairs
        """
        prompt = [
            SystemMessage(
                content=(
                    "You extract stable facts from conversations.\n"
                    "Return ONLY a valid JSON object.\n"
                    "keys are string and values are string.\n"
                    "Do not include explanations, comments, or markdown.\n"
                    "If no facts are found, return an empty JSON object: {}.\n"
                    'Example: {"user name": "Leo", "user favorite language": "Python", "agent attitude": "calm and respectful"}\n'
                    "Do not infer. Do not guess. Do not include markdown or code fences."
                )
            ),
            HumanMessage(
                content="\n".join(f"{m.type}: {m.content}" for m in messages)
            )
        ]
        return repair_dict_json(await large_llm.ainvoke(prompt))

def create_prompt_subject_summary(batch: list, subject: dict) -> str:
        """Prepare the system prompt for generating a summary."""
        return (
            f"Process the following conversations and generate an organized summary "
            f"for long-term memory based on the subject: \n\n Subject:{subject['name']}. Description: {subject['description']}\n\n"
            "Extract relevant details, noting key points and recurring themes. "
            "Avoid including personal opinions or emotions in the summary. "
            "Keep the summary concise and organized. Use bullet points if necessary.\n\n"
            f"CONVERSATIONS:\n{'\n\n'.join(f'- Conversation {item[3]} - {item[4]}: {item[1]}' for item in batch)}\n\n"
        )