from app.models import large_llm
from langchain_core.messages import HumanMessage, SystemMessage


async def keep_relevant_informations(user_query: str, informations_to_filter: list, agent_description: str):
    """
    Filter out irrelevant information based on the user's query and agent description.

    For each information, keep only the parts that are relevant to both the user's query and the agent's description.
    If nothing is important then get '' as the result.
    """

    prompt = [
        SystemMessage(
            content=(
                "You are an information filtering assistant.\n"
                "Your task is to extract ONLY the information relevant to the user query and agent description. No explaination of the filtering.\n\n"
                "IMPORTANT RULES:\n"
                "1. ALWAYS prioritize the MOST RECENT information. Compare timestamps\n"
                "2. If multiple pieces of information are relevant, choose the most recent one.\n"
                "3. 'Most recent' means closest in time to the current moment (e.g., hours ago is more recent than yesterday).\n"
                "4. If two pieces conflict, ALWAYS prefer the most recent.\n"
                "5. Do NOT infer or guess, use only provided data.\n"
                "6. Return ONLY the extracted relevant content.\n"
                "7. If nothing is relevant, return an empty string. No need to explain your reasoning.\n"
                "8. Keep the same structure as in the section bellow 'Information to filter'.\n"
            )
        ),
        HumanMessage(
            content=f"""
User Query: {user_query}

Agent Description: {agent_description}

Information to filter:
{informations_to_filter}

---

Instructions:
- Identify all relevant pieces of information.
- From those, SELECT ONLY the MOST RECENT one.
- Return it with enough context to answer the query.

Final Answer:
"""
        ),
    ]

    return await large_llm.ainvoke(prompt)
