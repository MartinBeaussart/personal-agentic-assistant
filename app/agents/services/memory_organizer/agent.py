from app.state import AssistantState
from app.agents.base import Embedding
from app.agents.base import ModelLLM
from app.db.database import DatabaseManager
import uuid
import yaml
import logging
import asyncio
from app.agents.utils import singleton
from app.tools.utils import get_precise_label
from .database import get_conversation_batch, add_narrative_and_structured_memory, cleanup_temp_entries, create_child_parent_relation, insert_memory_entry
from .llm import summarize_conversations, extract_facts, create_prompt_subject_summary

logger = logging.getLogger(__name__)


@singleton
class AgentConversationsReminder(ModelLLM, Embedding):
    """Agent responsible for summarizing conversations and storing them in structured memory.

    This agent handles:
    - Summarizing conversations for long-term memory
    - Extracting stable facts from conversations
    - Storing both narrative and structured memory in PostgreSQL
    """

    def __init__(self, nb_convs_to_summarize: int = 3):
        """Initialize the conversations reminder agent.

        Args:
            nb_convs_to_summarize (int): Number of conversations to summarize
        """
        ModelLLM.__init__(self)
        Embedding.__init__(self)

        self.nb_convs_to_summarize = nb_convs_to_summarize
        self.db_manager = DatabaseManager()
        self.nb_conv_summarize_per_subject = 10
        self.round_before_subjects_updade = 1

        with open("app/agents/services/memory_organizer/agent.yml", "r") as file:
            agent_yml = yaml.safe_load(file)

        self.subjects = agent_yml["subjects"]

    async def update_conversations(self, state: AssistantState) -> AssistantState:
        """Update conversation memory with new conversation data.

        Schedules memory updates as a background task on the current event loop,
        so it does not block the response.

        Args:
            state (AssistantState): Current assistant state

        Returns:
            AssistantState: Unchanged state (memory updates are fire-and-forget)
        """
        messages = state["messages"]

        async def _async_work():
            summarized_conversation = await summarize_conversations(messages)
            facts_in_conversation = await extract_facts(messages)
            add_narrative_and_structured_memory(summarized_conversation, facts_in_conversation)
            await self.create_subject_graphs()

        asyncio.create_task(_async_work())

        return state

    def get_latest_conversation(self, limit: int = 10) -> tuple[list[str], list[str]]:
        """Retrieve latest conversations and their structured information.

        Args:
            limit (int): Maximum number of conversations to retrieve

        Returns:
            tuple[list[str], list[str]]: Tuple of (conversation summaries, structured facts)
        """
        with self.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT cm.summary, cm.date_end, cm.id, sm.key_text, sm.value_text
                    FROM (
                        SELECT summary, date_end, id
                        FROM conversation_memory
                        WHERE layer = 0
                        ORDER BY date_end DESC
                        LIMIT %s
                    ) cm
                    LEFT JOIN structured_memory sm ON sm.conversation_id = cm.id
                    """,
                    (limit,),
                )
                rows = cur.fetchall()

        seen_ids = {}
        structured_infos_set = set()
        for summary, date_end, conv_id, key_text, value_text in rows:
            if conv_id not in seen_ids:
                seen_ids[conv_id] = f"Conversation {get_precise_label(date_end)} ({str(date_end)}): {summary}"
            if key_text is not None:
                structured_infos_set.add(f"{key_text}: {value_text}")

        latest_conversations = list(seen_ids.values())
        structured_infos = list(structured_infos_set)

        return latest_conversations, structured_infos

    async def create_subject_graphs(self) -> None:
        """
        Process conversation memories into hierarchical summaries based on subject.

        Args:
            k: Number of conversations to group per batch
            subject: The subject around which to organize memories

        Returns:
            None but creates new entries in the database layers
        """

        self.round_before_subjects_updade -= 1

        if self.round_before_subjects_updade > 0:
            return
        else:
            self.round_before_subjects_updade = self.nb_conv_summarize_per_subject

        for subject in self.subjects:
            child_layer = 0
            continue_loop = True
            while continue_loop:
                try:
                    # Get initial conversations and child relations
                    results = get_conversation_batch(child_layer, subject)

                    if len(results) == 1 and child_layer != 0:
                        continue_loop = False
                        break

                    # Remove old temporary entries for the next layer
                    cleanup_temp_entries(subject, child_layer + 1)

                    # Process in batches
                    for i in range(0, len(results), self.nb_conv_summarize_per_subject):
                        await self._create_summary_entry(results[i : i + self.nb_conv_summarize_per_subject], subject, self.nb_conv_summarize_per_subject, child_layer + 1)

                except Exception as e:
                    # Log any errors that occur during processing
                    logger.info(f"Error processing memory graph: {str(e)}")
                    continue_loop = False

                finally:
                    child_layer += 1

    async def _create_summary_entry(self, batch: list, subject: dict, k: int, layer: int) -> None:
        """Create a new summary entry from a conversation batch."""
        # Generate unique ID for the new summary
        parent_id = str(uuid.uuid4())

        # Calculate time boundaries
        date_start = min(item[3] for item in batch)
        date_end = max(item[4] for item in batch)

        # Check if temporal
        temp = False if len(batch) == k else True

        # Prepare prompt and generate summary
        prompt = create_prompt_subject_summary(batch, subject)
        summary = await self.large_llm.ainvoke(prompt)
        embedding = await self.embeddings.aembed_query(summary)

        # Create new memory entry and relationships
        insert_memory_entry(parent_id, summary, embedding, subject, date_start, date_end, temp, layer)

        for single in batch:
            create_child_parent_relation(parent_id, single[0], subject, temp, layer)


    def get_latest_summaries_subjects(self):
        """
        Retrieve the latest conversation summaries for each subject.

        This method fetches the most recent conversation summaries for each subject
        from the database, using a window function to rank conversations by layer
        (higher layer numbers represent more recent conversations). It returns
        a list of formatted summary strings for each subject.

        Returns:
            list[str]: A list of formatted strings containing subject names and their latest summaries.
                    Each string follows the format: "Subject: {subject_name}. Summary: {summary}\n\n"
        """
        subject_names = [subject["name"] for subject in self.subjects]
        logger.info("Start: get_latest_summaries_subjects()")

        with self.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                        WITH ranked_conversations AS (
                            SELECT 
                                id,
                                subject_text,
                                summary,
                                layer,
                                ROW_NUMBER() OVER (
                                    PARTITION BY subject_text 
                                    ORDER BY layer DESC
                                ) as rn
                            FROM conversation_memory
                            WHERE subject_text = ANY(%s)
                        )
                        SELECT 
                            id,
                            subject_text,
                            summary,
                            layer
                        FROM ranked_conversations
                        WHERE rn = 1;
                        """,
                    (subject_names,),
                )
                result = cur.fetchall()
        logger.info(f"Retrieved latest summaries for subjects: {result}")
        return [f"Subject: {x[1]}. Summary: {x[2]}\n\n" for x in result]
