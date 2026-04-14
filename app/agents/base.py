from typing import List, Dict, Any
import logging
import torch
from app.agents.utils import AGENT_REGISTRY
import numpy as np
from app.models import light_llm, large_llm, embeddings, reranker_model, tokenizer

logger = logging.getLogger(__name__)


class ModelLLM:
    """Uses embeddings to select the most appropriate agent(s) for a user query"""

    def __init__(self):
        self.light_llm = light_llm
        self.large_llm = large_llm


class Embedding:
    """Uses embeddings to select the most appropriate agent(s) for a user query"""

    def __init__(self):
        self.embeddings = embeddings

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors

        Args:
            vec1: First vector as list of floats
            vec2: Second vector as list of floats

        Returns:
            float: Cosine similarity score between -1 and 1

        Note:
            Returns 0 if either vector has zero magnitude to avoid division by zero
        """
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)

        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)

        # Handle zero norm cases
        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = dot_product / (norm1 * norm2)

        # Ensure similarity is within valid range [-1, 1]
        return np.clip(similarity, -1.0, 1.0)

    def ollama_rerank(self, query, chunks, top_k=5) -> List:        

        pairs = [[query, doc] for doc in chunks] # TODO maybe do a batch here to avoid memory issues

        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(reranker_model.device)

        with torch.no_grad():
            scores = reranker_model(**inputs).logits.squeeze(-1)

        scores = scores.tolist()

        ranked = sorted(
            [{"document": d, "score": s} for d, s in zip(chunks, scores)],
            key=lambda x: x["score"],
            reverse=True
        )

        return ranked
   


class AgentSelector(Embedding):
    """Uses embeddings to select the most appropriate agent(s) for a user query

    This class implements agent selection using cosine similarity between
    user messages and agent description embeddings.

    Attributes:
        agent_embeddings: Dictionary mapping agent IDs to their embeddings
        similarity_threshold: Minimum similarity score for agent selection
        max_agents: Maximum number of agents to return
        agents: Registry of available agents
    """

    def __init__(self, similarity_threshold: float = 0.3, max_agents: int = 2):
        super().__init__()
        self.agent_embeddings = {}
        self.similarity_threshold = similarity_threshold
        self.max_agents = max_agents
        self.agents = AGENT_REGISTRY

        # Validate parameters
        if self.max_agents < 0:
            raise ValueError("max_agents must be non-negative")

        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be between 0 and 1")

        self.initialize_agent_embeddings()

    def _create_agent_description(self, agent_info: Dict[str, Any]) -> str:
        """Create a comprehensive description for embedding from agent information

        Args:
            agent_info: Dictionary containing agent information

        Returns:
            str: Combined description including name, description, and examples
        """
        # Create a comprehensive description for embedding
        description = f"{agent_info['name']}: {agent_info['description']}"

        # Add examples to the description
        examples_text = "Examples of queries I handle: " + "; ".join(
            agent_info["examples"]
        )
        full_description = f"{description} {examples_text}"

        return full_description

    def _calculate_similarities(self, user_message: str) -> Dict[str, float]:
        """Calculate similarity scores between user message and all agent embeddings

        Args:
            user_message: The user's input message

        Returns:
            Dict[str, float]: Mapping of agent IDs to similarity scores

        Raises:
            Exception: If embedding generation fails
        """
        try:
            # Create embedding for user message
            user_embedding = self.embeddings.embed_query(user_message)

            # Calculate similarities with all agents
            similarities = {}
            for agent_id, agent_embedding in self.agent_embeddings.items():
                similarity = self.cosine_similarity(user_embedding, agent_embedding)
                similarities[agent_id] = similarity

            return similarities

        except Exception as e:
            logger.error(f"Failed to calculate similarities for message: {e}")
            raise  # Re-raise to let caller handle the error

    def initialize_agent_embeddings(self) -> None:
        """Create embeddings for all agent descriptions.

        This method processes all registered agents and creates embeddings
        for their descriptions to enable similarity matching.

        Raises:
            Exception: If embedding generation fails for any agent
        """
        logger.info("Initializing agent embeddings...")

        if not self.agents:
            logger.warning("No agents found in registry")
            return

        for agent_id, agent_info in self.agents.items():
            try:
                full_description = self._create_agent_description(agent_info)
                embedding = self.embeddings.embed_query(full_description)
                self.agent_embeddings[agent_id] = embedding
                logger.info(f"Created embedding for {agent_info['name']}")
            except Exception as e:
                logger.error(f"Failed to create embedding for {agent_info['name']}: {e}")
                raise

    def select_agent(self, user_message: str) -> str:
        """Select the most appropriate agent based on user message similarity (single agent mode)

        Args:
            user_message: The user's input message

        Returns:
            str: ID of the selected agent

        Raises:
            Exception: If similarity calculation fails or no agents are available
        """
        try:
            # Calculate similarities
            similarities = self._calculate_similarities(user_message)

            # Find the agent with highest similarity
            best_agent = max(similarities.items(), key=lambda x: x[1])

            logger.debug(f"Agent selection results for '{user_message[:50]}...':")
            for agent_id, similarity in sorted(
                similarities.items(), key=lambda x: x[1], reverse=True
            ):
                agent_name = self.agents[agent_id]["name"]
                logger.debug(f"  {agent_name}: {similarity:.3f}")

            return best_agent[0]

        except Exception as e:
            logger.error(f"Agent selection failed: {e}")
            raise

    def select_multiple_agents(self, user_message: str) -> List[str]:
        """Select multiple appropriate agents based on user message similarity.

        This method identifies the top N agents (where N is defined by max_agents)
        whose descriptions are most similar to the user's input message, based on
        cosine similarity between embeddings. Agents must meet the similarity threshold
        to be considered.

        Args:
            user_message (str): The user's input message to match against agent descriptions

        Returns:
            List[str]: A list of agent IDs that match the user's query based on similarity scores
                       Returns at most max_agents agents, or at least the top agent if no agents
                       meet the threshold

        Raises:
            Exception: If similarity calculation fails or embedding generation fails

        Example:
            >>> selector = AgentSelector(similarity_threshold=0.3, max_agents=3)
            >>> agents = selector.select_multiple_agents("How to debug Python code?")
            >>> print(agents)
            ['debugger_agent', 'python_help_agent', 'coding_assistant']
        """
        try:
            # Calculate similarity scores between user message and all agent embeddings
            similarities = self._calculate_similarities(user_message)

            # Sort agents by similarity score in descending order (highest first)
            sorted_agents = sorted(
                similarities.items(), key=lambda x: x[1], reverse=True
            )

            # Select agents meeting the similarity threshold and within max_agents limit
            selected_agents = []
            for agent_id, similarity in sorted_agents:
                # Stop selecting if we've reached max_agents limit
                if len(selected_agents) >= self.max_agents:
                    break

                # Include agent if it meets the similarity threshold
                if similarity >= self.similarity_threshold:
                    selected_agents.append(agent_id)

            # Fallback: If no agents meet threshold, return the highest scoring agent
            if not selected_agents and sorted_agents:
                selected_agents = [sorted_agents[0][0]]
                logger.debug(
                    f"No agents met threshold of {self.similarity_threshold}, "
                    f"returning top agent '{self.agents[selected_agents[0]]['name']}' with score {sorted_agents[0][1]:.3f}"
                )
            # Edge case: If no agents at all (shouldn't happen with proper initialization)
            elif not selected_agents and not sorted_agents:
                logger.warning(
                    "No agents available for selection - empty agent registry"
                )
                return []

            # Log detailed analysis of the selection process
            logger.debug(
                f"Multi-agent selection results for message: '{user_message[:50]}...'"
            )
            logger.debug("   Similarity Analysis:")
            for agent_id, similarity in sorted_agents:
                agent_name = self.agents[agent_id]["name"]
                status = (
                    "✅ SELECTED" if agent_id in selected_agents else "❌ NOT SELECTED"
                )
                threshold_status = (
                    "≥" if similarity >= self.similarity_threshold else "<"
                )
                logger.debug(
                    f"     {agent_name}: {similarity:.3f} {threshold_status} {self.similarity_threshold} {status}"
                )

            logger.debug("Selection Criteria:")
            logger.debug(f"   • Similarity threshold: {self.similarity_threshold}")
            logger.debug(f"   • Max agents: {self.max_agents}")
            logger.debug(
                f"   • Agents meeting threshold: {len([a for a, s in sorted_agents if s >= self.similarity_threshold])}"
            )
            logger.debug(f"   • Agents selected: {len(selected_agents)}")

            # Log the final selected agents for debugging purposes
            selected_agent_names = [
                self.agents[agent_id]["name"] for agent_id in selected_agents
            ]
            logger.info(
                f"Selected agents for query '{user_message[:30]}...': {selected_agent_names}"
            )

            # Fix the return type to match the expected format
            selected_agents = [{'name': agent_id} for agent_id in selected_agents]

            return selected_agents

        except Exception as e:
            logger.error(
                f"Multi-agent selection failed for message '{user_message[:30]}...': {e}"
            )
            raise