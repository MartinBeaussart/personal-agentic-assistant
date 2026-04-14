"""
Tests for app.agents.base — Embedding and AgentSelector.

app.models is mocked in conftest.py so Ollama / CUDA are never touched.
Each test that instantiates AgentSelector patches embed_query to return
concrete float vectors so NumPy can do real cosine-similarity arithmetic.
"""
import numpy as np
import pytest
from unittest.mock import patch

from app.agents.base import Embedding, AgentSelector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit(dim, axis):
    """Return a unit vector along `axis` in R^dim."""
    v = [0.0] * dim
    v[axis] = 1.0
    return v


def _make_selector(agent_emb: list):
    """
    Build an AgentSelector whose embed_query/aembed_query always returns `agent_emb`
    (used to pre-compute agent description embeddings during __init__).
    """
    with patch("app.agents.base.embeddings") as mock_emb:
        mock_emb.embed_query.return_value = agent_emb
        selector = AgentSelector(similarity_threshold=0.3, max_agents=2)
    return selector


# ---------------------------------------------------------------------------
# Embedding.cosine_similarity
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def setup_method(self):
        self.emb = Embedding()

    def test_identical_vectors_score_one(self):
        v = [1.0, 2.0, 3.0]
        score = self.emb.cosine_similarity(v, v)
        assert pytest.approx(score, abs=1e-6) == 1.0

    def test_opposite_vectors_score_minus_one(self):
        v = [1.0, 0.0, 0.0]
        score = self.emb.cosine_similarity(v, [-1.0, 0.0, 0.0])
        assert pytest.approx(score, abs=1e-6) == -1.0

    def test_orthogonal_vectors_score_zero(self):
        score = self.emb.cosine_similarity([1.0, 0.0], [0.0, 1.0])
        assert pytest.approx(score, abs=1e-6) == 0.0

    def test_zero_vector_returns_zero(self):
        assert self.emb.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
        assert self.emb.cosine_similarity([1.0, 2.0], [0.0, 0.0]) == 0.0

    def test_result_clamped_to_valid_range(self):
        # Floating-point errors can push dot / (|a||b|) slightly outside [-1, 1]
        v = [1e-9] * 100
        score = self.emb.cosine_similarity(v, v)
        assert -1.0 <= score <= 1.0

    def test_scaling_does_not_affect_result(self):
        v1 = [1.0, 0.0]
        v2 = [0.5, 0.5]
        s1 = self.emb.cosine_similarity(v1, v2)
        s2 = self.emb.cosine_similarity([100.0, 0.0], [0.5, 0.5])
        assert pytest.approx(s1, abs=1e-6) == s2


# ---------------------------------------------------------------------------
# AgentSelector — initialization
# ---------------------------------------------------------------------------

class TestAgentSelectorInit:
    def test_agent_embeddings_populated(self):
        selector = _make_selector(_unit(3, 0))
        assert len(selector.agent_embeddings) > 0

    def test_agent_embeddings_keyed_by_registry_ids(self):
        from app.agents.utils import AGENT_REGISTRY
        selector = _make_selector(_unit(3, 0))
        for agent_id in AGENT_REGISTRY:
            assert agent_id in selector.agent_embeddings

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            with patch("app.agents.base.embeddings"):
                AgentSelector(similarity_threshold=1.5)

    def test_negative_max_agents_raises(self):
        with pytest.raises(ValueError):
            with patch("app.agents.base.embeddings"):
                AgentSelector(max_agents=-1)


# ---------------------------------------------------------------------------
# AgentSelector.select_agent
# ---------------------------------------------------------------------------

class TestSelectAgent:
    def test_returns_string_agent_id(self):
        selector = _make_selector(_unit(3, 0))

        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(3, 0)
            result = selector.select_agent("hello")

        assert isinstance(result, str)
        assert result in selector.agents

    def test_selects_highest_similarity_agent(self):
        """With one registered agent, it should always be returned."""
        selector = _make_selector(_unit(4, 0))

        # Query perfectly aligned with the agent's stored embedding
        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(4, 0)
            result = selector.select_agent("any query")

        assert result == "general_conversation"


# ---------------------------------------------------------------------------
# AgentSelector.select_multiple_agents
# ---------------------------------------------------------------------------

class TestSelectMultipleAgents:
    def test_returns_list(self):
        selector = _make_selector(_unit(3, 0))

        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(3, 0)
            result = selector.select_multiple_agents("anything")

        assert isinstance(result, list)

    def test_result_items_have_name_key(self):
        selector = _make_selector(_unit(3, 0))

        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(3, 0)
            result = selector.select_multiple_agents("anything")

        for item in result:
            assert "name" in item

    def test_below_threshold_still_returns_fallback(self):
        """
        Even when similarity is below threshold, the fallback guarantees at
        least one agent is returned.
        """
        selector = _make_selector(_unit(4, 0))

        # Query orthogonal to the agent's embedding → similarity = 0 < 0.3
        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(4, 1)
            result = selector.select_multiple_agents("low similarity query")

        assert len(result) >= 1

    def test_respects_max_agents_limit(self):
        selector = _make_selector(_unit(3, 0))
        selector.max_agents = 1

        with patch("app.agents.base.embeddings") as mock_emb:
            mock_emb.embed_query.return_value = _unit(3, 0)
            result = selector.select_multiple_agents("query")

        assert len(result) <= 1
