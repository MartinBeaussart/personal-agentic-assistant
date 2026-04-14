"""
Block heavy dependencies before any app module is imported.

app.models loads a HuggingFace CrossEncoder (CUDA) and OllamaLLM instances at
module level. Replacing it with a MagicMock in sys.modules before collection
lets every test file import app code without requiring a GPU or a running
Ollama server.
"""
import sys
from unittest.mock import MagicMock

_mock_models = MagicMock()
sys.modules.setdefault("app.models", _mock_models)
