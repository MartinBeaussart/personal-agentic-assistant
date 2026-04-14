from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from transformers import AutoTokenizer, AutoModelForSequenceClassification

light_llm = OllamaLLM(
    model="qwen3:0.6b",
    base_url="http://localhost:11434",
    temperature=0.1
)

large_llm = OllamaLLM(
    model="qwen3:8b",
    base_url="http://localhost:11434",
    temperature=0.1
)

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:8b",
    base_url="http://localhost:11434"
)

"""light_embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",
    base_url="http://localhost:11434"
)"""

reranker_model_name = "BAAI/bge-reranker-v2-m3"

tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

reranker_model = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to("cuda")
reranker_model.config.pad_token_id = tokenizer.pad_token_id