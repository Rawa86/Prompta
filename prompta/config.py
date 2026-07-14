"""Configuration constants for Prompta."""

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BM25_DATASET = "msmarco_passage"
BM25_INDEX = "terrier_stemmed"
BM25_NUM_RESULTS = 1000
RRF_K = 40
RANDOM_SEED = 42

DATASETS = {
    "dl2019": "msmarco-passage/trec-dl-2019/judged",
    "dl2020": "msmarco-passage/trec-dl-2020/judged",
    "dlhard": "msmarco-passage/trec-dl-hard",
}

STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in", "on", "for", "to", "do", "does", "did",
    "are", "was", "were", "and", "or", "vs", "how", "why", "who", "from", "when", "where",
    "can", "you", "your", "with", "without", "by", "as", "at", "this", "that", "these", "those",
    "between", "into", "about", "there", "their", "its", "be", "being", "been", "which",
    "tell", "me", "about",
}

ARTIFACT_PHRASES = [
    "do not", "return only", "output only", "json", "instruction",
    "candidate", "context", "keyword", "keywords", "query:",
    "answer:", "here is", "here's", "great job", "this version",
    "apply the transformation", "transformation rule", "lowercase",
    "uppercase", "use exact", "use plural", "ensure the",
    "retrieval-oriented", "reformulated search query",
]

PROMPTA_GENQR_INSTRUCTIONS = [
    "Improve search effectiveness by suggesting expansion terms for the query.",
    "Recommend expansion terms that improve sparse retrieval results.",
    "Suggest useful answer-bearing keywords for the query.",
    "Maximize search utility by proposing relevant expansion phrases.",
    "Enhance lexical matching by adding meaningful related terms.",
    "Generate concise retrieval-oriented expansion phrases.",
    "Improve BM25 retrieval by suggesting precise query expansion terms.",
    "Suggest disambiguating terms that preserve the query intent.",
]

PROMPTA_FEWSHOT_EXAMPLES = [
    {
        "query": "what is differential privacy",
        "keywords": "privacy protection, statistical disclosure, noise addition, data anonymization",
    },
    {
        "query": "difference between fiber optic and copper cable",
        "keywords": "data transmission, bandwidth, signal loss, latency, network infrastructure",
    },
    {
        "query": "why do lithium ion batteries degrade",
        "keywords": "battery aging, charge cycles, capacity fade, electrode degradation",
    },
]
