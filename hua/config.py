from pathlib import Path

# ---------- Repo ----------
REPOS_DIR = Path("repos")

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php", ".kt", ".swift",
}
DOC_EXTENSIONS = {".md", ".rst", ".mdx"}
ALLOWED_EXTENSIONS = CODE_EXTENSIONS | DOC_EXTENSIONS

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
    ".idea", ".vscode", "site-packages", "vendor", "target",
}
MAX_FILE_SIZE = 200 * 1024  # 200 KB

# ---------- Chunking ----------
CODE_CHUNK_LINES = 60
CODE_OVERLAP = 10
DOC_CHUNK_LINES = 40
DOC_OVERLAP = 5
MIN_CHUNK_CHARS = 30

# ---------- Models ----------
CHAT_MODEL = "qwen2.5-coder:7b"
# CHAT_MODEL = "qwen3:4b"
EMBED_MODEL = "nomic-embed-text"
NUM_CTX = 8192  # context window we will request from Ollama in Step 6

# ---------- Vector store ----------
CHROMA_DIR = "chroma_db"
EMBED_BATCH = 32
MAX_EMBED_CHARS = 6000

# ---------- Retrieval ----------
CANDIDATES = 12      # how many chunks to fetch from the vector store
TOP_K = 6            # default chunks for focused lookups
EXPLAIN_TOP_K = 10   # expanded budget for explain / architecture questions
MAX_DISTANCE = 0.75  # drop chunks that are too far from the query (cosine distance)
TEMPERATURE = 0.1  # low = more faithful to the context

# ---------- Hybrid search ----------
HYBRID = True        # False = vector search only
RRF_K = 60           # standard RRF constant
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.0

# ---------- Code-aware chunking ----------
MAX_UNIT_LINES = 100  # functions/classes longer than this get split
MIN_UNIT_LINES = 12   # units shorter than this are merged with neighbours

# ---------- Reranking ----------
RERANKER = "cross-encoder"   # "cross-encoder", "llm", or "none"
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_POOL = 20             # how many fused candidates get reranked
MIN_CROSS_ENCODER_SCORE = -4.0  # drop clearly irrelevant cross-encoder tail hits
MIN_LLM_RERANK_SCORE = 2.0      # minimum 0..10 score for LLM reranker

# ---------- Test downweighting ----------
TEST_WEIGHT = 0.5            # downweight test files unless query asks about tests
TEST_RERANK_PENALTY = 1.5    # reranker score offset applied to test files

# ---------- Multi-hop retrieval ----------
MULTIHOP = True
MULTIHOP_CHUNKS = 4          # max extra chunks added by second-hop lookups
MAX_HOP_LINES = 70           # cap lines read per resolved symbol snippet

# ---------- Query rewriting ----------
REWRITE = True
REWRITE_WEIGHT = 0.8  # rewritten-query results count slightly less than original-query results

# ---------- Chat memory ----------
MEMORY_TURNS = 3            # how many past Q&A pairs to remember
MEMORY_ANSWER_CHARS = 700   # truncate stored answers to keep the condense prompt small


# ---------- Architecture overview ----------
OVERVIEW = True
OVERVIEW_WEIGHT = 1.5       # overview results count more in fusion for architecture questions
OVERVIEW_SLOTS = 3          # context slots reserved for overview chunks on architecture questions
FILE_OVERVIEW_WEIGHT = 1.2  # file-outline weight for explain/file queries
FILE_OVERVIEW_SLOTS = 2     # reserved file-outline slots on explain/file queries
TREE_DEPTH = 3
MAX_TREE_LINES = 80
MAX_DIR_ENTRIES = 30        # files per directory chunk before it is split
MIN_SUMMARY_LINES = 30      # no file outline for tiny files
MAX_METHODS_PER_CLASS = 25
MAX_SUMMARY_SYMBOLS = 60    # cap on outline lines per file
SUMMARY_SKIP_PARTS = {"tests", "test", "testing", "examples", "docs", "scripts", "benchmarks"}