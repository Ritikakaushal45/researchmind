from pathlib import Path

VERSION = "3.0"
DATA_DIR = Path("data")
MODELS = ["llama3.2:1b", "llama3.2:3b"]
EMBED_MODEL = "nomic-embed-text"
WORDS_PER_PARAGRAPH = 150      # target given to the model
PAGE_WORDS = 850               # rough words per landscape two-column page
