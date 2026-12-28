import os

# Provide dummy env vars so imports don't raise missing-key errors
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ.setdefault("CHROMA_PERSIST_DIR", "/tmp/rag_test_chroma")
os.environ.setdefault("UPLOAD_DIR", "/tmp/rag_test_uploads")
