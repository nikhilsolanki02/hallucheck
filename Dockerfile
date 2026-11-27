FROM python:3.11-slim

# non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# small CPU-only PyTorch, then the rest
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# download the AI models at BUILD time -> app starts fast, no waiting for first user
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification as M; \
n='cross-encoder/nli-deberta-v3-base'; AutoTokenizer.from_pretrained(n); M.from_pretrained(n); \
from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user . .
EXPOSE 7860
CMD ["streamlit", "run", "app_pro.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
