# ── Stage 1: Dependencies ────────────────────────────────────
FROM python:3.12-slim AS deps

WORKDIR /app
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      torch==2.2.0+cpu torchvision==0.17.0+cpu \
      --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Application ─────────────────────────────────────
FROM python:3.12-slim AS app

WORKDIR /app

# Copy installed packages
COPY --from=deps /usr/local/lib/python3.12 /usr/local/lib/python3.12
COPY --from=deps /usr/local/bin /usr/local/bin

# Copy source
COPY src/ src/
COPY configs/ configs/
COPY dashboard/ dashboard/
COPY pyproject.toml .

# Install package
RUN pip install --no-cache-dir -e . --no-deps

# Create runtime directories
RUN mkdir -p database weights logs results data

# Non-root user
RUN useradd -m -u 1000 paintinsp && chown -R paintinsp:paintinsp /app
USER paintinsp

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["paint-api", "--host", "0.0.0.0", "--port", "8000"]
