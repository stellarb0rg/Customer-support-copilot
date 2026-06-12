# ============================================================
# Dockerfile — AI Customer Support Copilot API
# ============================================================
# Builds a production-ready image for the FastAPI backend.
# The Streamlit frontend is run as a separate service in docker-compose.
#
# Build:   docker build -t copilot-api .
# Run:     docker run -p 8000:8000 --env-file .env copilot-api
# ============================================================

# Use the official slim Python 3.11 base image for a small footprint.
FROM python:3.11-slim

# Set the working directory inside the container.
WORKDIR /app

# ---- System dependencies -----------------------------------------------
# Install curl so the HEALTHCHECK instruction can call GET /health.
# Clean up apt cache to keep the image lean.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ---- Python dependencies -----------------------------------------------
# Copy requirements first so Docker's layer cache is used on code-only changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Application code --------------------------------------------------
# Copy the full project into the working directory.
COPY . .

# ---- Runtime configuration ---------------------------------------------
# Expose the FastAPI port.
EXPOSE 8000

# Set PYTHONPATH so imports like "from app.config import settings" resolve
# correctly from the /app working directory.
ENV PYTHONPATH=/app

# ---- Health check -------------------------------------------------------
# Poll GET /health every 30 s; mark container unhealthy if it fails
# to respond within 10 s (Requirement 11.6).
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ---- Entrypoint --------------------------------------------------------
# Start the FastAPI application with uvicorn.
# --host 0.0.0.0 makes it accessible from outside the container.
# --workers 1 keeps it simple for a portfolio project.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
