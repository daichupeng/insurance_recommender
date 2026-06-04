FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1

# Copy configuration files first to cache the installation layer
COPY pyproject.toml uv.lock ./

# Install dependencies and the project itself
RUN uv sync --frozen

# Install Playwright browsers
RUN uv run playwright install --with-deps chromium

# Copy the rest of the code
COPY . .

# Run the application
CMD ["uv", "run", "main.py"]
