from contextlib import asynccontextmanager
from typing import AsyncGenerator


# Simplified lifespan manager for AI-only application (no database)
@asynccontextmanager
async def database_lifespan(app) -> AsyncGenerator[None, None]:
    """Simplified lifespan context manager for FastAPI (no database needed)."""
    # Startup - No database initialization needed for AI-only functionality
    print("🚀 Starting AI Email Classification API...")
    yield
    # Shutdown - No database cleanup needed
    print("🛑 Shutting down AI Email Classification API...")
