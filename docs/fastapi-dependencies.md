# FastAPI Dependencies & Lifespan Guide

FastAPI's dependency injection system (`Depends`) lets you share database connections, authentication checks, pagination parameters, and configuration across route handlers cleanly without global mutable state.

## Declaring Dependencies with Depends

To declare a dependency, write a regular Python function (sync or async) and inject it into a path operation using `Depends(...)`. FastAPI automatically resolves nested dependency trees and passes the return value into your route parameter.

```python
from fastapi import Depends, FastAPI

app = FastAPI()

async def common_pagination(skip: int = 0, limit: int = 20):
    return {"skip": skip, "limit": min(limit, 100)}

@app.get("/items")
async def list_items(pagination: dict = Depends(common_pagination)):
    return pagination
```

FastAPI inspects type annotations on dependency parameters just like route handlers, so query parameters, headers, and request bodies are validated automatically with Pydantic before your route executes.

## Dependencies with Yield for Resource Cleanup

When a dependency opens a resource that must be closed after the response is sent—such as a SQLAlchemy database session or an HTTP client—use a Python generator with `yield`.

```python
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

Code before `yield` runs before the route handler. Code after `yield` runs after the response has been generated, even if the route raised an `HTTPException`. If you need to catch an exception raised inside the endpoint, wrap the `yield` statement in a `try ... except` block and re-raise or convert it into an `HTTPException`.

## Dependency Caching Within a Request

By default, if the same dependency is declared multiple times within a single request (for example, both the route and a sub-dependency depend on `get_current_user`), FastAPI calls it once and caches the return value for the duration of that request.

To force FastAPI to re-execute a dependency every time it appears in the same request tree, pass `use_cache=False`:

```python
async def get_fresh_token(token: str = Depends(fetch_token, use_cache=False)):
    return token
```

Disabling the cache is useful for rotating nonces, per-call counters, or acquiring separate database transactions inside a single request.

## Application Lifespan Events

For expensive resources that should be initialized once at application startup and torn down on shutdown—such as ML models, connection pools, or SDK clients—use the `lifespan` async context manager instead of the deprecated `@app.on_event("startup")` decorator.

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize shared clients
    app.state.http_client = AsyncClient()
    yield
    # Shutdown: release connections cleanly
    await app.state.http_client.aclose()

app = FastAPI(lifespan=lifespan)
```

Everything before `yield` executes before FastAPI starts accepting HTTP traffic. Everything after `yield` runs during graceful shutdown.

## Overriding Dependencies in Tests

FastAPI stores dependency overrides in `app.dependency_overrides`, a dictionary mapping the original dependency callable to a mock or fake callable. This lets you test routes without hitting a live database or external API.

```python
def fake_get_db():
    yield InMemorySession()

app.dependency_overrides[get_db] = fake_get_db
```

Always clear `app.dependency_overrides.clear()` in your test teardown (or pytest fixture) so overrides do not leak between test cases.
