# FastAPI Middleware, CORS & Error Handling

Middleware and exception handlers let you enforce cross-cutting concerns—such as CORS headers, request timing, correlation IDs, and consistent error envelopes—across every endpoint in your FastAPI service.

## Configuring CORSMiddleware

Browsers block cross-origin `fetch()` calls unless the server explicitly permits the frontend origin. Add `CORSMiddleware` using `app.add_middleware(...)`:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://app.example.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
```

Never combine `allow_origins=["*"]` with `allow_credentials=True`. The CORS specification forbids wildcard origins when cookies or `Authorization` credentials are sent, and browsers will reject the response.

## Custom HTTP Middleware Execution Order

Custom middleware registered with `@app.middleware("http")` wraps each incoming request and outgoing response. When multiple middlewares are added, they execute in **LIFO (last-in, first-out)** order on the way in, and reverse order on the way out—like concentric onion layers.

```python
import time
from fastapi import Request

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response
```

Because `CORSMiddleware` must attach headers even to error responses, register `CORSMiddleware` last (outermost) so it wraps your custom middleware.

## Raising HTTPException vs Custom Exception Handlers

Use `HTTPException` for expected client errors such as `404 Not Found` or `403 Forbidden`. You can include custom headers like `WWW-Authenticate` when returning `401 Unauthorized`:

```python
from fastapi import HTTPException, status

raise HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Invalid or expired bearer token",
    headers={"WWW-Authenticate": "Bearer"},
)
```

For domain-specific exceptions (such as `QuotaExceededError` or `UpstreamTimeoutError`), register a custom handler with `@app.exception_handler(QuotaExceededError)` that returns a `JSONResponse` with a uniform error schema (`error_code`, `message`, `request_id`).

## Handling RequestValidationError

When a client sends invalid JSON or fails Pydantic field validation, FastAPI raises `RequestValidationError` and returns HTTP `422 Unprocessable Entity` by default. You can override this handler to log malformed payloads or return a simplified `400 Bad Request` response:

```python
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "validation_failed", "details": exc.errors()},
    )
```

## Background Tasks vs Task Queues

FastAPI's `BackgroundTasks` lets you run lightweight post-response work—such as sending a confirmation email or writing an audit log—without delaying the HTTP response:

```python
from fastapi import BackgroundTasks

@app.post("/notify")
async def send_notification(email: str, background_tasks: BackgroundTasks):
    background_tasks.add_task(dispatch_email, email)
    return {"status": "queued"}
```

`BackgroundTasks` runs in the same process and is lost if the worker restarts. For long-running jobs, retries, or guaranteed delivery, offload work to a durable queue such as Celery, Dramatiq, or Redis Streams.
