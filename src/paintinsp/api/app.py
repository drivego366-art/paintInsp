"""
FastAPI application factory.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from paintinsp.config.loader import get_config
from paintinsp.database.connection import close_database, init_database
from paintinsp.utils.logging import get_logger, setup_logging

logger = get_logger("paintinsp.api")

_START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup / shutdown."""
    config = get_config()
    setup_logging(
        level=config.logging.level,
        log_dir=config.logging.log_dir,
        json_format=config.logging.json_format,
    )

    await init_database(database_url=config.database.url, echo=config.database.echo)
    logger.info(f"database_initialised url={config.database.sqlite_path}")

    from paintinsp.inference.engine import InspectionEngine
    engine = InspectionEngine.from_config(config)
    app.state.engine = engine
    app.state.config = config
    app.state.start_time = _START_TIME

    logger.info(f"paintinsp_api_started version={config.version}")
    yield

    await close_database()
    logger.info("paintinsp_api_shutdown")


def create_app() -> FastAPI:
    config = get_config()

    app = FastAPI(
        title="PaintInsp AI API",
        description=(
            "AI-Based Industrial Paint Surface Defect Inspection System. "
            "Detects, classifies, and measures 27+ paint defects with automated PASS/FAIL decisions."
        ),
        version=config.version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── Middleware ────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - t0) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        return response

    # ── Exception handlers ────────────────────────────────────
    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(FileNotFoundError)
    async def not_found(request: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def generic(request: Request, exc: Exception) -> JSONResponse:
        logger.error(f"unhandled_exception error={exc} path={request.url}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    # ── Routers ───────────────────────────────────────────────
    from paintinsp.api.routes.health import router as health_router
    from paintinsp.api.routes.inspection import router as inspection_router
    from paintinsp.api.routes.statistics import router as stats_router
    from paintinsp.api.routes.reports import router as reports_router
    from paintinsp.api.routes.training import router as training_router

    app.include_router(health_router, tags=["Health"])
    app.include_router(inspection_router, prefix="/inspect", tags=["Inspection"])
    app.include_router(stats_router, prefix="/statistics", tags=["Statistics"])
    app.include_router(reports_router, prefix="/reports", tags=["Reports"])
    app.include_router(training_router, prefix="/train", tags=["Training"])

    # ── Dashboard (static files) ──────────────────────────────
    dashboard_dir = Path(config.api.dashboard_dir)
    if dashboard_dir.exists():
        app.mount("/dashboard", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")
        logger.info(f"dashboard_mounted dir={dashboard_dir}")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    cfg = get_config()
    uvicorn.run("paintinsp.api.app:app", host=cfg.api.host, port=cfg.api.port, reload=cfg.api.reload)
