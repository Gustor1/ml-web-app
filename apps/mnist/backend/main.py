from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .app.api import router
from .app.settings import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("apps.mnist.backend.main:app", host="0.0.0.0", port=8000, reload=True)
