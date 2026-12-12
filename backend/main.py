from fastapi import FastAPI

from backend.routes.analysis import router as analysis_router
from backend.routes.recommendations import router as recommendations_router

app = FastAPI(
    title="DataLens AI API",
    description="Statistical dataset suitability analysis for CSV uploads.",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(analysis_router, prefix="/api")
app.include_router(recommendations_router, prefix="/api")
