from fastapi import FastAPI

app = FastAPI(
    title="F1 Performance Lab API",
    description="Backend API for Formula 1 performance analytics and prediction.",
    version="0.1.0"
)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Welcome to the F1 Performance Lab API",
        "docs_url": "/docs"
    }
