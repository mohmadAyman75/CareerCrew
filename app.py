"""
app.py  —  entry point for a Hugging Face Space with the Gradio SDK (the free tier; Docker Spaces need billing).

The Space runs `python app.py` and serves whatever listens on port 7860. That is our FastAPI app
(api/main.py: the API at /api, the web UI at /), unchanged: no Gradio interface is used or mounted.
One process, one worker: sessions and the LangGraph checkpointer live in this process's memory.

Locally the same works:  venv/Scripts/python.exe app.py   then open http://127.0.0.1:7860/
"""

import os

import uvicorn

from api.main import app

if __name__ == "__main__":
    # HF sets GRADIO_SERVER_NAME/PORT (0.0.0.0:7860) for Gradio Spaces
    uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")), workers=1)
