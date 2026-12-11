"""Start the app:  python run.py   ->  http://127.0.0.1:8000"""
import os
import webbrowser
import threading

import uvicorn

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", 8000))
    if os.getenv("OPEN_BROWSER", "1") == "1":
        threading.Timer(2.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
