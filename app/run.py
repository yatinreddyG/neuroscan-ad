r"""Start the app:  .venv\Scripts\python.exe run.py   (then open http://127.0.0.1:5000)"""
import os

from alz_app import create_app, start_warmup

app = create_app()

if __name__ == "__main__":
    start_warmup(app)                      # load the model in the background so the first scan is fast
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
