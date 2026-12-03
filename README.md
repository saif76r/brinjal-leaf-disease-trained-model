# Brinjal Leaf Disease: FastAPI + Web UI

Photo upload / camera UI (Bangla) + `/predict` API, powered by ONNX Runtime.

## Folder
```
main.py
classes.txt
brinjal_single.onnx    <-- YOU add this (from Colab)
requirements.txt
render.yaml
static/index.html
```

## Run on your PC
```
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://127.0.0.1:8000

## Deploy on Render
1. Put `brinjal_single.onnx` in this folder (about 30 MB; normal GitHub push works, limit is 100 MB).
2. Push the folder to a GitHub repo.
3. Render -> New -> Web Service (or Blueprint) -> select the repo.
   - Build: `pip install -r requirements.txt`
   - Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - (render.yaml already contains these.)
4. Open the Render URL. The live-camera button needs HTTPS (Render gives it).

Free plan sleeps after ~15 min idle; first request after sleep takes 30-60 s.

## API
`POST /predict` (multipart field `file`) returns:
```json
{"label":"Healthy","label_bn":"সুস্থ পাতা","confidence":0.93,
 "confident":true,"threshold":0.6,"top3":[...]}
```
`GET /health` returns status + class list. Confidence threshold: env var `CONF_THRESHOLD` (default 0.60).
