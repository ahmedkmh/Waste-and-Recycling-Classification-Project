# Smart Recycle AI — Waste Classification & Segregation (DSC 311)

A unified Deep Learning pipeline comparing **5 architectures** (`MobileNetV2`, `EfficientNetB0`, `ResNet50`, `DenseNet121`, `VGG16`) on a 6-class waste recycling dataset (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`), served through a **FastAPI** backend and a reactive blue **HTML/JS Dashboard**.

## Contributers
<a href="https://github.com/ahmedkmh/Waste-and-Recycling-Classification-Project/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=ahmedkmh/Waste-and-Recycling-Classification-Project" />
</a>

## Quick Start (Windows `cmd` or PowerShell)

1. Create & Activate a virtual environment:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install Dependencies:
   ```cmd
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Run the FastAPI server + Web GUI:
   ```cmd
   .venv\Scripts\python.exe -m uvicorn api.app:app --reload
   ```
4. Open in Browser:
   - **Web Dashboard:** `http://127.0.0.1:8000`
   - **Swagger API Docs:** `http://127.0.0.1:8000/docs`

## Project Structure
- `notebooks/` — 6 English-documented Jupyter notebooks (`00_Data_Split_and_EDA.ipynb` + 5 model notebooks with Feature Extraction, Fine-Tuning, Evaluation, Grad-CAM, TFLite FP16 Quantization, and `docs/metrics.json` export).
- `api/app.py` — FastAPI backend supporting `/health`, `/metrics`, and `/predict` (with latency measurement).
- `frontend/index.html` — Reactive blue English dashboard (Home, Classify & Segregate with Drag & Drop + Webcam, Performance KPIs & Charts, Visual Charts & Quantization Table).
- `models/` — Place trained `*_best.keras` and `*_quant.tflite` files here.
- `docs/` — Automatically populated with `metrics.json` once notebooks finish evaluation.

<!-- readme: contributors -start -->
<!-- readme: contributors -end -->
