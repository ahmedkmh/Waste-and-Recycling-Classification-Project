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
<table>
	<tbody>
		<tr>
            <td align="center">
                <a href="https://github.com/ahmedkmh">
                    <img src="https://avatars.githubusercontent.com/u/121353760?v=4" width="100;" alt="ahmedkmh"/>
                    <br />
                    <sub><b>Ahmed Khalid Mohamed</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/01093447208mmmm-cloud">
                    <img src="https://avatars.githubusercontent.com/u/282688269?v=4" width="100;" alt="01093447208mmmm-cloud"/>
                    <br />
                    <sub><b>01093447208mmmm-cloud</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/ahmed12312345-netizen">
                    <img src="https://avatars.githubusercontent.com/u/179490831?v=4" width="100;" alt="ahmed12312345-netizen"/>
                    <br />
                    <sub><b>Ahmed Safina</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/ahmedibrahim2006-web">
                    <img src="https://avatars.githubusercontent.com/u/194137565?v=4" width="100;" alt="ahmedibrahim2006-web"/>
                    <br />
                    <sub><b>Ahmed Ibrahim</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/nanonady">
                    <img src="https://avatars.githubusercontent.com/u/209986607?v=4" width="100;" alt="nanonady"/>
                    <br />
                    <sub><b>nanonady</b></sub>
                </a>
            </td>
		</tr>
	<tbody>
</table>
<!-- readme: contributors -end -->
