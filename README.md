# BUILT BY 5th SEM VTU STUDENTS for Mini-Project
Rohit.R trained the CNN Model.
Shreyas built the Automation. 

# VTU Results Automation System

An automated system for fetching results from VTU (Visvesvaraya Technological University) using Playwright browser automation and a locally trained PyTorch model for CAPTCHA recognition. Includes a real‑time web interface with ultra‑fast batch processing.

# Steps to follow to install in your system:
1. Download & Extract: Unzip the file
2. Run Setup: Double-click `RUN_ME.bat`
3. Wait for Setup: It will automatically verify Python, build your environment, and install Playwright.
4. Launch App: The app will start immediately and open in your browser at http://localhost:5000.
5. Future Use: Simply double-click the `VTU Results Automation` shortcut it creates on your Desktop!

## Features

- Ultra‑fast result fetching with Playwright (Chromium) and aggressive optimizations
- AI-powered local CAPTCHA recognition (no external API keys)
- Modern web interface with real‑time status via WebSockets
- Batch naming with per‑batch PDF folders
- Direct form URL input (works across different VTU result batches)
- JSON batch summary output

## Project layout

- `vtu-automated-results.py` — Flask + Socket.IO web server (uses ultra‑fast automation)
- `latest_vtu_automation_ultra_fast.py` — Ultra‑fast automation core (used by the UI)
- `captcha_model_recognizer.py` — Loads the trained model and recognizes CAPTCHA images
- `train_captcha_19k.py` — Training script for the CAPTCHA model
- `templates/` — Web UI HTML files
- `pdf_results/` — Generated PDFs (organized by batch)
- `results/` — Batch summary JSON files
- `captchas/` — Temporary CAPTCHA screenshots
- `runs/exp_19k/` — Trained model checkpoint(s)

## Requirements

All dependencies are listed in `requirements.txt`. Key ones:

- Flask, Flask‑SocketIO
- Playwright (automation): Chromium is required
- PyTorch + TorchVision
- Pillow

## Setup

The entire setup has been automated to require zero technical knowledge. Simply:
1. Double-click **`RUN_ME.bat`**.
2. Wait for it to create the Python virtual environment and install ALL dependencies.
3. It will automatically download the Playwright Chromium browser.
4. It will create convenient Desktop shortcuts for easy access to the app, PDFs, and Excel results.

4) Ensure the CAPTCHA model exists

- Expected model path: `runs/exp_19k/best_epoch_134_fullacc_0.9951.pth`
- The recognizer imports components from `train_captcha_19k.py` and will log the model path on first use.

## Running the web interface

```bash
python vtu-automated-results.py
```

Then open `http://localhost:5000`.

1. Enter the VTU results form URL (e.g., `https://results.vtu.ac.in/JJEcbcs25/index.php`).
2. Set a Batch Name (e.g., `Web Batch`, `Aids_batch`).
3. Paste USNs (one per line).
4. Choose Headless and PDF options.
5. Click Start Processing.

### Batch naming and PDF output

- PDFs are saved per batch in a dedicated subfolder:
  - `pdf_results/<BatchName>/<USN>_<YYYYMMDD_HHMMSS>.pdf`
- Batch names are sanitized for filesystem safety (non‑alphanumeric become `_`).
- Example: Batch Name = `Aids_batch` →
  - `pdf_results/Aids_batch/1SP23AD027_20251106_140102.pdf`

### Results and summaries

- Live status and logs stream to the UI via WebSockets.
- Batch summaries are written to `results/` as JSON, e.g.:
  - `results/summary_ultrafast_<BatchName>_<YYYYMMDD_HHMMSS>.json`

## CLI usage (optional)

You can also run the core scripts directly for testing:

```bash
# Ultra-fast test (uses hardcoded sample in script)
python latest_vtu_automation_ultra_fast.py

```

## Troubleshooting

- Playwright says browsers not installed
  - Run: `playwright install chromium`

- CAPTCHA model not found / import error
  - Ensure `runs/exp_19k/best_epoch_134_fullacc_0.9951.pth` exists
  - Keep `train_captcha_19k.py` in the project root (it provides model/transforms)

- PDFs not saving under batch folder
  - Confirm you started via the web UI and set a Batch Name
  - The web UI sets the active batch so PDFs save to `pdf_results/<BatchName>/...`

- Low accuracy on CAPTCHA
  - Check that CAPTCHA screenshots look correct in `captchas/`
  - Verify the model file path and GPU/CPU availability logs

## Notes on performance

The ultra‑fast mode uses aggressive Chromium flags and tight timeouts (2.5 seconds). If your network or the VTU site is particularly slow, you can edit `latest_vtu_automation_ultra_fast.py` and increase the `self.result_timeout = 2500` value to `5000` (5 seconds).

## License

This project is licensed under the MIT License.
This project is for educational purpose only.

# TRAINED & BUILT BY ROHIT.R and TEAM
