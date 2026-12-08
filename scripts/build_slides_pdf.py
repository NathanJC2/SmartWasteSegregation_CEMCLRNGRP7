#!/usr/bin/env python3
"""Render a 16:9 widescreen PDF slide deck (docs/EcoSort_Presentation_Deck.pdf) via headless Chrome."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
OUT_PDF = REPO_ROOT / "docs" / "EcoSort_Presentation_Deck.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _img(name: str) -> str:
    data = base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html() -> str:
    arch = _img("system_architecture.png")
    part = _img("dataset_partitions.png")
    comp = _img("model_comparison.png")
    home = _img("app_home_screen.png")
    res = _img("app_classification_result.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EcoSort Presentation Deck</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    margin: 0;
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    color: #1B2631;
    background: #FFFFFF;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    padding: 0.48in 0.62in 0.44in 0.62in;
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    background: #FFFFFF;
  }}
  .slide:last-child {{
    page-break-after: auto;
  }}
  .title-slide {{
    background: linear-gradient(135deg, #145A32 0%, #1F618D 100%);
    color: #FFFFFF;
    justify-content: center;
  }}
  .title-slide .tag {{
    font-size: 13pt;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #D4EFDF;
    margin-bottom: 14pt;
    font-weight: 600;
  }}
  .title-slide h1 {{
    font-size: 34pt;
    line-height: 1.18;
    margin: 0 0 18pt 0;
    font-weight: 700;
  }}
  .title-slide .meta {{
    font-size: 15pt;
    line-height: 1.5;
    color: #EBF5FB;
  }}
  .topbar {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 2.5pt solid #1E8449;
    padding-bottom: 6pt;
    margin-bottom: 14pt;
  }}
  .topbar h2 {{
    margin: 0;
    font-size: 22pt;
    color: #145A32;
    font-weight: 700;
  }}
  .speaker-pill {{
    font-size: 11pt;
    font-weight: 600;
    color: #154360;
    background: #EBF5FB;
    border: 1pt solid #AED6F1;
    padding: 3pt 10pt;
    border-radius: 12pt;
  }}
  .content {{
    flex: 1;
    display: flex;
    gap: 24pt;
    align-items: center;
  }}
  .col {{
    flex: 1;
  }}
  .col-wide {{
    flex: 1.35;
  }}
  ul, ol {{
    margin: 0;
    padding-left: 20pt;
    font-size: 15pt;
    line-height: 1.48;
  }}
  li {{
    margin-bottom: 9pt;
  }}
  code {{
    font-family: Consolas, monospace;
    font-size: 13pt;
    background: #F2F4F4;
    padding: 1pt 4pt;
    border-radius: 3pt;
  }}
  .card {{
    background: #F8F9F9;
    border-left: 4pt solid #1F618D;
    padding: 12pt 16pt;
    border-radius: 4pt;
    margin-bottom: 12pt;
  }}
  .card h3 {{
    margin: 0 0 6pt 0;
    font-size: 15pt;
    color: #154360;
  }}
  .card p {{
    margin: 0;
    font-size: 13.5pt;
    line-height: 1.4;
  }}
  .img-box {{
    text-align: center;
  }}
  .img-box img {{
    max-width: 100%;
    max-height: 5.1in;
    object-fit: contain;
    border: 1pt solid #D5D8DC;
    border-radius: 4pt;
  }}
  .phone-row {{
    display: flex;
    justify-content: center;
    gap: 14pt;
  }}
  .phone-row img {{
    max-height: 4.85in;
    border: 1pt solid #BDC3C7;
    border-radius: 6pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5pt;
  }}
  th {{
    background: #154360;
    color: #FFFFFF;
    padding: 8pt 10pt;
    text-align: left;
  }}
  td {{
    padding: 7pt 10pt;
    border-bottom: 1pt solid #D5D8DC;
  }}
  .num {{
    text-align: right;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    font-size: 10pt;
    color: #566573;
    border-top: 0.75pt solid #D5D8DC;
    padding-top: 6pt;
    margin-top: 10pt;
  }}
</style>
</head>
<body>

<!-- Slide 1 -->
<div class="slide title-slide">
  <div class="tag">CEMCLRN / MAC-LRN 1T2627 — Group 7 Final Presentation</div>
  <h1>EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation</h1>
  <div class="meta">
    <b>Team:</b> Nathan James Catapang &bull; Raeka Estrelle Hernaez &bull; Ram Miguel Liwanag &bull; Paul Rhazzel Serrano &bull; Chelsea Nichole Tamayo<br>
    <b>Affiliation:</b> De La Salle University, Manila, Philippines<br>
    <b>GitHub:</b> github.com/NathanJC2/SmartWasteSegregation_CEMCLRNGRP7 &nbsp;|&nbsp; <b>Live API:</b> ecosort-backend-gakv.onrender.com
  </div>
</div>

<!-- Slide 2 -->
<div class="slide">
  <div class="topbar"><h2>Problem Statement &amp; System Constraints</h2><span class="speaker-pill">Raeka Hernaez &bull; 0:25–1:10</span></div>
  <div class="content">
    <div class="col">
      <div class="card">
        <h3>Philippine Household Waste Challenge</h3>
        <p>Everyday garbage mixes PET bottles, sardine cans, corrugated cartons, glass jars, paper, and multi-layer sachets. Mixing wet food residue with recyclables prevents recovery at barangay MRFs and junkshops (RA 9003).</p>
      </div>
      <div class="card" style="border-left-color:#1E8449;">
        <h3>Constraint 1 — Offline Inference</h3>
        <p>Sorting happens in kitchens, garages, and outdoor bins without reliable internet. Classification must run locally on the smartphone.</p>
      </div>
      <div class="card" style="border-left-color:#B7950B;">
        <h3>Constraint 2 — Continuous Adaptation</h3>
        <p>Static baseline <code>V1</code> reached 70.87% on RealWaste but dropped to 37.60% on TrashNet. Cloud feedback and retraining are needed to generalize.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>EcoSort — Group 7</span><span>Slide 2 / 12</span></div>
</div>

<!-- Slide 3 -->
<div class="slide">
  <div class="topbar"><h2>Two-Tier System Architecture</h2><span class="speaker-pill">Raeka Hernaez &bull; 1:10–1:40</span></div>
  <div class="content">
    <div class="col img-box">
      <img src="{arch}" alt="System Architecture">
    </div>
  </div>
  <div class="footer"><span>Collection loop: Phone &rarr; POST /feedback &nbsp;|&nbsp; Deployment loop: Train &amp; Gate &rarr; GET /models/latest &rarr; OTA Update</span><span>Slide 3 / 12</span></div>
</div>

<!-- Slide 4 -->
<div class="slide">
  <div class="topbar"><h2>Data Engineering &amp; Leakage Prevention</h2><span class="speaker-pill">Raeka Hernaez &bull; 1:40–2:10</span></div>
  <div class="content" style="flex-direction:column; justify-content:center;">
    <div class="img-box" style="width:100%;"><img src="{part}" alt="Dataset Partitions" style="max-height:3.1in;"></div>
    <ul style="width:100%; margin-top:8pt;">
      <li><b>RealWaste (Baseline):</b> 4,752 raw &rarr; excluded 1,165 out-of-scope images (Food Organics, Textile Trash, Vegetation) &rarr; <b>2,510 train / 538 val / 539 test</b>.</li>
      <li><b>TrashNet (Simulated Incoming):</b> 2,527 raw &rarr; quarantined 7 conflicting-label + 1 cross-dup via SHA-256, decoded-pixel, and pHash (&le;2) &rarr; <b>1,758 incoming / 378 val / 383 test</b>.</li>
      <li><b>Academic Disclosure &amp; Guard:</b> TrashNet simulates incoming phone feedback (not personally collected). <code>assert_no_test_leakage()</code> blocks any test hash overlap before training.</li>
    </ul>
  </div>
  <div class="footer"><span>Shared 6-class taxonomy (configs/labels.json): Cardboard, Glass, Metal, Paper, Plastic, Trash</span><span>Slide 4 / 12</span></div>
</div>

<!-- Slide 5 -->
<div class="slide">
  <div class="topbar"><h2>Tier 1: Flutter Android App &amp; PH Disposal Guide</h2><span class="speaker-pill">Chelsea Tamayo &bull; 2:10–3:30</span></div>
  <div class="content">
    <div class="col">
      <ul>
        <li><b>On-Device Runtime:</b> <code>tflite_flutter 0.12.1</code> (LiteRT 1.4.0) running <code>MobileNetV3-Small</code> locally in Airplane Mode.</li>
        <li><b>Preprocessing Parity:</b> <code>ImagePreprocessor</code> outputs <code>[1, 224, 224, 3]</code> <code>float32</code> in <code>[0, 255]</code> matching Python <code>include_preprocessing=True</code>.</li>
        <li><b>Philippine MRF Tips:</b> Rinse sardine/tuna cans, keep cartons dry, route 3-in-1 coffee/shampoo sachets to <i>Residual Waste (Di-Nabubulok)</i>.</li>
        <li><b>Confidence &amp; Queue:</b> Prompts verification below <code>60%</code>; saves Confirm/Correct entries to <code>feedback_queue.json</code> until online.</li>
      </ul>
    </div>
    <div class="col phone-row">
      <img src="{home}" alt="Home screen">
      <img src="{res}" alt="Result screen">
    </div>
  </div>
  <div class="footer"><span>Verified on Samsung SM S908E (182.8 MB debug APK, JDK 17 / Gradle 9.5.0)</span><span>Slide 5 / 12</span></div>
</div>

<!-- Slide 6 -->
<div class="slide">
  <div class="topbar"><h2>Live Demo Part 1: Offline Classification &amp; Queue</h2><span class="speaker-pill">Chelsea Tamayo &bull; 3:30–5:30</span></div>
  <div class="content">
    <div class="col">
      <div class="card" style="border-left-color:#1E8449;">
        <h3>Step 1 — Enable Airplane Mode</h3>
        <p>Confirm the Android app operates offline with local TFLite inference ready.</p>
      </div>
      <div class="card" style="border-left-color:#1E8449;">
        <h3>Step 2 — Classify Real Household Packaging</h3>
        <p>Capture bottle/paper/can &rarr; show predicted class, confidence bar, latency (ms), and Philippine MRF instructions (plus 60% low-confidence check).</p>
      </div>
      <div class="card" style="border-left-color:#B7950B;">
        <h3>Step 3 — Confirm &amp; Correct Offline</h3>
        <p>Tap <b>Confirm</b> on one item and <b>Correct Label</b> on another &rarr; open <b>Cloud Sync Queue</b> showing <code>PENDING</code> items persisted on device.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>Live Android Demonstration (Tier 1 Offline Edge)</span><span>Slide 6 / 12</span></div>
</div>

<!-- Slide 7 -->
<div class="slide">
  <div class="topbar"><h2>Live Demo Part 2: Cloud Sync &amp; Render Tier 2</h2><span class="speaker-pill">Paul Serrano &bull; 5:30–8:00</span></div>
  <div class="content">
    <div class="col">
      <ul>
        <li><b>Reconnect &amp; Sync:</b> Turn Airplane Mode OFF &rarr; queued items upload via multipart <code>POST /feedback</code> and turn <code>SYNCED</code>.</li>
        <li><b>Validation &amp; Quarantine:</b> Pillow decode check + <code>exact_hash</code> / <code>decoded_hash</code> deduplication + <code>_conflicts/</code> quarantine.</li>
        <li><b>Cloud Inference:</b> Lazy-loaded <code>EfficientNetB0</code> served via <code>POST /predict</code> on full-runtime PC/VM.</li>
        <li><b>Docker / Render Fixes:</b> Added <code>ml/__init__.py</code>, <code>.dockerignore</code>, and <code>$PORT</code> healthcheck.</li>
      </ul>
    </div>
    <div class="col">
      <table>
        <thead><tr><th>Live Render Endpoint</th><th class="num">HTTP</th><th class="num">Latency</th></tr></thead>
        <tbody>
          <tr><td><code>GET /health</code></td><td class="num">200</td><td class="num">617.29 ms</td></tr>
          <tr><td><code>POST /feedback</code></td><td class="num">201</td><td class="num">337.21 ms</td></tr>
          <tr><td><code>GET /dataset/stats</code></td><td class="num">200</td><td class="num">&mdash;</td></tr>
          <tr><td><code>GET /models/latest</code></td><td class="num">404*</td><td class="num">224.39 ms</td></tr>
        </tbody>
      </table>
      <p style="font-size:11.5pt; color:#566573; margin-top:8pt;">*Live at <code>ecosort-backend-gakv.onrender.com</code> (verified 2026-12-07T21:22:44Z). <code>/models/latest</code> returns 404 until <code>.tflite</code> files are committed.</p>
    </div>
  </div>
  <div class="footer"><span>Slim Docker omits TensorFlow for Render free-tier RAM; /train &amp; /predict run on PC/VM</span><span>Slide 7 / 12</span></div>
</div>

<!-- Slide 8 -->
<div class="slide">
  <div class="topbar"><h2>Cloud Ingestion Simulation &amp; Versioned Training</h2><span class="speaker-pill">Nathan Catapang &bull; 8:00–9:15</span></div>
  <div class="content">
    <div class="col">
      <ul>
        <li><b>Simulated Mobile Stream:</b> <code>simulate_incoming_ingestion.py</code> ran <code>V1</code> on all 1,758 TrashNet <code>incoming</code> images and streamed them via <code>POST /feedback/batch</code> in <b>96.29 s</b> (54.77 ms/image, 0 rejected, 741 confirmed + 1,017 corrected).</li>
        <li><b>Cloud Model (<code>05_train_cloud_model.py</code>):</b> <code>EfficientNetB0</code> (4.06M params) trained on 4,268 images (8 frozen + 3 fine-tune epochs).</li>
        <li><b>Mobile Retraining (<code>06_retrain_mobile_model.py</code>):</b> <code>MobileNetV3-Small V2</code> trained on 4,268 images (10 frozen + 5 fine-tune epochs).</li>
        <li><b>Versioned Registry &amp; Gate:</b> Each <code>/train</code> job gets a unique version (<code>cloud-vN</code>, <code>vN</code>); mobile candidates stay unapproved until <code>07_publish_model.py</code> verifies TFLite parity (&le; 1e-5) and non-regression.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Strict test isolation enforced by assert_no_test_leakage() across 539 RealWaste + 383 TrashNet test images</span><span>Slide 8 / 12</span></div>
</div>

<!-- Slide 9 -->
<div class="slide">
  <div class="topbar"><h2>Evaluation: Accuracy, Footprint &amp; Latency</h2><span class="speaker-pill">Nathan Catapang &bull; 9:15–10:30</span></div>
  <div class="content" style="flex-direction:column; justify-content:center;">
    <div class="img-box" style="width:100%;"><img src="{comp}" alt="Model comparison" style="max-height:3.6in;"></div>
    <ul style="width:100%; margin-top:8pt;">
      <li><b>RealWaste Test (539):</b> <code>V1</code> 70.87% &rarr; <code>V2</code> <b>80.71%</b> (+9.84 pts) | <code>EfficientNetB0</code> <b>86.09%</b>.</li>
      <li><b>TrashNet Test (383):</b> <code>V1</code> 37.60% &rarr; <code>V2</code> <b>85.38%</b> (+47.78 pts) | <code>EfficientNetB0</code> 85.38% (<code>V2</code> higher Macro-F1: 0.7933).</li>
      <li><b>Efficiency:</b> <code>V2</code> stays <b>3.578 MB</b> &amp; <b>3.541 ms</b> desktop CPU (100% Keras/TFLite parity, 5.25e-6 diff); 87 ms single observed Samsung reading.</li>
    </ul>
  </div>
  <div class="footer"><span>EfficientNetB0 is 112&times; slower on CPU (397.57 ms, 27.68 MB), validating its placement on Tier 2</span><span>Slide 9 / 12</span></div>
</div>

<!-- Slide 10 -->
<div class="slide">
  <div class="topbar"><h2>Live Demo Part 3: OTA Model Update &amp; Rollback</h2><span class="speaker-pill">Ram Liwanag &bull; 10:30–11:20</span></div>
  <div class="content">
    <div class="col">
      <div class="card" style="border-left-color:#1F618D;">
        <h3>1. Verify Published Metadata</h3>
        <p>Show <code>GET /models/latest</code> returning approved <code>v2</code> metadata, size, and SHA-256 checksum.</p>
      </div>
      <div class="card" style="border-left-color:#1E8449;">
        <h3>2. Over-the-Air Activation on Phone</h3>
        <p>Open <b>Model &amp; Cloud Settings</b> &rarr; tap <b>Check Update</b> &rarr; <b>Download &amp; Activate</b>. App verifies SHA-256 and <code>[1, 224, 224, 3]</code> shape without reinstalling the APK.</p>
      </div>
      <div class="card" style="border-left-color:#B7950B;">
        <h3>3. Safe Rollback &amp; Re-Classification</h3>
        <p>Point out the one-tap <b>Rollback</b> to <code>v1</code>, then classify an item on the Home Screen showing the updated <code>Model: v2</code> badge.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>Live Android Demonstration (Cloud-to-Mobile OTA Loop)</span><span>Slide 10 / 12</span></div>
</div>

<!-- Slide 11 -->
<div class="slide">
  <div class="topbar"><h2>Testing, Challenges &amp; Limitations</h2><span class="speaker-pill">Ram Liwanag &bull; 11:20–12:00</span></div>
  <div class="content">
    <div class="col">
      <div class="card" style="border-left-color:#1E8449;">
        <h3>Automated Verification</h3>
        <p><b>24 Python tests</b> (data prep, FastAPI routes, leakage checks, schema migration, target registry, mocked <code>/predict</code>) + <b>3 Flutter unit tests</b> passing with 0 failures.</p>
      </div>
      <div class="card" style="border-left-color:#1F618D;">
        <h3>Key Engineering Fixes</h3>
        <p>Unified <code>include_preprocessing=True</code>; fixed Flutter JDK 17 / Gradle 9.5 / LiteRT 1.4.0 build; switched manifests to portable POSIX paths; added Docker/Render fixes.</p>
      </div>
    </div>
    <div class="col">
      <div class="card" style="border-left-color:#B03A2E;">
        <h3>Current Limitations</h3>
        <p>1. Public non-PH datasets (sachets underrepresented).<br>
        2. Six-class scope (excludes organics &amp; textiles).<br>
        3. Single observed Android timing (87 ms), not a 30-sample phone benchmark.<br>
        4. Ephemeral Render free-tier disk &amp; pending <code>.tflite</code>/plot commits.</p>
      </div>
    </div>
  </div>
  <div class="footer"><span>All numbers trace directly to executed scripts and live tests</span><span>Slide 11 / 12</span></div>
</div>

<!-- Slide 12 -->
<div class="slide">
  <div class="topbar"><h2>Conclusion, Next Steps &amp; Q&amp;A</h2><span class="speaker-pill">All 5 Members &bull; 12:00–15:00</span></div>
  <div class="content">
    <div class="col">
      <ul>
        <li><b>Conclusion:</b> EcoSort delivers offline smartphone sorting (<b>3.58 MB</b>, <b>3.541 ms</b> CPU) connected to a versioned FastAPI retraining loop, lifting mobile accuracy by <b>+9.84 pts</b> (RealWaste) and <b>+47.78 pts</b> (TrashNet).</li>
        <li><b>Next Steps:</b> Commit remaining <code>.tflite</code> &amp; plot artifacts for live Render OTA, run a 30-image on-device latency benchmark, collect Philippine sachet photos, and evaluate <code>int8</code> quantization.</li>
      </ul>
      <table style="margin-top:16pt;">
        <thead><tr><th>Q&amp;A Topic</th><th>Lead Member</th></tr></thead>
        <tbody>
          <tr><td>Problem Statement, Dataset Curation &amp; Leakage Guard</td><td>Raeka Estrelle Hernaez</td></tr>
          <tr><td>Flutter App, TFLite Inference, PH MRF Guide &amp; Offline Queue</td><td>Chelsea Nichole Tamayo</td></tr>
          <tr><td>FastAPI Backend, Deduplication, Render Deploy &amp; <code>/predict</code></td><td>Paul Rhazzel Serrano</td></tr>
          <tr><td><code>MobileNetV3</code> vs. <code>EfficientNetB0</code> Training &amp; Parity Gate</td><td>Nathan James Catapang</td></tr>
          <tr><td>OTA SHA-256 Verification, Rollback &amp; Automated Tests</td><td>Ram Miguel Liwanag</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="footer"><span>Thank you! Questions welcome.</span><span>Slide 12 / 12</span></div>
</div>

</body>
</html>
"""


def main() -> int:
    if not CHROME.exists():
        raise FileNotFoundError(f"Chrome not found at {CHROME}")

    scratch = Path(
        r"C:\Users\Pao\.gemini\antigravity\brain\6caca7e6-a4c1-4513-800d-43a4b1e2caf5\scratch"
    )
    scratch.mkdir(parents=True, exist_ok=True)
    html_path = scratch / "slides.html"
    html_path.write_text(build_html(), encoding="utf-8")

    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Built {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
