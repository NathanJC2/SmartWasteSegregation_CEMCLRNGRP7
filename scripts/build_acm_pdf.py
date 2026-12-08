#!/usr/bin/env python3
"""Render an ACM sigconf two-column PDF (docs/EcoSort_ACM_Report.pdf) via headless Chrome."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
OUT_PDF = REPO_ROOT / "docs" / "EcoSort_ACM_Report.pdf"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _img_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html() -> str:
    home_img = _img_uri(FIG_DIR / "app_home_screen.png")
    res_img = _img_uri(FIG_DIR / "app_classification_result.png")
    arch_img = _img_uri(FIG_DIR / "system_architecture.png")
    part_img = _img_uri(FIG_DIR / "dataset_partitions.png")
    comp_img = _img_uri(FIG_DIR / "model_comparison.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation</title>
<style>
  @page {{
    size: letter;
    margin: 0.68in 0.68in 0.72in 0.68in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 8.5pt;
      color: #333;
    }}
  }}
  @page :first {{
    margin-top: 0.60in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.1pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
  }}
  .header-block {{
    text-align: center;
    margin-bottom: 10pt;
  }}
  .conf-line {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.5pt;
    letter-spacing: 0.4px;
    color: #444;
    text-transform: uppercase;
    margin-bottom: 4pt;
  }}
  h1.title {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 15.2pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 8pt 0;
    color: #000;
  }}
  .authors-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 4pt;
    margin: 0 auto 6pt auto;
    font-size: 7.8pt;
    line-height: 1.22;
  }}
  .author-name {{
    font-weight: 700;
  }}
  .author-affil {{
    color: #333;
    font-size: 7.2pt;
  }}
  .repo-line {{
    font-size: 7.5pt;
    color: #222;
    margin-bottom: 6pt;
    border-bottom: 1px solid #999;
    padding-bottom: 5pt;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 16pt;
    text-align: justify;
    hyphens: auto;
  }}
  .span-all {{
    column-span: all;
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
  }}
  h2 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.25px;
    margin: 9pt 0 3.5pt 0;
    color: #000;
    break-after: avoid;
  }}
  h3 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9pt;
    font-weight: 700;
    margin: 6.5pt 0 2.5pt 0;
    color: #111;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4.5pt 0;
  }}
  ul, ol {{
    margin: 2pt 0 5pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.2pt;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.8pt;
    background: #f4f5f7;
    padding: 0 2pt;
    border-radius: 2pt;
  }}
  .keywords {{
    font-size: 8.2pt;
    margin-top: 3pt;
    margin-bottom: 5pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.65pt;
    line-height: 1.22;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
  }}
  caption, .tbl-cap {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.8pt;
    font-weight: 700;
    text-align: center;
    margin-bottom: 2.5pt;
    color: #111;
  }}
  th {{
    border-top: 1.2pt solid #111;
    border-bottom: 0.75pt solid #111;
    padding: 2.5pt 3.5pt;
    text-align: left;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.45pt;
    background: #f8f9fa;
  }}
  td {{
    padding: 2.2pt 3.5pt;
    border-bottom: 0.35pt solid #ddd;
    vertical-align: top;
  }}
  tr.last-row td {{
    border-bottom: 1.2pt solid #111;
  }}
  tr.mid-rule td {{
    border-bottom: 0.75pt solid #888;
  }}
  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .fig {{
    margin: 5pt 0 6pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    height: auto;
    border: 0.4pt solid #dcdcdc;
  }}
  .phone-pair {{
    display: flex;
    justify-content: center;
    gap: 8pt;
  }}
  .phone-pair img {{
    width: 45%;
    max-height: 175pt;
    object-fit: contain;
    border: 0.5pt solid #ccc;
  }}
  .fig-cap {{
    font-size: 7.65pt;
    line-height: 1.2;
    color: #222;
    margin-top: 2.5pt;
    text-align: left;
  }}
  .refs {{
    font-size: 7.75pt;
    line-height: 1.22;
    padding-left: 14pt;
  }}
  .refs li {{
    margin-bottom: 2.2pt;
    text-align: left;
  }}
</style>
</head>
<body>

<div class="header-block">
  <div class="conf-line">CEMCLRN / MAC-LRN 1T2627 — Multi-Tier Machine Learning System Final Technical Report</div>
  <h1 class="title">EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation</h1>
  <div class="authors-grid">
    <div><div class="author-name">Nathan James Catapang</div><div class="author-affil">De La Salle University<br>Manila, Philippines</div></div>
    <div><div class="author-name">Raeka Estrelle Hernaez</div><div class="author-affil">De La Salle University<br>Manila, Philippines</div></div>
    <div><div class="author-name">Ram Miguel Liwanag</div><div class="author-affil">De La Salle University<br>Manila, Philippines</div></div>
    <div><div class="author-name">Paul Rhazzel Serrano</div><div class="author-affil">De La Salle University<br>Manila, Philippines</div></div>
    <div><div class="author-name">Chelsea Nichole Tamayo</div><div class="author-affil">De La Salle University<br>Manila, Philippines</div></div>
  </div>
  <div class="repo-line">
    <b>GitHub:</b> https://github.com/NathanJC2/SmartWasteSegregation_CEMCLRNGRP7 &nbsp;|&nbsp;
    <b>Live Tier 2 API:</b> https://ecosort-backend-gakv.onrender.com
  </div>
</div>

<div class="two-col">
  <h2>Abstract</h2>
  <p>Sorting household garbage accurately at home is difficult when packaging combines different materials and collection rules vary by barangay. <b>EcoSort</b> splits waste classification across two computing tiers: an offline Android mobile app (<b>Tier 1</b>) and a FastAPI cloud backend with a TensorFlow retraining pipeline (<b>Tier 2</b>). On the phone, a Flutter app runs a MobileNetV3-Small TensorFlow Lite model (0.94M parameters, 3.58&nbsp;MB) to classify photos into six classes (<i>Cardboard, Glass, Metal, Paper, Plastic, Trash</i>) without mobile data, then pairs each prediction with Philippine-specific preparation and disposal advice. When a user confirms or fixes a label, the photo queues locally and uploads once the device reconnects. On the server, FastAPI validates uploaded images, blocks duplicates, quarantines conflicting labels, runs EfficientNetB0 (4.06M parameters) for server-side inference (<code>POST /predict</code>), retrains updated mobile candidates (<code>vN</code>) while keeping published checksums intact, and serves approved updates back to the app with SHA-256 verification and rollback. Trained initially on RealWaste (3,587 usable images) and retrained using 1,758 TrashNet images streamed through the live <code>/feedback/batch</code> endpoint as simulated mobile feedback, MobileNetV3-Small V2 raised held-out test accuracy from <b>70.87% to 80.71%</b> on RealWaste and from <b>37.60% to 85.38%</b> on TrashNet while running in <b>3.541&nbsp;ms</b> on desktop CPU. The Tier 2 backend is live on Render (<code>GET /health</code> 200&nbsp;OK in 617.29&nbsp;ms; <code>POST /feedback</code> 201&nbsp;Created in 337.21&nbsp;ms).</p>
  <div class="keywords"><b>Keywords:</b> Waste Segregation, Multi-Tier Machine Learning, MobileNetV3-Small, EfficientNetB0, TensorFlow Lite, Flutter, FastAPI</div>

  <h2>1. Introduction and Problem Statement</h2>
  <p>In Philippine households, everyday waste mixes PET bottles, sardine and tuna cans, corrugated delivery boxes, glass jars, office paper, food-stained wrappers, and multi-layer coffee or shampoo sachets. Under Republic Act No.&nbsp;9003 (Ecological Solid Waste Management Act of 2000) [1], segregation at the source is required before pickup, yet once clean recyclables are mixed with wet food residue or residual trash, recovery at barangay Materials Recovery Facilities (MRFs) or local junkshops becomes impractical.</p>
  <p>Building a practical sorting assistant for this setting brings two constraints that pull in opposite directions:</p>
  <ol>
    <li><b>Offline availability on an everyday smartphone:</b> People throw away packaging in kitchens, garages, or outdoors where mobile data may be slow or turned off. Image classification has to run locally on the phone without waiting on a server round-trip.</li>
    <li><b>Adaptation after deployment:</b> A compact model trained on a single dataset rarely holds up when lighting, camera angles, or packaging styles change. Our baseline MobileNetV3-Small V1 reached 70.87% test accuracy on RealWaste [2] but dropped to 37.60% on TrashNet [3]. The system needs a cloud feedback loop that collects verified corrections, trains both a larger cloud model and an updated mobile model, and ships verified updates back to phones over the air.</li>
  </ol>
  <p>EcoSort addresses both constraints with four concrete objectives: (1) build a Flutter Android classifier that works completely offline, (2) queue user confirmations and label corrections locally until connectivity returns, (3) implement a FastAPI backend that validates incoming feedback, tracks dataset statistics, runs higher-capacity cloud inference, and triggers versioned retraining, and (4) deliver approved <code>.tflite</code> updates safely with checksum checks and rollback.</p>

  <h2>2. System Design &amp; Environments</h2>
  <p>EcoSort spans two computing environments—<b>Mobile (Tier 1)</b> and <b>Cloud (Tier 2)</b>—communicating over REST endpoints with a shared six-class label contract (<code>configs/labels.json</code>: Cardboard=0, Glass=1, Metal=2, Paper=3, Plastic=4, Trash=5).</p>

  <h3>2.1 Tier 1: Flutter Android Application</h3>
  <p>The mobile client (<code>mobile/</code>) is built in Flutter [7] using <code>tflite_flutter 0.12.1</code> (LiteRT 1.4.0 [6]). Users take a photo or pick one from the gallery. Before inference, <code>ImagePreprocessor</code> decodes the image, resizes it to 224&times;224 RGB, and emits a <code>[1, 224, 224, 3]</code> <code>float32</code> tensor in <code>[0.0, 255.0]</code>.</p>
  <p>The result screen displays the top category, confidence bar, measured inference latency in milliseconds, per-class probabilities, and disposal instructions from <code>WasteCategoryGuide</code>. Those instructions are written for Philippine disposal practices: rinsing and drying sardine or tuna cans, flattening clean delivery cartons, separating wet or greasy paper into residual waste, and noting that 3-in-1 coffee and shampoo sachets belong in <i>Residual Waste (Di-Nabubulok)</i> rather than regular rigid-plastic recycling. Any prediction below the 0.60 confidence threshold triggers a low-confidence prompt asking the user to double-check or fix the label.</p>
  <p>When the user taps <b>Confirm</b> or <b>Correct Label</b>, <code>FeedbackQueueService</code> appends the image path and metadata to <code>feedback_queue.json</code> on device storage. <code>AppController</code> listens to <code>connectivity_plus</code> events and uploads queued entries automatically via multipart <code>POST /feedback</code> once connectivity returns. On the <b>Model &amp; Cloud Settings</b> screen, users configure the backend URL, test <code>/health</code>, check <code>/models/latest</code>, download a new <code>.tflite</code> binary, verify its SHA-256 digest and <code>[1, 224, 224, 3]</code> tensor shape, activate it without reinstalling the APK, or roll back to the previous version.</p>

  <div class="fig">
    <div class="phone-pair">
      <img src="{home_img}" alt="EcoSort home screen">
      <img src="{res_img}" alt="EcoSort classification result">
    </div>
    <div class="fig-cap"><b>Figure 1:</b> Tier 1 Android client running on Samsung SM S908E: home screen with active <code>v2</code> badge and 2 queued items (left), and result screen predicting Paper at 98.3% confidence in 87&nbsp;ms (right).</div>
  </div>

  <h3>2.2 Tier 2: FastAPI Backend &amp; ML Pipeline</h3>
  <p>The cloud tier (<code>backend/</code> and <code>ml/</code>) runs on Python 3.12 and FastAPI [8], backed by SQLite (<code>ecosort.db</code>) and <code>LocalFileStorage</code> (<code>data/incoming/</code>). It exposes eleven endpoints across ingestion, inference, training, and model distribution:</p>
  <ul>
    <li><b>Ingestion &amp; Validation (<code>/feedback</code>, <code>/feedback/batch</code>, <code>/dataset/stats</code>):</b> <code>validation.py</code> verifies each upload with Pillow <code>img.verify()</code> and a full RGB decode, computes file SHA-256 (<code>exact_hash</code>) and raw RGB pixel hash (<code>decoded_hash</code>), and validates labels against <code>configs/labels.json</code>. Repeat submissions with the same <code>client_submission_id</code> or matching hash and label return <code>duplicate=true</code>. Uploads sharing an image hash with a conflicting label are quarantined under <code>status="conflict"</code> (<code>_conflicts/</code>).</li>
    <li><b>Target-Separated Model Registry (<code>/models/*</code>):</b> SQLite's <code>model_versions</code> table separates <code>target="mobile"</code> (<code>v1</code>, <code>v2</code>, ...) from <code>target="cloud"</code> (<code>cloud-v1</code>, ...). On startup, <code>ModelRegistryService</code> registers <code>v1</code> and activates <code>v2</code> automatically when both <code>.tflite</code> binaries exist on disk while keeping <code>v1</code> downloadable for rollback.</li>
    <li><b>Server-Side Cloud Inference (<code>POST /predict</code>):</b> <code>CloudPredictor</code> lazy-loads the active EfficientNetB0 <code>.keras</code> checkpoint behind a thread lock, resizes uploaded images to 224&times;224 RGB <code>float32</code>, and returns class probabilities and server inference latency (returning HTTP 503 if TensorFlow or a cloud checkpoint is absent).</li>
    <li><b>Admin-Gated Versioned Retraining (<code>/train</code>, <code>/training/status</code>):</b> Protected by <code>X-API-Key</code>, <code>TrainingManager</code> runs <code>05_train_cloud_model.py</code> and <code>06_retrain_mobile_model.py</code> in the background. Each run receives a fresh version (<code>cloud-vN</code>, <code>vN</code>) so published artifacts and checksums are never overwritten. Mobile outputs register as unapproved candidates until <code>07_publish_model.py</code> clears parity and accuracy gates; cloud models auto-activate only if RealWaste accuracy does not regress.</li>
  </ul>

  <div class="fig span-all">
    <img src="{arch_img}" alt="EcoSort two-tier architecture" style="max-height: 235pt;">
    <div class="fig-cap"><b>Figure 2:</b> EcoSort two-tier system architecture connecting offline mobile inference and queuing (Tier 1) with cloud validation, EfficientNetB0 inference, versioned retraining, and OTA distribution (Tier 2).</div>
  </div>

  <h3>2.3 System Data Flow &amp; Design Justifications</h3>
  <p>Data flows through two closed loops (Figure&nbsp;2). On the <b>collection loop</b>, a user classifies an item offline on Android, confirms or corrects the label, stores it in <code>feedback_queue.json</code>, and uploads it over HTTPS multipart <code>POST /feedback</code> once online. On the <b>deployment loop</b>, Tier 2 retrains EfficientNetB0 (<code>cloud-vN</code>) and MobileNetV3-Small (<code>vN</code>), checks TFLite numerical agreement and accuracy non-regression, publishes <code>vN</code>, and lets Tier 1 download, SHA-256 verify, and hot-swap the model. Table&nbsp;1 summarizes the core design trade-offs.</p>

  <div class="span-all">
    <div class="tbl-cap">Table 1: Key System Design Decisions and Engineering Justifications</div>
    <table>
      <thead>
        <tr><th style="width:19%;">Design Choice</th><th style="width:27%;">Selected Option</th><th>Justification</th></tr>
      </thead>
      <tbody>
        <tr><td>Mobile Framework</td><td>Flutter + <code>tflite_flutter</code> (LiteRT 1.4.0)</td><td>Cross-platform UI with native on-device TFLite execution (<code>noCompress "tflite"</code>), persistent offline queue, and zero mobile data required for inference.</td></tr>
        <tr><td>Tier 1 vs. Tier 2 Models</td><td>MobileNetV3-Small (0.94M) vs. EfficientNetB0 (4.06M)</td><td>MobileNetV3-Small stays at 3.58&nbsp;MB and 3.54&nbsp;ms desktop CPU latency for smartphone constraints, while EfficientNetB0 (4.3&times; parameters) provides higher capacity on Tier 2 (<code>POST /predict</code>).</td></tr>
        <tr><td>Input Normalization</td><td><code>include_preprocessing=True</code>, RGB 224&times;224 <code>float32</code> [0, 255]</td><td>Keeps scaling inside the exported model graph so Python <code>tf.data</code>, Keras, TFLite, and Dart <code>ImagePreprocessor</code> match without drift.</td></tr>
        <tr><td>Backend Stack</td><td>FastAPI + SQLite + <code>LocalFileStorage</code> + slim Docker</td><td>Runs locally or on Render's free tier at zero cost without external managed DBs while preserving clean storage abstractions.</td></tr>
        <tr class="last-row"><td>Versioned Candidates</td><td>Separate <code>mobile</code>/<code>cloud</code> targets + <code>approved=false</code></td><td>Prevents retraining runs from overwriting an already published <code>mobilenet_v2.tflite</code> binary or breaking its SHA-256 digest before gating.</td></tr>
      </tbody>
    </table>
  </div>

  <h2>3. Data Engineering &amp; Leakage Prevention</h2>
  <p>EcoSort maps two public waste image datasets onto six canonical classes (<code>configs/labels.json</code>):</p>
  <ol>
    <li><b>RealWaste (Primary Baseline):</b> 4,752 raw images across nine folders [2]. Three out-of-scope folders—Food Organics (411), Textile Trash (318), and Vegetation (436), totaling 1,165 images—were excluded, and Miscellaneous Trash was mapped to Trash. All 3,587 remaining images passed RGB decode checks (0 corrupt) and were split 70/15/15 (<code>seed=42</code>) into <b>2,510 train</b>, <b>538 validation</b>, and <b>539 test</b> images.</li>
    <li><b>TrashNet (Simulated Incoming):</b> 2,527 raw images [3] (0 corrupt, 0 excluded). Global deduplication across both datasets detected 3 exact-hash groups, 3 decoded-pixel groups, and 29 perceptual-hash (pHash) links at Hamming distance &le;&nbsp;2. Three conflicting-label groups (7 images) and 1 cross-dataset duplicate were quarantined, leaving <b>2,519</b> usable images split into <b>1,758 incoming</b>, <b>378 validation</b>, and <b>383 test</b> partitions.</li>
  </ol>

  <div class="fig">
    <img src="{part_img}" alt="Dataset partitions">
    <div class="fig-cap"><b>Figure 3:</b> Disjoint dataset partitions across RealWaste and TrashNet after deduplication and leakage filtering.</div>
  </div>

  <p>To maintain academic integrity, all 1,758 <code>incoming</code> images are explicitly disclosed as existing TrashNet images rather than photos collected from Philippine households. Rather than copying files straight into a training directory, <code>scripts/simulate_incoming_ingestion.py</code> ran local <code>mobilenet_v1.tflite</code> inference on each image and streamed all 1,758 items in batches of 50 through the live FastAPI <code>POST /feedback/batch</code> endpoint. Before every cloud or V2 training run, <code>assert_no_test_leakage()</code> verifies zero <code>exact_hash</code> or <code>decoded_hash</code> overlap against both fixed test sets (539 RealWaste + 383 TrashNet).</p>

  <h2>4. Machine Learning Pipeline</h2>
  <p>All models share 224&times;224&times;3 RGB [0, 255] inputs, sparse categorical cross-entropy loss, Adam optimization, and training-only augmentation (horizontal flip, rotation 0.08, zoom 0.10):</p>
  <ul>
    <li><b>MobileNetV3-Small V1 (<code>02_train_baseline.py</code>):</b> ImageNet-pretrained MobileNetV3-Small [4] frozen backbone, global average pooling, <code>Dropout(0.2)</code>, and 6-class softmax. Trained for 20 epochs (<code>lr=1e-4</code>, <code>batch_size=32</code>) on RealWaste train (2,510 images).</li>
    <li><b>EfficientNetB0 Cloud (<code>05_train_cloud_model.py</code>):</b> EfficientNetB0 [5] with <code>Dropout(0.3)</code>, trained on RealWaste train plus verified feedback in <code>ecosort.db</code> (4,268 training images total) and validated on 916 combined validation images: 8 frozen epochs (<code>lr=1e-3</code>) plus 3 fine-tuning epochs (<code>lr=1e-4</code>, top 30 non-BatchNorm layers unfrozen).</li>
    <li><b>MobileNetV3-Small V2 (<code>06_retrain_mobile_model.py</code>):</b> Trained on the same 4,268 training and 916 validation images for 10 frozen epochs (<code>lr=1e-3</code>) plus 5 fine-tuning epochs (<code>lr=1e-4</code>, top 40 non-BatchNorm layers unfrozen), with <code>--version vN</code> isolating output artifacts.</li>
    <li><b>TFLite Export &amp; Gate (<code>04_export_tflite.py</code>, <code>07_publish_model.py</code>):</b> Across 30 held-out samples, <code>mobilenet_v2.tflite</code> matched Keras predictions on 100% of argmax classes (max probability difference 5.25&times;10<sup>&minus;6</sup>, below the 10<sup>&minus;5</sup> gate). <code>07_publish_model.py</code> blocks publication if RealWaste accuracy drops by &gt;0.05 or fails to improve over V1.</li>
  </ul>

  <h2>5. System Integration &amp; Challenges</h2>
  <h3>5.1 Mobile-to-Cloud Sync &amp; OTA Flow</h3>
  <p>During physical Android verification on Samsung SM S908E, predictions confirmed or corrected offline persisted across sessions and uploaded once connectivity returned. In the captured demonstration session, the Cloud Sync Queue reported 2 items transitioning to <code>SYNCED</code> with zero failures, and Model &amp; Cloud Settings downloaded <code>v2</code>, verified its SHA-256 digest, and updated the Home Screen badge to <code>Model: v2</code>.</p>

  <h3>5.2 Challenges Encountered &amp; Resolutions</h3>
  <ol>
    <li><b>Preprocessing Parity:</b> Early code combined <code>include_preprocessing=False</code> with manual <code>preprocess_input()</code>, risking double-scaling in Dart. Standardizing on <code>include_preprocessing=True</code> with raw [0, 255] <code>float32</code> inputs eliminated drift.</li>
    <li><b>Android Toolchain Compatibility:</b> Building with Flutter 3.50.2 hit a JDK 25 / Gradle 8.4 conflict, plugin JVM-target mismatches, and a duplicate <code>org.tensorflow.lite</code> namespace in <code>tflite_flutter 0.11.0</code>. Pinning Temurin JDK 17, Gradle 9.5.0, aligned JVM targets, and <code>tflite_flutter 0.12.1</code> (LiteRT 1.4.0) produced a working 182,799,603-byte debug APK.</li>
    <li><b>Portable Manifests:</b> Early manifests emitted Windows absolute paths; switching <code>01_prepare_dataset.py</code> to repository-relative POSIX paths fixed Linux and Colab execution.</li>
    <li><b>Docker Build &amp; Render Fixes:</b> Cloud deployment initially failed due to a missing <code>ml/__init__.py</code>, no <code>.dockerignore</code> (which would upload ~700&nbsp;MB of raw datasets into the Docker context), and a hardcoded port 8000 health check. Adding <code>ml/__init__.py</code>, <code>.dockerignore</code>, a <code>$PORT</code>-aware health check, and automatic <code>v2</code>+<code>v1</code> startup bootstrapping fixed cloud builds.</li>
    <li><b>Cross-Domain Drift:</b> V1 scored only 37.60% on TrashNet despite 70.87% on RealWaste. Retraining with 1,758 incoming TrashNet feedback images lifted V2 to 85.38% on TrashNet and 80.71% on RealWaste at no size penalty.</li>
  </ol>

  <h2>6. Evaluation, Cloud Verification &amp; Limitations</h2>
  <h3>6.1 Held-Out Classification Accuracy</h3>
  <p>Table&nbsp;2 and Figure&nbsp;4 report performance on the fixed held-out test partitions (RealWaste test: 539 images; TrashNet test: 383 images). Incorporating 1,758 verified incoming samples raised MobileNetV3-Small accuracy by <b>+9.84 percentage points</b> on RealWaste (70.87% to 80.71%) and <b>+47.78 percentage points</b> on TrashNet (37.60% to 85.38%). EfficientNetB0 led on RealWaste (86.09%), while V2 matched its 85.38% accuracy on TrashNet and reached a higher TrashNet Macro-F1 (0.7933 vs. 0.7674).</p>

  <div class="tbl-cap">Table 2: Held-Out Test Accuracy &amp; Macro-Averaged Metrics</div>
  <table>
    <thead>
      <tr><th>Metric</th><th class="num">V1</th><th class="num">EfficientNetB0</th><th class="num">V2</th></tr>
    </thead>
    <tbody>
      <tr><td>RealWaste Accuracy</td><td class="num">70.87%</td><td class="num"><b>86.09%</b></td><td class="num">80.71%</td></tr>
      <tr><td>RealWaste Macro Prec.</td><td class="num">0.7195</td><td class="num"><b>0.8562</b></td><td class="num">0.8155</td></tr>
      <tr><td>RealWaste Macro Recall</td><td class="num">0.6872</td><td class="num"><b>0.8569</b></td><td class="num">0.7986</td></tr>
      <tr class="mid-rule"><td>RealWaste Macro F1</td><td class="num">0.6951</td><td class="num"><b>0.8549</b></td><td class="num">0.8043</td></tr>
      <tr><td>TrashNet Accuracy</td><td class="num">37.60%</td><td class="num"><b>85.38%</b></td><td class="num"><b>85.38%</b></td></tr>
      <tr><td>TrashNet Macro Prec.</td><td class="num">0.3906</td><td class="num">0.8162</td><td class="num"><b>0.8176</b></td></tr>
      <tr><td>TrashNet Macro Recall</td><td class="num">0.3590</td><td class="num">0.7672</td><td class="num"><b>0.7866</b></td></tr>
      <tr class="last-row"><td>TrashNet Macro F1</td><td class="num">0.3178</td><td class="num">0.7674</td><td class="num"><b>0.7933</b></td></tr>
    </tbody>
  </table>

  <div class="fig span-all">
    <img src="{comp_img}" alt="Model comparison chart" style="max-height: 190pt;">
    <div class="fig-cap"><b>Figure 4:</b> Comparison of MobileNetV3 V1, Cloud EfficientNetB0, and MobileNetV3 V2 across held-out accuracy and Macro-F1 (a) and desktop CPU latency vs. deployable artifact size (b).</div>
  </div>

  <h3>6.2 Model Footprint &amp; Inference Latency</h3>
  <p>Table&nbsp;3 lists parameter counts, artifact sizes, and desktop CPU latencies over 30 held-out samples. On the Samsung SM S908E Android phone running <code>v2</code>, a single observed classification on Paper (98.3% confidence) displayed <b>87&nbsp;ms</b> inference latency (Figure&nbsp;1). We report this explicitly as an observed application reading rather than a repeated multi-image benchmark.</p>

  <div class="tbl-cap">Table 3: Model Size, Parameters, &amp; Desktop CPU Latency</div>
  <table>
    <thead>
      <tr><th>Metric</th><th class="num">V1</th><th class="num">EfficientNetB0</th><th class="num">V2</th></tr>
    </thead>
    <tbody>
      <tr><td>Parameters</td><td class="num">942,582</td><td class="num">4,057,257</td><td class="num">942,582</td></tr>
      <tr><td>Artifact Size</td><td class="num">3.572 MB</td><td class="num">27.676 MB</td><td class="num">3.578 MB</td></tr>
      <tr><td>Desktop CPU Latency</td><td class="num">3.838 ms</td><td class="num">397.573 ms</td><td class="num"><b>3.541 ms</b></td></tr>
      <tr><td>Keras/TFLite Parity</td><td class="num">100% (3.22e-6)</td><td class="num">N/A</td><td class="num">100% (5.25e-6)</td></tr>
      <tr class="last-row"><td>Training Duration</td><td class="num">20 epochs</td><td class="num">1,668.76 s</td><td class="num">624.99 s</td></tr>
    </tbody>
  </table>

  <h3>6.3 Automated Testing &amp; Simulated Ingestion</h3>
  <p>All <b>24 Python tests</b> (covering data preparation, FastAPI routes, leakage checks, schema migration, target-separated registry, versioned candidate allocation, and mocked <code>POST /predict</code>) and <b>3 Flutter unit tests</b> passed with zero failures. Streaming all 1,758 TrashNet <code>incoming</code> images through live <code>POST /feedback/batch</code> completed in 96.29&nbsp;s (54.77&nbsp;ms mean per-image latency, 0 rejections), recording 741 confirmed predictions and 1,017 corrections.</p>

  <h3>6.4 Live Cloud Deployment Verification</h3>
  <p>The Tier 2 service was deployed to Render at <code>https://ecosort-backend-gakv.onrender.com</code> and verified on <code>2026-12-07T21:22:44Z</code> via <code>scripts/verify_cloud_deployment.py</code> (Table&nbsp;4). To fit Render free-tier memory limits, the slim Docker image omits TensorFlow, so <code>POST /train</code> and <code>POST /predict</code> (HTTP 503) run on a PC or VM with full <code>requirements.txt</code>, and container restarts reset SQLite unless persistent disk is attached.</p>

  <div class="tbl-cap">Table 4: Live Render Deployment Verification (2026-12-07T21:22:44Z)</div>
  <table>
    <thead>
      <tr><th>Endpoint</th><th class="num">HTTP</th><th class="num">Latency</th><th>Result</th></tr>
    </thead>
    <tbody>
      <tr><td><code>GET /health</code></td><td class="num">200</td><td class="num">617.29 ms</td><td><code>status="ok"</code>, DB ready</td></tr>
      <tr><td><code>POST /feedback</code></td><td class="num">201</td><td class="num">337.21 ms</td><td>Smoke JPEG stored</td></tr>
      <tr><td><code>GET /dataset/stats</code></td><td class="num">200</td><td class="num">—</td><td>Verified count = 1</td></tr>
      <tr class="last-row"><td><code>GET /models/latest</code></td><td class="num">404</td><td class="num">224.39 ms</td><td>Pending <code>.tflite</code> commit</td></tr>
    </tbody>
  </table>

  <h3>6.5 Limitations</h3>
  <p>First, both datasets are public benchmarks rather than photos from Philippine kitchens, leaving local multi-layer sachets and wet wrappers underrepresented. Second, the six-class taxonomy excludes organics, textiles, and multi-material composites, so predictions serve as sorting guidance alongside barangay rules. Third, only one observed Android latency reading (87&nbsp;ms) has been recorded so far, and trained <code>.tflite</code> and plot files await commit from the training machine so Render can serve <code>v2</code> on <code>/models/latest</code>.</p>

  <h2>7. Conclusion &amp; Future Work</h2>
  <p>EcoSort pairs offline Android classification (MobileNetV3-Small, 3.58&nbsp;MB, 3.541&nbsp;ms desktop CPU) with a versioned FastAPI cloud backend (EfficientNetB0 cloud inference, deduplicating ingestion, and SHA-256 OTA updates). Retraining with 1,758 verified incoming samples raised MobileNetV3-Small accuracy by +9.84 percentage points on RealWaste (80.71%) and +47.78 percentage points on TrashNet (85.38%). Future work includes committing the remaining <code>.tflite</code> and plot artifacts for live Render OTA verification, running a 30-image on-device Android latency benchmark for <code>v1</code> and <code>v2</code>, collecting Philippine sachet photos, expanding classes, and evaluating <code>int8</code> quantization.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>Republic of the Philippines. 2001. <i>Republic Act No. 9003: Ecological Solid Waste Management Act of 2000</i>. Official Gazette of the Republic of the Philippines.</li>
    <li>S. Single, S. Iranmanesh, and R. Raad. 2023. RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning. <i>Information</i> 14, 12 (2023), 633.</li>
    <li>M. Yang and G. Thung. 2016. <i>Classification of Trash for Recyclability Status</i>. CS229 Report, Stanford Univ. (TrashNet).</li>
    <li>A. Howard et al. 2019. Searching for MobileNetV3. In <i>Proc. IEEE/CVF ICCV</i>, 1314–1324.</li>
    <li>M. Tan and Q. V. Le. 2019. EfficientNet: Rethinking Model Scaling for CNNs. In <i>Proc. ICML</i>, 6105–6114.</li>
    <li>Google LLC. 2025. LiteRT (TensorFlow Lite) On-Device ML Runtime. https://ai.google.dev/edge/litert</li>
    <li>Google LLC. 2025. Flutter Cross-Platform UI Toolkit. https://flutter.dev</li>
    <li>S. Ram&iacute;rez. 2025. FastAPI Web Framework for Python. https://fastapi.tiangolo.com</li>
  </ol>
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
    html_path = scratch / "acm_report.html"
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
