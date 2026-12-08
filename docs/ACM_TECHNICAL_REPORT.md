# EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation

**Course:** CEMCLRN - Group 7

**Authors:** Nathan James Catapang, Raeka Estrelle Hernaez, Ram Miguel Liwanag, Paul Rhazzel Serrano, Chelsea Nichole Tamayo  

**Repository:** `SmartWasteSegregation_CEMCLRNGRP7`

---

## Abstract

EcoSort is a two-tier machine learning system designed to assist household waste segregation through image classification. It consists of an Android application (Tier 1) and a FastAPI cloud backend (Tier 2). The mobile application uses a TensorFlow Lite version of MobileNetV3-Small to classify waste images locally, allowing classification without an internet connection. Users can confirm or correct predictions, with feedback queued locally when offline and synchronized when connectivity returns.

The backend manages feedback, model versions, and training workflows. It uses EfficientNetB0 for cloud-based classification and supports retraining MobileNetV3-Small for mobile deployment. Using the RealWaste and TrashNet datasets, MobileNetV3-Small V2 achieved 80.71% accuracy on RealWaste and 85.38% on TrashNet, compared with 70.87% and 37.60% from V1. The updated mobile model retained a size of approximately 3.58 MB.

Keywords: Waste Segregation, Image Classification, MobileNetV3-Small, EfficientNetB0, Flutter, TensorFlow Lite, FastAPI

---

## 1. Introduction 

Identifying the correct category of household waste can be difficult, especially when different materials and packaging are mixed together. Items such as plastic containers, paper, cardboard, glass, and metal may be incorrectly disposed of when users are unsure how to classify them.

EcoSort addresses this problem through image classification. Users can capture a photo or select an image from their phone’s gallery to receive a predicted waste category and corresponding segregation guidance.

The project also addresses the limitations of using a fixed mobile model. A model trained on one dataset may perform differently when tested on images from another source. EcoSort therefore combines on-device classification with a cloud backend that receives feedback, supports model retraining, and manages updated model versions.

The main objectives are to develop an Android waste classification application, support offline feedback submission, implement a backend for managing incoming data, and provide a workflow for training and distributing updated models.




---

## 2. System Design & Computing Environments
EcoSort consists of two computing environments connected through REST API endpoints: Mobile (Tier 1) and Cloud (Tier 2).

### 2.1 Mobile Application (Tier 1)
The Android application is developed using Flutter and uses MobileNetV3-Small converted to TensorFlow Lite for on-device classification. Users can capture an image using the camera or select one from the gallery. Images are processed as RGB inputs resized to 224 × 224 with float32 values ranging from 0 to 255. The application displays the predicted category, confidence score, class probabilities, and segregation guidance. Predictions below the configured 60% confidence threshold are flagged for the user. Users can confirm or correct predictions. Feedback is stored in a local queue when offline and synchronized with the backend when an internet connection becomes available.
The application also includes a model management screen for checking updates, downloading and activating model versions, and rolling back to a previous version.

### EcoSort home screen
<img width="267" height="476" alt="image" src="https://github.com/user-attachments/assets/ec7caab8-46fa-45dc-9a89-55b6f9c48b45" />

### EcoSort classification result
<img width="268" height="488" alt="image" src="https://github.com/user-attachments/assets/3b70d9a8-7faf-4cd5-82f8-a293adc9ef85" />

### 2.2 Cloud Backend (Tier 2)
The backend is implemented using Python and FastAPI. It handles image submissions, feedback validation, model training, and model version management. SQLite stores feedback and model records, while LocalFileStorage manages submitted image files.

The backend supports two model workflows:
* EfficientNetB0: Used for higher-capacity cloud classification and training.
* MobileNetV3-Small: Retrained to produce updated models for mobile deployment.

The backend provides endpoints for feedback submission, batch ingestion, prediction, training, model publication, and model downloads.
Before publication, updated mobile models undergo accuracy and TensorFlow Lite compatibility checks. The mobile application can retrieve approved model information, download the model, verify its SHA-256 checksum, and activate it.

### 2.3 System Architecture

### 2.4 Technologies Used 
|Component         |Technology       |Purpose                         |
|------------------|-----------------|--------------------------------|
|Mobile application|Flutter          |Android interface               |
|Mobile inference  |TensorFlow Lite  |On-device classification        |
|Mobile model      |MobileNetV3-Small|Lightweight image classification|
|Backend           |Python, FastAPI  |API and data processing         |
|Database          |SQLite           |Feedback and model records      |
|Cloud model       |EfficientNetB0   |Cloud-based classification      |
|Image storage     |LocalFileStorage |Submitted image storage         |

MobileNetV3-Small was selected for mobile deployment because of its compact size, while EfficientNetB0 provides a higher-capacity model for cloud processing.

---

## 3. Dataset and Data Preparation
EcoSort uses two publicly available datasets: RealWaste and TrashNet. The system supports six categories defined in configs/labels.json:
* Cardboard
* Glass
* Metal
* Paper
* Plastic
* Trash

### 3.1 RealWaste
RealWaste contains 4,752 images across nine original categories. After excluding unsupported categories, 3,587 images were retained for the project.

The dataset was divided into:
|Partition |Images   |
|----------|--------:|
|Training  |2,510    |
|Validation|538      |
|Testing   |539      |
|**Total** |**3,587**|

### 3.2 TrashNet
TrashNet originally contains 2,527 images. After duplicate and conflicting-label checks, 2,519 images were retained.

The images were divided into:
|Partition          |Images   |
|-------------------|--------:|
|Incoming simulation|1,758    |
|Validation         |378      |
|Testing            |383      |
|**Total**          |**2,519**|

The incoming images were submitted to the FastAPI backend to simulate mobile feedback. They are existing TrashNet images and were not personally collected from Filipino users.

### 3.3 Data Preparation and Leakage Prevention
The dataset preparation process includes image validation, label mapping, duplicate checking, and manifest generation.
The training scripts use assert_no_test_leakage() to check that held-out test images are not included in training or validation data.

[insert class distribution img]
---

## 4. Machine Learning Implementation

### 4.1 MobileNetV3-Small V1
The initial mobile model uses a pretrained ImageNet MobileNetV3-Small backbone, followed by global average pooling, dropout, and a six-class softmax output layer. It was trained for 20 epochs using the RealWaste training set. Training used the Adam optimizer, sparse categorical cross-entropy loss, and image augmentation. The trained model was exported to TensorFlow Lite for use in the Android application.

### 4.2 EfficientNetB0 Cloud Model
The cloud model uses EfficientNetB0 with ImageNet weights, global average pooling, dropout, and a six-class softmax output layer. As implemented in ml/05_train_cloud_model.py, training combines RealWaste training images with ingested feedback from the backend. The validation set combines RealWaste and TrashNet validation images. Training uses eight frozen-backbone epochs followed by three fine-tuning epochs. During fine-tuning, the top 30 layers are unfrozen while Batch Normalization layers remain frozen.

### 4.3 MobileNetV3-Small V2
The updated mobile model is implemented in ml/06_retrain_mobile_model.py. It uses the same MobileNetV3-Small architecture as V1 and incorporates ingested feedback into training. Training consists of ten frozen-backbone epochs followed by five fine-tuning epochs. The top 40 layers are unfrozen during fine-tuning, while Batch Normalization layers remain frozen. The resulting model is exported to TensorFlow Lite for mobile deployment.

### 4.4 Model Export and Publication
The Keras and TensorFlow Lite models use the same 224 × 224 RGB input configuration. The V2 model achieved 100% predicted-class agreement between Keras and TensorFlow Lite across 30 samples, with a maximum probability difference of 5.25 × 10⁻⁶. The publication script, ml/07_publish_model.py, checks the model’s input and output shapes, prediction difference, and performance against V1 before allowing publication.

---

## 5. System Integration & Challenges Encountered

### 5.1 Mobile and Cloud Integration
The mobile application communicates with the backend through REST API endpoints. Confirmed or corrected predictions can be queued locally and synchronized when connectivity becomes available.

The backend validates incoming feedback, checks for duplicate submissions and conflicting labels, and stores accepted records for subsequent training.

The Android application demonstration also showed successful feedback synchronization. The Cloud Sync Queue displayed confirmed entries with SYNCED statuses and reported two items synchronized with zero failures in the displayed session.

[insert cloud synchronization queue img]

[insert model and cloud settings img]

### 5.2 Challenges Encountered
* `Preprocessing Consistency`. Image preprocessing needed to remain consistent between training and mobile inference. The project standardized the model input configuration and verified Keras-to-TensorFlow Lite prediction agreement.
* `Android Compatibility`. The mobile application required adjustments to its Android build configuration and TensorFlow Lite Flutter integration before it could run successfully on a physical Android device.
* `Dataset Portability`. Dataset manifests initially relied on machine-specific file paths. Repository-relative paths were used to improve compatibility across development environments.
Model Generalization. V1 performed considerably worse on TrashNet than on RealWaste. Incorporating incoming TrashNet images into training helped improve V2 performance on both test datasets.

---

## 6. Performance Evaluation & Results

###  6.1 Model Performance
The models were evaluated using the held-out RealWaste and TrashNet test partitions.

|Metric                   |MobileNetV3 V1|EfficientNetB0|MobileNetV3 V2|
|-------------------------|-------------:|-------------:|-------------:|
|RealWaste Accuracy       |70.87%        |**86.09%**    |80.71%        |
|RealWaste Macro Precision|0.7195        |**0.8562**    |0.8155        |
|RealWaste Macro Recall   |0.6872        |**0.8569**    |0.7986        |
|RealWaste Macro F1-score |0.6951        |**0.8549**    |0.8043        |
|TrashNet Accuracy        |37.60%        |85.38%        |85.38%        |
|TrashNet Macro Precision |0.3906        |0.8162        |**0.8176**    |
|TrashNet Macro Recall    |0.3590        |0.7672        |**0.7866**    |
|TrashNet Macro F1-score  |0.3178        |0.7674        |**0.7933**    |

V1 achieved 70.87% accuracy on RealWaste but only 37.60% on TrashNet. After incorporating incoming TrashNet images into training, V2 reached 80.71% on RealWaste and 85.38% on TrashNet.
Compared with V1, V2 improved by 9.84 percentage points on RealWaste and 47.78 percentage points on TrashNet.

EfficientNetB0 achieved the highest RealWaste accuracy at 86.09%. On TrashNet, EfficientNetB0 and V2 both achieved 85.38% accuracy, while V2 recorded the higher macro F1-score.

[insert model comparison img]

[insert RealWaste confusion matrix]

[insert trashnet confusion matrix]

### 6.2 Model Size and Inference Performance

|Metric             |MobileNetV3 V1|EfficientNetB0|MobileNetV3 V2|
|-------------------|-------------:|-------------:|-------------:|
|Parameters         |942,582       |4,057,257     |942,582       |
|Model Size         |3.572 MB      |27.676 MB     |3.578 MB      |
|Desktop CPU Latency|3.838 ms      |397.573 ms    |3.541 ms      |
|Training Duration  |20 epochs     |1,668.76 s    |624.99 s      |

MobileNetV3-Small V2 retained a compact size of 3.578 MB and recorded a desktop CPU inference latency of 3.541 ms. 

During the Android demonstration, the V2 model classified a sample image as Paper with 98.3% confidence and a displayed inference time of 87 ms. This is an observed application result, not a repeated device benchmark.

### 6.3 System Testing
The automated Python test suite completed 18 tests with zero failures, while the Flutter application passed its three unit tests.

During simulated feedback ingestion, all 1,758 incoming TrashNet images were accepted by the FastAPI backend. The process took 96.29 seconds, with a mean ingestion latency of 54.77 ms per image.

The Keras and TensorFlow Lite models also achieved 100% predicted-class agreement across the 30 samples used for verification.

### 6.4 Cloud Deployment
The repository includes Docker and Render deployment configurations, along with backend endpoints for health checks, feedback submission, training, and model management.

[Insert verified deployment details from Member 1, including the live backend URL and successful endpoint tests.]

### 6.5 Limitations
The datasets are publicly available and do not consist entirely of photographs from Philippine households. The model may have difficulty recognizing locally common packaging, particularly multi-layer sachets and wrappers.

The system is also limited to six waste categories. Some items contain multiple materials and may not fit clearly into one category. Predictions should therefore be treated as guidance rather than a final determination of whether an item is recyclable or accepted by a local collection facility.

---
## 7. Conclusion and Future Work
EcoSort combines on-device waste classification with cloud-based feedback management and model training. The Android application uses MobileNetV3-Small for offline classification, while the FastAPI backend manages feedback, training workflows, and model updates.
MobileNetV3-Small V2 improved accuracy from 70.87% to 80.71% on RealWaste and from 37.60% to 85.38% on TrashNet while retaining a model size of approximately 3.58 MB.
The project demonstrates the integration of mobile inference, offline feedback queuing, cloud synchronization, model evaluation, and model version management. Future work includes collecting more Philippine household waste images, expanding the supported categories, and testing the application across different Android devices and conditions.
References

