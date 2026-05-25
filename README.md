# YOLO26n Deployment, Export, and Optimization Workflow

This repository documents a complete local workflow for setting up, running, exporting, and optimizing **YOLO26n** object detection on an Apple M2 MacBook. The model was validated in its original PyTorch format and exported into ONNX and CoreML formats for deployment-oriented testing.

The goal of this project is to prepare a YOLO26n model for edge AI deployment workflows, including model conversion, runtime compatibility testing, quantization/compression experiments, and future profiling through Qualcomm AI Hub / Qualcomm AI Engine Direct style deployment pipelines.

---

## Project Summary

In this project, YOLO26n was executed locally using the Ultralytics CLI and tested on a sample image. The original PyTorch model was used as the baseline, followed by exports to ONNX, CoreML FP16, and CoreML INT8/compressed formats.

The workflow validates that the exported models preserve detection behavior while slightly improving inference latency and reducing model size.

---

## What Was Done

The following steps were completed:

1. Set up Python and a virtual environment on macOS.
2. Installed Ultralytics YOLO.
3. Ran YOLO26n inference on a sample image.
4. Exported YOLO26n from PyTorch to ONNX.
5. Fixed ONNX Runtime compatibility using `opset=21`.
6. Validated ONNX inference output.
7. Exported YOLO26n to CoreML FP16.
8. Exported YOLO26n to CoreML INT8/compressed format.
9. Compared inference latency and detection outputs.
10. Prepared the workflow for GitHub documentation and Qualcomm AI Hub style deployment.

---

## System Configuration

| Component | Details |
|---|---|
| Machine | Apple MacBook M2 |
| Operating System | macOS |
| Python Version | Python 3.9.6 |
| Framework | Ultralytics YOLO |
| PyTorch Version | Torch 2.8.0 |
| Model | YOLO26n |
| Test Image | `bus.jpg` |
| Execution Backends | PyTorch CPU, ONNX Runtime CPUExecutionProvider, CoreML |
| Primary Objective | Local deployment validation and edge AI optimization preparation |

---

## Repository Structure

```text
yolo26_mac/
├── README.md
├── requirements.txt
├── predict.py
├── bus.jpg
├── yolo26n.pt
├── yolo26n.onnx
├── yolo26n.mlpackage
└── runs/
    └── detect/
```

Recommended files to upload to GitHub:

```text
README.md
requirements.txt
predict.py
bus.jpg
```

Optional files to upload:

```text
yolo26n.onnx
yolo26n.mlpackage
```

Files/folders to avoid uploading:

```text
gurjot_env/
runs/
__pycache__/
.DS_Store
large videos
temporary outputs
private credentials
internal Qualcomm files
```

---

## Environment Setup

### 1. Create Project Folder

```bash
mkdir yolo26_mac
cd yolo26_mac
```

### 2. Create Virtual Environment

```bash
python3 -m venv gurjot_env
source gurjot_env/bin/activate
```

After activation, the terminal should show the environment name:

```text
(gurjot_env)
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install Ultralytics

```bash
pip install -U ultralytics
```

### 5. Verify Installation

```bash
yolo checks
```

---

## Baseline PyTorch Inference

The original YOLO26n PyTorch model was tested using:

```bash
yolo predict model=yolo26n.pt source=bus.jpg
```

Observed output:

```text
Ultralytics 8.4.53
Python-3.9.6
torch-2.8.0 CPU (Apple M2)

image 1/1 bus.jpg: 640x480 4 persons, 1 bus, 39.6ms
Speed: 3.5ms preprocess, 39.6ms inference, 1.0ms postprocess
```

Baseline result:

| Metric | Value |
|---|---|
| Model | YOLO26n |
| Format | PyTorch `.pt` |
| Precision | FP32 |
| Device | CPU |
| Detection Output | 4 persons, 1 bus |
| Inference Time | 39.6 ms |

This PyTorch FP32 run was used as the baseline for comparison.

---

## ONNX Export

YOLO26n was exported to ONNX format using:

```bash
yolo export model=yolo26n.pt format=onnx imgsz=640 opset=21
```

### Why `opset=21` Was Used

The default ONNX export initially generated an ONNX model with opset 22. ONNX Runtime produced a compatibility error because the installed runtime officially supported ONNX opsets only up to version 21.

The issue was fixed by explicitly exporting with:

```bash
opset=21
```

ONNX inference command:

```bash
yolo predict task=detect model=yolo26n.onnx source=bus.jpg
```

The ONNX output was almost identical to the PyTorch output. Only minor confidence score differences were observed, which is expected due to numerical differences between PyTorch and ONNX Runtime operator implementations.

---

## CoreML FP16 Export

For Apple Silicon optimization, the model was exported to CoreML FP16:

```bash
yolo export model=yolo26n.pt format=coreml half=True imgsz=640
```

Inference command:

```bash
yolo predict task=detect model=yolo26n.mlpackage source=bus.jpg
```

Observed output:

```text
Loading yolo26n.mlpackage for CoreML inference...

image 1/1 bus.jpg: 640x640 4 persons, 1 bus, 38.3ms
Speed: 5.1ms preprocess, 38.3ms inference, 1.7ms postprocess
```

CoreML FP16 result:

| Metric | Value |
|---|---|
| Format | CoreML `.mlpackage` |
| Precision | FP16 |
| Detection Output | 4 persons, 1 bus |
| Inference Time | 38.3 ms |

The FP16 CoreML export preserved the detection output while slightly improving inference latency compared with the PyTorch FP32 baseline.

---

## CoreML INT8 / Compressed Export

The model was then exported using CoreML INT8/compressed mode:

```bash
yolo export model=yolo26n.pt format=coreml int8=True imgsz=640
```

An earlier attempt with `data=coco8.yaml` failed because the installed Ultralytics version did not support the `data` argument for CoreML export.

Incorrect command:

```bash
yolo export model=yolo26n.pt format=coreml int8=True imgsz=640 data=coco8.yaml
```

Error:

```text
argument 'data' is not supported for format='coreml'
```

Correct command:

```bash
yolo export model=yolo26n.pt format=coreml int8=True imgsz=640
```

Successful export output:

```text
Running compression pass palettize_weights
CoreML: export success
saved as 'yolo26n.mlpackage' (2.6 MB)
```

Inference command:

```bash
yolo predict task=detect model=yolo26n.mlpackage source=bus.jpg imgsz=640
```

Observed output:

```text
image 1/1 bus.jpg: 640x640 4 persons, 1 bus, 37.4ms
Speed: 7.8ms preprocess, 37.4ms inference, 1.8ms postprocess
```

CoreML INT8/compressed result:

| Metric | Value |
|---|---|
| Format | CoreML `.mlpackage` |
| Compression | INT8 / weight-compressed |
| Model Size | 2.6 MB |
| Detection Output | 4 persons, 1 bus |
| Inference Time | 37.4 ms |

The export log showed a CoreML compression pass using weight palettization. Therefore, the safest technical description is:

```text
CoreML INT8/compressed model
```

or:

```text
8-bit weight-compressed CoreML model
```

---

## Performance Comparison

| Model | Format | Precision / Compression | Inference Time | Detection Output |
|---|---|---:|---:|---|
| YOLO26n | PyTorch `.pt` | FP32 | 39.6 ms | 4 persons, 1 bus |
| YOLO26n | ONNX `.onnx` | FP32 | Similar output | 4 persons, 1 bus |
| YOLO26n | CoreML `.mlpackage` | FP16 | 38.3 ms | 4 persons, 1 bus |
| YOLO26n | CoreML `.mlpackage` | INT8 / compressed | 37.4 ms | 4 persons, 1 bus |

---

## Latency Improvement

The CoreML INT8/compressed model improved inference latency from:

```text
39.6 ms → 37.4 ms
```

Approximate improvement:

```text
2.2 ms faster
~5.5% latency reduction
```

The detection result remained consistent across the tested formats.

---

## Qualcomm AI Hub Deployment Relevance

Qualcomm AI Hub Workbench provides model compilation, profiling, inference, and deployment workflows for Qualcomm-powered devices. It supports model workflows involving PyTorch and ONNX models, and also supports profiling of compiled deployment artifacts such as QNN DLC and QNN Context Binary formats.

For Qualcomm AI Hub style deployment, the most relevant artifact from this project is:

```text
yolo26n.onnx
```

The ONNX model acts as a portable intermediate representation that can be used for further compilation, profiling, and runtime-specific optimization.

A typical Qualcomm AI Hub style workflow can be represented as:

```text
YOLO26n PyTorch model
        ↓
Export to ONNX
        ↓
Validate ONNX inference locally
        ↓
Upload or compile using Qualcomm AI Hub
        ↓
Select target device and runtime
        ↓
Profile latency, memory, and numerical accuracy
        ↓
Generate optimized deployment artifact
        ↓
Deploy on Qualcomm-powered device
```

---

## Qualcomm QNN / AI Engine Direct Context

Qualcomm AI Engine Direct, commonly referred to as QNN, is used for optimized AI execution on Qualcomm platforms. ONNX Runtime also provides a QNN Execution Provider that enables ONNX models to execute through Qualcomm AI Engine Direct SDK on supported Snapdragon devices.

A simplified QNN execution path is:

```text
ONNX Model
    ↓
ONNX Runtime
    ↓
QNN Execution Provider
    ↓
Qualcomm AI Engine Direct
    ↓
CPU / GPU / HTP / NPU backend
```

For optimized Qualcomm deployment, models may be compiled into formats such as:

```text
QNN DLC
QNN Context Binary
Precompiled QNN ONNX
```

These formats are used depending on the target hardware, operating system, and runtime requirements.

---

## Why ONNX Matters for Qualcomm Deployment

ONNX is useful because it provides a framework-independent model representation. In this project, the ONNX export was used to validate that YOLO26n could move beyond the original PyTorch checkpoint into a deployment-friendly format.

The ONNX model can be used for:

- Cross-platform inference
- Runtime compatibility testing
- Qualcomm AI Hub compilation/profiling workflows
- ONNX Runtime based deployment
- QNN Execution Provider based acceleration on supported Qualcomm devices

---

## Troubleshooting Notes

### 1. Python and pip not found

Initial issue:

```text
zsh: command not found: python
zsh: command not found: pip
```

Fix:

```bash
python3 -m venv gurjot_env
source gurjot_env/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -U ultralytics
```

### 2. ONNX Runtime opset issue

Issue:

```text
ONNX Runtime only guarantees support up to opset 21
```

Fix:

```bash
yolo export model=yolo26n.pt format=onnx imgsz=640 opset=21
```

### 3. CoreML INT8 export issue

Issue:

```text
argument 'data' is not supported for format='coreml'
```

Fix:

```bash
yolo export model=yolo26n.pt format=coreml int8=True imgsz=640
```

### 4. Webcam permission issue on macOS

Issue:

```text
OpenCV: not authorized to capture video
Camera failed to properly initialize
```

Fix:

```text
System Settings → Privacy & Security → Camera → Enable Terminal / VS Code
```

Then restart the terminal and run:

```bash
yolo predict model=yolo26n.pt source=0 show=True
```

---

## Example Python Inference Script

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.predict(
    source="bus.jpg",
    imgsz=640,
    save=True
)

print("Prediction completed. Results saved in runs/detect/")
```

---

## requirements.txt

A minimal requirements file can include:

```text
ultralytics
onnx
onnxruntime
coremltools
opencv-python
```

Install using:

```bash
pip install -r requirements.txt
```

---

## Suggested .gitignore

```gitignore
# Python environment
gurjot_env/
venv/
.env/

# Python cache
__pycache__/
*.pyc

# macOS
.DS_Store

# YOLO outputs
runs/

# Large model files - keep optional
# *.pt
# *.onnx
# *.mlpackage/

# Videos and temporary media
*.mp4
*.mov
*.avi
```

---

## Key Learning Outcomes

This project demonstrates:

- Local YOLO26n setup on macOS
- PyTorch inference execution
- ONNX export and compatibility handling
- CoreML FP16 optimization
- CoreML INT8/compressed export
- Latency and output comparison
- Edge AI deployment preparation
- Qualcomm AI Hub / QNN deployment awareness

---

## Final Conclusion

YOLO26n was successfully executed, exported, optimized, and validated on an Apple M2 MacBook. The model was tested in PyTorch FP32, ONNX FP32, CoreML FP16, and CoreML INT8/compressed formats.

The original PyTorch model achieved 39.6 ms inference time, while CoreML FP16 reduced inference time to 38.3 ms and CoreML INT8/compressed export further reduced it to 37.4 ms. All tested formats produced consistent detections on the sample image, identifying 4 persons and 1 bus.

This workflow validates the model conversion and optimization process before preparing the ONNX model for Qualcomm AI Hub based profiling, compilation, and on-device deployment.

---

## References

1. Ultralytics YOLO Export Documentation  
   https://docs.ultralytics.com/modes/export/

2. Ultralytics ONNX Integration Documentation  
   https://docs.ultralytics.com/integrations/onnx/

3. Qualcomm AI Hub Workbench Documentation  
   https://workbench.aihub.qualcomm.com/docs/hub/index.html

4. Qualcomm AI Hub Compile Examples  
   https://workbench.aihub.qualcomm.com/docs/hub/compile_examples.html

5. Qualcomm AI Hub Profile Examples  
   https://workbench.aihub.qualcomm.com/docs/hub/profile_examples.html

6. ONNX Runtime QNN Execution Provider Documentation  
   https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html

7. Qualcomm AI Hub Release Notes  
   https://workbench.aihub.qualcomm.com/docs/hub/release_notes.html

