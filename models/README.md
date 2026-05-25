# Model Files

This folder stores YOLO26n model artifacts.

## Files

| File | Description |
|---|---|
| `yolo26n.pt` | Original PyTorch FP32 model |
| `yolo26n.onnx` | ONNX FP32 export with opset 21 |
| `yolo26n_fp16.mlpackage` | CoreML FP16 export |
| `yolo26n_int8.mlpackage` | CoreML INT8/compressed export |

## Note

Large model files should be tracked with Git LFS.
