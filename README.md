# Here Voice Studio

Standalone Android voice-conversion app derived from the user's Here-c project.

## Status

This repository was empty when inspected. It is being initialized for the standalone app; the full Android source tree and model-export pipeline still need to be imported before this repository can build an APK.

## Target device

- Xiaomi Pad 7 Pro (Snapdragon 8s Gen 3, ARM64)
- Android 10+
- Package ID: `com.here.audiobridge.voice` (kept separate from the original `com.here.audiobridge` app)

## Planned runtime

- RVC v2, F0-enabled checkpoints with 768-dimensional features
- ONNX Runtime with Qualcomm QNN where supported
- XNNPACK / CPU fallback
- Streaming microphone input and low-latency output
- Runtime diagnostics and benchmark reporting

## Important limitations

A `.pth` checkpoint is not directly executable by ONNX Runtime. It must first be exported into compatible inference graphs and accompanied by the required feature-extractor and pitch-estimation models. Accelerator availability does not guarantee that every graph operator is supported by the GPU/NPU.

No APK or device-level performance result is published from this repository yet. Build and on-device validation are required before calling the app production-ready.

## Model files and privacy

Do not commit private checkpoints, API tokens, signing keys, keystores, or user data. Model weights should be distributed separately with appropriate permission and integrity hashes.

## Build

The Android source tree and CI workflow will be added in the next import step. A successful build should run unit tests before producing the APK artifact.
