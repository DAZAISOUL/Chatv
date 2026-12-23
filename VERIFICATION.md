# Here Voice Studio — Verification report

## Checks completed in this workspace

- Loaded the supplied checkpoint with `torch.load(..., weights_only=True)`; no unrestricted pickle loading was needed.
- Confirmed checkpoint metadata: RVC v2, F0 enabled, 768-dimensional features, 32,000 Hz synthesis rate, and speaker embedding matrix `[109, 256]`.
- Confirmed the supplied `.pth.zip` is a native PyTorch ZIP checkpoint layout (`data.pkl` plus tensor storage entries), which the updated Android importer recognizes and stores as `.pth`.
- Compiled `RvcAudioMath.kt` with Kotlin/JVM.
- Ran deterministic DSP checks: YIN pitch estimates for 80, 100, 130, 200, 260, 440 and 700 Hz; silence rejection; nearest-neighbour 2× ContentVec upsampling; 32→48 kHz duration/tone preservation; coarse F0 bin bounds/order. All passed in this workspace.
- Compiled the JUnit test source against a minimal local JUnit API stub to check Kotlin syntax.
- Parsed every Python file in `voice/` with Python AST and parsed `AndroidManifest.xml`; all passed.
- Verified that the new application ID is `com.here.audiobridge.voice`, while the original project uses `com.here.audiobridge`.
- Aligned QNN dependencies with Qualcomm's Android Maven package compatibility table: ONNX Runtime Android 1.30.0, QNN EP 2.9.0, QAIRT/QNN runtime 2.53.0.

## Not yet verified

- A complete Android Gradle build or APK installation. This workspace has no Gradle executable/wrapper and no Android SDK installation.
- Successful export of this exact checkpoint into `ga.onnx` / `gb.onnx` in GitHub Actions. The workflow performs that export and must complete successfully in the target repository.
- ONNX inference on the actual tablet, QNN GPU/HTP operator coverage, XNNPACK throughput, and fallback behavior under device execution.
- Actual microphone/virtual-microphone routing on HyperOS/Shizuku, subjective voice quality, long-session thermal throttling, and measured end-to-end latency.

## Important engineering limitation

The current low-latency F0 estimator is YIN. It is lightweight and passed synthetic-pitch tests, but it is not equivalent to RMVPE/Harvest and can be less accurate on breathy, noisy, or complex voiced speech. The app's live path is implemented in source, but it must not be described as fully device-validated until the Android build, model export, and tablet tests above pass.
