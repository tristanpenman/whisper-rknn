# Plan

## Inference

- ~~Get RKNN model zoo example working~~
- ~~Import relevant C++ source from model zoo example~~
- ~~Transcribe from WAV file~~
- ~~Import Android wrappers from Marian/VLM RKNN projects~~
- Transcribe from microphone

### Native CPU fallback

- ~~Reuse the 20-second Whisper base ONNX encoder and decoder, or export them with `./scripts/convert-whisper.sh --onnx-only base 20`.~~
- ~~Add an [ONNX Runtime C++](https://onnxruntime.ai/docs/get-started/with-cpp.html) backend.~~
  - ~~Share audio preprocessing and decoding logic with RKNN.~~
  - ~~Wire up batch transcription first, then streaming.~~
- Add a CPU-only Linux build that runs without RKNN, and let users select it with `--backend cpu`.
- Add opt-in automatic fallback on RK3588 when the NPU or RKNN runtime is unavailable at startup.
  - Load the RKNN library on demand and configure the ONNX model paths separately.
- Compare C++ CPU output with the Python ONNX demo on the English and Chinese samples.
  - ~~Run both Docker build checks.~~
  - Test streaming and fallback, and measure CPU speed on RK3588.

## Streaming

- ~~Investigate other streaming implementations~~
  - ~~[Whisper-Streaming](https://github.com/ufal/whisper_streaming)~~
  - ~~[SimulStreaming](https://github.com/ufal/SimulStreaming)~~
- ~~RKNN implementation of streaming~~
- ~~Vanilla C++ implementation of streaming~~

## Fallbacks

- Reimplement a local-agreement fallback for stalled streaming
- Force-commit the latest hypothesis after ten seconds of buffered audio (capped by the model window)
  - Advance and reset agreement
  - Retain five-second updates and normal agreement by default
- Handle empty hypotheses, boundary context loss, and end-of-input flushing without duplication
- Fix alignment
  - Preserve repeated phrases
  - Avoid double-removing timestamped context
  - Prevent unclosed segments from advancing audio trimming
- Test fallback and window progression
  - Document accuracy tradeoffs and validate both Docker builds and target-device transcription

## Testing

- ~~Print real-time factor stats~~
- ~~Sample wave files in different languages~~
- Decoder loop stats
- Evaluation scripts

## Conversion

- ~~Basic model conversion script~~
- ~~Document conversion process in README~~
- Alternative conversion path for streaming (maybe)
