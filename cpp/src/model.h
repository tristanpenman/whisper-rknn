#pragma once

#include <vector>

#include "process.h"
#if ENABLE_ONNX_RUNTIME
#include "whisper_onnx.h"
#endif
#include "whisper_rknn.h"

enum class WhisperBackend
{
    kInvalid,
    kRknn,
    kOnnx,
};

class WhisperModel
{
public:
    explicit WhisperModel(WhisperBackend backend);
    ~WhisperModel();

    WhisperModel(const WhisperModel&) = delete;
    WhisperModel& operator=(const WhisperModel&) = delete;

    int initialize(const char* encoderPath, const char* decoderPath);
    int chunkLength() const;
    int transcribe(
        const std::vector<float>& melSpectrogram,
        const VocabEntry* vocab,
        int taskCode,
        bool enableTimestamps,
        TranscriptionHypothesis& hypothesis);

private:
    WhisperBackend backend_;
    int chunkLength_ = 0;
    whisper_rknn::RknnWhisperContext rknn_;
#if ENABLE_ONNX_RUNTIME
    whisper_onnx::OnnxWhisperContext onnx_;
#endif
};
