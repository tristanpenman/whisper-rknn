#pragma once

#include <memory>
#include <vector>

#include "process.h"

namespace whisper_onnx {

using ::TranscriptionHypothesis;

class OnnxWhisperContext
{
public:
    OnnxWhisperContext();
    ~OnnxWhisperContext();

    int initialize(const char* encoderPath, const char* decoderPath);
    int chunkLength() const;
    int transcribe(
        const std::vector<float>& melSpectrogram,
        const VocabEntry* vocab,
        int taskCode,
        bool enableTimestamps,
        TranscriptionHypothesis& hypothesis);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace whisper_onnx
