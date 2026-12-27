#pragma once

#include <memory>
#include <vector>

#include "process.h"

namespace whisper_onnx {

using ::TranscriptionHypothesis;

/** Owns the ONNX Runtime sessions for a fixed-shape Whisper model pair. */
class OnnxWhisperContext
{
public:
    OnnxWhisperContext();
    ~OnnxWhisperContext();

    // Replace the loaded models only after both sessions and their tensor shapes are validated.
    int initialize(const char* encoderPath, const char* decoderPath);

    // Return the encoder window in seconds, or zero before initialization.
    int chunkLength() const;

    // The Mel spectrogram must fill one encoder window. The vocabulary contains kVocabSize entries.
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
