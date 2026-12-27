#include "model.h"

#include "easy_timer.h"
#include "logger.h"

WhisperModel::WhisperModel(const WhisperBackend backend)
    : backend_(backend)
{
}

WhisperModel::~WhisperModel()
{
    if (backend_ == WhisperBackend::kRknn) {
        whisper_rknn::releaseWhisperModel(&rknn_.encoderContext);
        whisper_rknn::releaseWhisperModel(&rknn_.decoderContext);
    }
}

int WhisperModel::initialize(const char* const encoderPath, const char* const decoderPath)
{
    EasyTimer timer;
    timer.tik();
#if ENABLE_ONNX_RUNTIME
    if (backend_ == WhisperBackend::kOnnx) {
        const int result = onnx_.initialize(encoderPath, decoderPath);
        if (result == 0) {
            chunkLength_ = onnx_.chunkLength();
            timer.tok();
            timer.printTime("Initialize ONNX models");
        }
        return result;
    }
#endif

    int result = whisper_rknn::initializeWhisperModel(encoderPath, &rknn_.encoderContext);
    if (result != 0) {
        LOG(ERROR) << "Failed to initialize Whisper encoder: result=" << result << ", path=" << encoderPath;
        return result;
    }
    timer.tok();
    timer.printTime("Initialize Whisper encoder");

    result = whisper_rknn::getWhisperChunkLength(rknn_.encoderContext, &chunkLength_);
    if (result != 0) {
        return result;
    }

    timer.tik();
    result = whisper_rknn::initializeWhisperModel(decoderPath, &rknn_.decoderContext);
    if (result != 0) {
        LOG(ERROR) << "Failed to initialize Whisper decoder: result=" << result << ", path=" << decoderPath;
        return result;
    }
    timer.tok();
    timer.printTime("Initialize Whisper decoder");
    return 0;
}

int WhisperModel::chunkLength() const
{
    return chunkLength_;
}

int WhisperModel::transcribe(
    const std::vector<float>& melSpectrogram,
    const VocabEntry* const vocab,
    const int taskCode,
    const bool enableTimestamps,
    TranscriptionHypothesis& hypothesis)
{
#if ENABLE_ONNX_RUNTIME
    if (backend_ == WhisperBackend::kOnnx) {
        return onnx_.transcribe(melSpectrogram, vocab, taskCode, enableTimestamps, hypothesis);
    }
#endif
    return whisper_rknn::runWhisperInference(&rknn_, melSpectrogram, vocab, taskCode, enableTimestamps, hypothesis);
}
