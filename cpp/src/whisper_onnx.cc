#include "whisper_onnx.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include "logger.h"

namespace whisper_onnx {

namespace {

constexpr char kEncoderInputName[] = "x";
constexpr char kDecoderTokenName[] = "tokens";
constexpr char kDecoderAudioName[] = "audio";
constexpr int kMelFramesPerSecond = kSampleRate / kHopLength;

#if defined(__ANDROID__)
constexpr char kRuntimeLibrary[] = "libonnxruntime.so";
#else
constexpr char kRuntimeLibrary[] = "libonnxruntime.so.1";
#endif

void initializeRuntime()
{
    // Keep the library loaded for the lifetime of the API table cached by ONNX Runtime's C++ wrapper.
    static void* const handle = [] {
        const auto closeLibrary = [](void* const library) { dlclose(library); };
        std::unique_ptr<void, decltype(closeLibrary)> library(
            dlopen(kRuntimeLibrary, RTLD_NOW | RTLD_LOCAL), closeLibrary);
        if (!library) {
            throw std::runtime_error(std::string("Could not load ") + kRuntimeLibrary + ": " + dlerror());
        }

        const auto getApiBase = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(library.get(), "OrtGetApiBase"));
        if (getApiBase == nullptr) {
            throw std::runtime_error("ONNX Runtime library does not export OrtGetApiBase");
        }
        const OrtApi* const api = getApiBase()->GetApi(ORT_API_VERSION);
        if (api == nullptr) {
            throw std::runtime_error("ONNX Runtime library does not support the required API version");
        }
        Ort::InitApi(api);
        return library.release();
    }();
    (void)handle;
}

std::vector<std::int64_t> tensorShape(
    const Ort::TypeInfo& type,
    const ONNXTensorElementDataType expectedType,
    const char* const tensorName)
{
    if (type.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::runtime_error(std::string(tensorName) + " must be a tensor");
    }
    const Ort::ConstTensorTypeAndShapeInfo tensor = type.GetTensorTypeAndShapeInfo();
    if (tensor.GetElementType() != expectedType) {
        throw std::runtime_error(std::string(tensorName) + " has an unexpected element type");
    }
    auto shape = tensor.GetShape();
    const bool hasNonPositiveDimension = std::any_of(shape.begin(), shape.end(), [](const std::int64_t size) {
        return size <= 0;
    });
    if (hasNonPositiveDimension) {
        throw std::runtime_error(std::string(tensorName) + " must have fixed positive dimensions");
    }
    return shape;
}

}  // namespace

struct OnnxWhisperContext::State
{
    // The environment must outlive both sessions.
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "whisper-onnx"};
    Ort::Session encoder_{nullptr};
    Ort::Session decoder_{nullptr};
    std::string encoderOutputName_;
    std::string decoderOutputName_;
    std::vector<std::int64_t> melShape_;
    std::vector<std::int64_t> tokenShape_;
};

OnnxWhisperContext::OnnxWhisperContext() = default;
OnnxWhisperContext::~OnnxWhisperContext() = default;

int OnnxWhisperContext::initialize(const char* const encoderPath, const char* const decoderPath)
{
    try {
        initializeRuntime();
        auto state = std::make_unique<State>();
        const Ort::SessionOptions options;
        state->encoder_ = Ort::Session(state->environment_, encoderPath, options);
        state->decoder_ = Ort::Session(state->environment_, decoderPath, options);

        const auto encoderInputs = state->encoder_.GetInputNames();
        const auto encoderOutputs = state->encoder_.GetOutputNames();
        if (encoderInputs.size() != 1 || encoderInputs.front() != kEncoderInputName ||
            encoderOutputs.size() != 1) {
            throw std::runtime_error("Encoder must have one input named x and one output");
        }
        state->melShape_ = tensorShape(
            state->encoder_.GetInputTypeInfo(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Encoder input");
        const auto encodedShape = tensorShape(
            state->encoder_.GetOutputTypeInfo(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Encoder output");
        if (state->melShape_.size() != 3 || state->melShape_[0] != 1 ||
            state->melShape_[1] != kNumMels ||
            state->melShape_[2] % kMelFramesPerSecond != 0 ||
            state->melShape_[2] / kMelFramesPerSecond > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Encoder input must have shape [1, 80, frames] for whole seconds of audio");
        }
        if (encodedShape.size() != 3 || encodedShape[0] != 1 ||
            encodedShape[1] != state->melShape_[2] / 2) {
            throw std::runtime_error("Encoder output must have shape [1, frames / 2, features]");
        }

        const auto decoderInputs = state->decoder_.GetInputNames();
        const auto decoderOutputs = state->decoder_.GetOutputNames();
        const auto tokenInput = std::find(decoderInputs.begin(), decoderInputs.end(), kDecoderTokenName);
        const auto audioInput = std::find(decoderInputs.begin(), decoderInputs.end(), kDecoderAudioName);
        if (decoderInputs.size() != 2 || tokenInput == decoderInputs.end() ||
            audioInput == decoderInputs.end() || decoderOutputs.size() != 1) {
            throw std::runtime_error("Decoder must have tokens and audio inputs and one output");
        }
        state->tokenShape_ = tensorShape(
            state->decoder_.GetInputTypeInfo(tokenInput - decoderInputs.begin()),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, "Decoder token input");
        const auto audioShape = tensorShape(
            state->decoder_.GetInputTypeInfo(audioInput - decoderInputs.begin()),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Decoder audio input");
        const auto logitsShape = tensorShape(
            state->decoder_.GetOutputTypeInfo(0), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Decoder output");
        if (state->tokenShape_.size() != 2 || state->tokenShape_[0] != 1 ||
            state->tokenShape_[1] < 4 || state->tokenShape_[1] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Decoder token input must have shape [1, token capacity] with room for a prompt");
        }
        if (audioShape != encodedShape) {
            throw std::runtime_error("Decoder audio input shape must match the encoder output shape");
        }
        if (logitsShape != std::vector<std::int64_t>{1, state->tokenShape_[1], kVocabSize}) {
            throw std::runtime_error("Decoder output must have shape [1, token capacity, vocabulary size]");
        }

        state->encoderOutputName_ = encoderOutputs.front();
        state->decoderOutputName_ = decoderOutputs.front();
        state_ = std::move(state);
        return 0;
    } catch (const std::exception& error) {
        LOG(ERROR) << "Failed to initialize ONNX encoder '" << encoderPath << "' and decoder '"
                   << decoderPath << "': " << error.what();
        return -1;
    }
}

int OnnxWhisperContext::chunkLength() const
{
    return state_ ? static_cast<int>(state_->melShape_[2] / kMelFramesPerSecond) : 0;
}

int OnnxWhisperContext::transcribe(
    const std::vector<float>& melSpectrogram,
    const VocabEntry* const vocab,
    const int taskCode,
    const bool enableTimestamps,
    TranscriptionHypothesis& hypothesis)
{
    hypothesis = {};
    if (!state_ || vocab == nullptr) {
        LOG(ERROR) << "ONNX transcription requires initialized models and a vocabulary";
        return -1;
    }
    const auto& melShape = state_->melShape_;
    const std::size_t melSize = static_cast<std::size_t>(melShape[2]) * kNumMels;
    if (melSpectrogram.size() != melSize) {
        LOG(ERROR) << "Expected " << melSize << " Mel values, got " << melSpectrogram.size();
        return -1;
    }

    const char* stage = "encoder";
    try {
        Ort::AllocatorWithDefaultOptions allocator;
        Ort::Value mel = Ort::Value::CreateTensor<float>(allocator, melShape.data(), melShape.size());
        std::copy(melSpectrogram.begin(), melSpectrogram.end(), mel.GetTensorMutableData<float>());

        constexpr const char* encoderInputNames[] = {kEncoderInputName};
        const char* const encoderOutputNames[] = {state_->encoderOutputName_.c_str()};
        auto encoderResult = state_->encoder_.Run(
            Ort::RunOptions{nullptr}, encoderInputNames, &mel, 1, encoderOutputNames, 1);

        stage = "decoder";
        const Ort::MemoryInfo cpuMemory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        constexpr const char* decoderInputNames[] = {kDecoderTokenName, kDecoderAudioName};
        const char* const decoderOutputNames[] = {state_->decoderOutputName_.c_str()};
        std::array<Ort::Value, 2> decoderInputs{Ort::Value{nullptr}, std::move(encoderResult.front())};
        const auto& tokenShape = state_->tokenShape_;
        return decodeWhisperTokens(
            static_cast<int>(tokenShape[1]), vocab, taskCode, enableTimestamps,
            [&](std::vector<std::int64_t>& tokens, const int tokenIndex, float* const logits) {
                decoderInputs[0] = Ort::Value::CreateTensor<std::int64_t>(
                    cpuMemory, tokens.data(), tokens.size(), tokenShape.data(), tokenShape.size());
                const auto outputs = state_->decoder_.Run(
                    Ort::RunOptions{nullptr}, decoderInputNames,
                    decoderInputs.data(), decoderInputs.size(), decoderOutputNames, 1);
                const float* const output = outputs.front().GetTensorData<float>();
                std::copy_n(output + static_cast<std::size_t>(tokenIndex) * kVocabSize, kVocabSize, logits);
                return 0;
            },
            hypothesis);
    } catch (const std::exception& error) {
        LOG(ERROR) << "ONNX " << stage << " inference failed: " << error.what();
        return -1;
    }
}

}  // namespace whisper_onnx
