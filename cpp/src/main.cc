// Copyright (c) 2024 by Rockchip Electronics Co., Ltd. All Rights Reserved.
// Copyright (c) 2026 by Tristan Penman
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "audio_utils.h"
#include "easy_timer.h"
#include "logger.h"
#include "model.h"
#include "process.h"

namespace {

constexpr char kEnglishVocabPath[] = "./model/vocab_en.txt";
constexpr char kChineseVocabPath[] = "./model/vocab_zh.txt";
constexpr int kEnglishTaskCode = 50259;
constexpr int kChineseTaskCode = 50260;

WhisperBackend selectWhisperBackend(const char* const encoderPath, const char* const decoderPath)
{
    const auto encoderExtension = std::filesystem::path(encoderPath).extension();
    const auto decoderExtension = std::filesystem::path(decoderPath).extension();
    if ((encoderExtension != ".rknn" && encoderExtension != ".onnx") ||
        (decoderExtension != ".rknn" && decoderExtension != ".onnx")) {
        LOG(ERROR) << "Encoder and decoder model paths must have a .rknn or .onnx extension.";
        return WhisperBackend::kInvalid;
    }
    if (encoderExtension != decoderExtension) {
        LOG(ERROR) << "Encoder and decoder models must use the same format.";
        return WhisperBackend::kInvalid;
    }
    if (encoderExtension == ".onnx") {
#if ENABLE_ONNX_RUNTIME
        return WhisperBackend::kOnnx;
#else
        LOG(ERROR) << "ONNX inference is disabled in this build.";
        return WhisperBackend::kInvalid;
#endif
    }
    return WhisperBackend::kRknn;
}

}  // namespace

int main(int argc, char** argv)
{
    Logger::configure();

    bool enableNeon = true;
    bool enableTimestamps = false;
    int argumentOffset = 0;
    while (argumentOffset + 1 < argc) {
        const char* argument = argv[argumentOffset + 1];
        if (std::strcmp(argument, "--disable-neon") == 0) {
            enableNeon = false;
        } else if (std::strcmp(argument, "--enable-timestamps") == 0) {
            enableTimestamps = true;
        } else {
            break;
        }
        ++argumentOffset;
    }

    if (argc != 5 + argumentOffset) {
        LOG(ERROR) << "Usage: " << argv[0]
                   << " [--disable-neon] [--enable-timestamps]"
                      " <encoder_path> <decoder_path> <task> <audio_path>";
        return -1;
    }

    const char* encoderPath = argv[1 + argumentOffset];
    const char* decoderPath = argv[2 + argumentOffset];
    const char* task = argv[3 + argumentOffset];
    const char* audioPath = argv[4 + argumentOffset];
    const char* vocabPath = nullptr;
    int taskCode = 0;

    // Check supported languages
    if (std::strcmp(task, "en") == 0) {
        vocabPath = kEnglishVocabPath;
        taskCode = kEnglishTaskCode;
    } else if (std::strcmp(task, "zh") == 0) {
        vocabPath = kChineseVocabPath;
        taskCode = kChineseTaskCode;
    } else {
        LOG(ERROR) << "Currently only English or Chinese recognition tasks are supported. "
                      "Please specify <task> as en or zh.";
        return -1;
    }

    const WhisperBackend backend = selectWhisperBackend(encoderPath, decoderPath);
    if (backend == WhisperBackend::kInvalid) {
        return -1;
    }

    int result = 0;
    EasyTimer timer;
    WhisperModel model(backend);
    std::vector<float> audioData;
    std::vector<float> melFilters(kNumMels * kMelFilterSize);
    std::vector<VocabEntry> vocab(kVocabSize);
    TranscriptionHypothesis transcriptionHypothesis;
    AudioBuffer audio = {};

    timer.tik();
    result = readAudio(audioPath, &audio);
    if (result != 0) {
        LOG(ERROR) << "Failed to read audio: result=" << result << ", path=" << audioPath;
        return EXIT_FAILURE;
    }

    if (audio.numChannels == 2) {
        result = convertChannels(&audio);
        if (result != 0) {
            LOG(ERROR) << "Failed to convert audio channels: result=" << result;
            return EXIT_FAILURE;
        }
    }

    if (audio.sampleRate != kSampleRate) {
        result = resampleAudio(&audio, audio.sampleRate, kSampleRate);
        if (result != 0) {
            LOG(ERROR) << "Failed to resample audio: result=" << result;
            return EXIT_FAILURE;
        }
    }
    timer.tok();
    timer.printTime("Read and normalize audio");

    timer.tik();
    result = readMelFilters(
        kMelFiltersPath,
        melFilters.data(),
        static_cast<int>(melFilters.size()));
    if (result != 0) {
        LOG(ERROR) << "Failed to read Mel filters: result=" << result
                   << ", path=" << kMelFiltersPath;
        return EXIT_FAILURE;
    }

    result = readVocab(vocabPath, vocab.data());
    if (result != 0) {
        LOG(ERROR) << "Failed to read vocabulary: result=" << result << ", path=" << vocabPath;
        return EXIT_FAILURE;
    }
    timer.tok();
    timer.printTime("Read Mel filters and vocabulary");

    result = model.initialize(encoderPath, decoderPath);
    if (result != 0) {
        return EXIT_FAILURE;
    }
    const int chunkLength = model.chunkLength();
    audioData.resize(kNumMels * chunkLength * kSampleRate / kHopLength, 0.0f);
    LOG(INFO) << "Model chunk length: " << chunkLength << " seconds";

    timer.tik();
    preprocessAudio(&audio, melFilters.data(), audioData, chunkLength, enableNeon);
    result = model.transcribe(
        audioData,
        vocab.data(),
        taskCode,
        enableTimestamps,
        transcriptionHypothesis);
    if (result != 0) {
        LOG(ERROR) << "Whisper inference failed: result=" << result;
        return EXIT_FAILURE;
    }
    timer.tok();
    timer.printTime("Run Whisper inference");

    std::cout << "\nWhisper output token IDs: ";
    for (const auto& tokenId : transcriptionHypothesis.tokenIds) {
        std::cout << tokenId << ' ';
    }
    std::cout << '\n';

    std::cout << "\nWhisper output text: ";
    std::cout << transcriptionHypothesis.text << '\n';

    {
        const float inferenceTime = timer.elapsedMs() / 1000.0f;
        const float audioLength = std::min(
            audio.numFrames / static_cast<float>(kSampleRate),
            static_cast<float>(chunkLength));
        const float realTimeFactor = inferenceTime / audioLength;
        LOG(INFO) << std::fixed << std::setprecision(3)
                  << "Real Time Factor (RTF): " << inferenceTime << " / " << audioLength
                  << " = " << realTimeFactor;
    }

    return 0;
}
