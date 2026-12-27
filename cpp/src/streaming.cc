// Copyright (c) 2026 by Tristan Penman
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>

#include "audio_utils.h"
#include "candidate.h"
#include "easy_timer.h"
#include "local_agreement.h"
#include "logger.h"
#include "model.h"
#include "process.h"
#include "string_utils.h"

namespace {

constexpr char kEnglishVocabPath[] = "./model/vocab_en.txt";
constexpr char kChineseVocabPath[] = "./model/vocab_zh.txt";
constexpr int kEnglishTaskCode = 50259;
constexpr int kChineseTaskCode = 50260;
constexpr int kUpdateLengthSeconds = 5;
constexpr int kContextLengthSeconds = 1;

std::string renderTokens(
    const std::vector<int>& tokenIds,
    const std::vector<VocabEntry>& vocab,
    bool decodeChinese)
{
    std::string text;
    for (const int tokenId : tokenIds) {
        if (tokenId >= 0 && tokenId < static_cast<int>(vocab.size())) {
            text += vocab[tokenId].token;
        }
    }
    replaceSubstring(text, "\u0120", " ");
    replaceSubstring(text, "\n", "");
    if (decodeChinese && !text.empty()) {
        text = decodeBase64(text);
    }
    return text;
}

std::string formatTokenIds(const std::vector<int>& tokenIds)
{
    std::ostringstream output;
    for (const int tokenId : tokenIds) {
        output << tokenId << ' ';
    }
    return output.str();
}

void logStreamingUpdate(
    const LocalAgreementUpdate& update,
    const std::vector<VocabEntry>& vocab,
    bool decodeChinese)
{
    LOG(INFO) << "  Committed token IDs: " << formatTokenIds(update.committedTokens);
    LOG(INFO) << "  Committed text: "
              << renderTokens(update.committedTokens, vocab, decodeChinese);
    LOG(INFO) << "  Provisional token IDs: " << formatTokenIds(update.provisionalTokens);
    LOG(INFO) << "  Provisional text: "
              << renderTokens(update.provisionalTokens, vocab, decodeChinese);
}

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
    bool decodeChinese = false;
    int taskCode = 0;
    if (std::strcmp(task, "en") == 0) {
        vocabPath = kEnglishVocabPath;
        taskCode = kEnglishTaskCode;
    } else if (std::strcmp(task, "zh") == 0) {
        vocabPath = kChineseVocabPath;
        taskCode = kChineseTaskCode;
        decodeChinese = true;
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
    std::vector<float> melFilters(kNumMels * kMelFilterSize);
    std::vector<VocabEntry> vocab(kVocabSize);
    AudioBuffer inputAudio = {};

    timer.tik();
    result = readAudio(audioPath, &inputAudio);
    if (result != 0) {
        LOG(ERROR) << "Failed to read audio: result=" << result << ", path=" << audioPath;
        return EXIT_FAILURE;
    }

    if (inputAudio.numChannels == 2) {
        result = convertChannels(&inputAudio);
        if (result != 0) {
            LOG(ERROR) << "Failed to convert audio channels: result=" << result;
            return EXIT_FAILURE;
        }
    }

    if (inputAudio.sampleRate != kSampleRate) {
        result = resampleAudio(&inputAudio, inputAudio.sampleRate, kSampleRate);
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
    if (chunkLength < kUpdateLengthSeconds) {
        LOG(ERROR) << "Model chunk length must be at least " << kUpdateLengthSeconds << " seconds";
        return EXIT_FAILURE;
    }
    LOG(INFO) << "Model chunk length: " << chunkLength << " seconds";

    {
        const int updateFrames = kUpdateLengthSeconds * kSampleRate;
        const int windowFrames = chunkLength * kSampleRate;
        const int contextFrames = kContextLengthSeconds * kSampleRate;

        // The committed end frame represents the furthest point in the audio that has been finalized.
        int committedEndFrame = 0;
        int iteration = 0;
        int firstFrame = 0;
        int endFrame = std::min(updateFrames, inputAudio.numFrames);

        // The LocalAgreement object tracks the agreed prefix across successive transcription hypotheses.
        LocalAgreement agreement;

        while (endFrame > firstFrame) {
            LOG(INFO) << std::fixed << std::setprecision(1) << "Processing audio segment #" << (iteration++) << " ("
                      << firstFrame / static_cast<double>(kSampleRate) << "-"
                      << endFrame / static_cast<double>(kSampleRate) << " seconds)";

            // Prepare the active audio segment for processing, excluding any context frames from the previous segment.
            AudioBuffer activeAudio = {
                std::vector<float>(inputAudio.data.begin() + firstFrame, inputAudio.data.begin() + endFrame),
                endFrame - firstFrame,
                1,
                kSampleRate,
            };

            // Preprocess the active audio segment into Mel spectrogram features
            std::vector<float> audioData(kNumMels * windowFrames / kHopLength, 0.0f);
            preprocessAudio(&activeAudio, melFilters.data(), audioData, chunkLength, enableNeon);
            timer.tik();

            // Run Whisper inference on the preprocessed audio data to generate a transcription hypothesis
            TranscriptionHypothesis hypothesis;
            result = model.transcribe(
                audioData,
                vocab.data(),
                taskCode,
                enableTimestamps,
                hypothesis);
            if (result != 0) {
                LOG(ERROR) << "Whisper inference failed: result=" << result;
                return EXIT_FAILURE;
            }
            timer.tok();
            timer.printTime("Run Whisper inference");

            // Generate an agreement candidate from the transcription hypothesis
            candidate::AgreementCandidate candidate;
            if (enableTimestamps) {
                candidate = candidate::timestampedTextTokens(
                    hypothesis.tokenIds, firstFrame, endFrame, committedEndFrame);
            } else {
                candidate.tokenIds = candidate::textTokens(hypothesis.tokenIds);
            }

            // Remove any tokens from the candidate that have already been committed in previous iterations
            candidate::removeCommittedPrefix(candidate, agreement.committedTokens());

            // Update the local agreement with the new candidate tokens
            const LocalAgreementUpdate update = agreement.update(candidate.tokenIds);
            logStreamingUpdate(update, vocab, decodeChinese);

            // Update the committed end frame based on the new candidate and agreement update.
            // This is used to determine how much audio should be trimmed from the beginning of the input buffer.
            const int previousCommittedEndFrame = committedEndFrame;
            if (enableTimestamps) {
                committedEndFrame = candidate::committedSegmentEndFrame(
                    candidate, update.committedTokens.size(), committedEndFrame);
            }
            if (committedEndFrame > previousCommittedEndFrame) {
                firstFrame = std::max(0, committedEndFrame - contextFrames);
            }

            if (endFrame < inputAudio.numFrames && endFrame - firstFrame < windowFrames) {
                endFrame = std::min({
                    endFrame + updateFrames,
                    firstFrame + windowFrames,
                    inputAudio.numFrames
                });
            } else if (committedEndFrame == previousCommittedEndFrame) {
                break;
            }
        }

        const LocalAgreementUpdate finalUpdate = agreement.finish();
        LOG(INFO) << "Final committed token IDs: "
                  << formatTokenIds(finalUpdate.committedTokens);
        LOG(INFO) << "Final committed text: "
                  << renderTokens(finalUpdate.committedTokens, vocab, decodeChinese);
    }

    return 0;
}
