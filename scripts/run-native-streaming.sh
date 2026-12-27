#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/common/run-native.sh" whisper-rknn-streaming "$@"
