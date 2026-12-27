# Shared deployment and execution for the native Linux runners.

BINARY_NAME="$1"
shift

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ $# -lt 1 || $# -gt 5 || -z "${1:-}" ]]; then
  cat >&2 <<USAGE
Usage: $0 <device-ip> [model-dir] [rknn-decoder] [rknn-encoder] [sample-path]

  device-ip    SSH destination, such as 192.168.1.20 or user@host.
  model-dir    Directory containing the models and text assets (default model/).
  rknn-decoder Decoder model (default <model-dir>/whisper_decoder_base_20s.rknn).
  rknn-encoder Encoder model (default <model-dir>/whisper_encoder_base_20s.rknn).
  sample-path  WAV file to transcribe (default samples/jfk.wav in the repository).

  BUILD_DIR   Local native build directory (default build-native/ in the repository).
  REMOTE_DIR  Deployment directory on the device (default .whisper-rknn in the SSH user's home).
USAGE
  exit 1
fi

DEVICE="$1"
MODEL_DIR="${2:-model}"
RKNN_DECODER="${3:-${MODEL_DIR}/whisper_decoder_base_20s.rknn}"
RKNN_ENCODER="${4:-${MODEL_DIR}/whisper_encoder_base_20s.rknn}"
SAMPLE_PATH="${5:-${ROOT_DIR}/samples/jfk.wav}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-native}"
REMOTE_DIR="${REMOTE_DIR:-.whisper-rknn}"
RKNN_RUNTIME="${ROOT_DIR}/thirdparty/rknpu2/Linux/aarch64/librknnrt.so"

WHISPER_RKNN_BIN="${BUILD_DIR}/bin/${BINARY_NAME}"
if [[ ! -x "${WHISPER_RKNN_BIN}" ]]; then
  WHISPER_RKNN_BIN="${BUILD_DIR}/${BINARY_NAME}"
fi
if [[ ! -x "${WHISPER_RKNN_BIN}" ]]; then
  echo "Error: ${BINARY_NAME} executable not found in '${BUILD_DIR}'." >&2
  echo "Run the Linux build first: ./scripts/build-native.sh docker" >&2
  exit 1
fi

if ! command -v ssh >/dev/null 2>&1; then
  echo "Error: required tool 'ssh' is not installed or not on PATH." >&2
  exit 1
fi

for file in "${RKNN_RUNTIME}" "${MODEL_DIR}/mel_80_filters.txt" "${MODEL_DIR}/vocab_en.txt" \
  "${RKNN_DECODER}" "${RKNN_ENCODER}" "${SAMPLE_PATH}"; do
  if [[ ! -f "${file}" || ! -r "${file}" ]]; then
    echo "Error: required file '${file}' is missing or unreadable." >&2
    exit 1
  fi
done

# SSH passes the command to the remote shell for parsing.
shell_quote() {
  printf "'%s'" "${1//\'/\'\\\'\'}"
}

if [[ "${REMOTE_DIR}" != /* ]]; then
  REMOTE_DIR="./${REMOTE_DIR}"
fi
remote_dir_arg="$(shell_quote "${REMOTE_DIR}")"

upload_file() {
  local src="$1" dst="$2" dst_arg
  dst_arg="$(shell_quote "${dst}")"
  # Replace the deployed file only after the upload finishes.
  ssh -T -- "${DEVICE}" "cd ${remote_dir_arg} && (
    set -e
    tmp=\$(mktemp ${dst_arg}.XXXXXX)
    trap 'rm -f -- \"\$tmp\"' EXIT
    cat > \"\$tmp\"
    chmod ${3:-644} \"\$tmp\"
    mv -fT -- \"\$tmp\" ${dst_arg}
  )" < "${src}"
}

sync_file() {
  local src="$1" dst="$2" local_bytes remote_bytes dst_arg
  local_bytes="$(stat -c%s "${src}" 2>/dev/null || stat -f%z "${src}")"
  dst_arg="$(shell_quote "${dst}")"
  remote_bytes="$(ssh -nT -- "${DEVICE}" \
    "cd ${remote_dir_arg} && if [ -f ${dst_arg} ]; then stat -c%s -- ${dst_arg}; fi")"
  if [[ "${remote_bytes}" == "${local_bytes}" ]]; then
    echo "Up to date (${local_bytes} bytes): ${dst}"
    return
  fi
  echo "Uploading ${dst} (${local_bytes} bytes) ..."
  upload_file "${src}" "${dst}"
}

echo "=== Deploy ${BINARY_NAME} to ${DEVICE} ==="
ssh -nT -- "${DEVICE}" "mkdir -p -- ${remote_dir_arg}/model ${remote_dir_arg}/lib"
upload_file "${WHISPER_RKNN_BIN}" "${BINARY_NAME}" 755
upload_file "${RKNN_RUNTIME}" lib/librknnrt.so
upload_file "${MODEL_DIR}/mel_80_filters.txt" model/mel_80_filters.txt
upload_file "${MODEL_DIR}/vocab_en.txt" model/vocab_en.txt
sync_file "${RKNN_DECODER}" model/decoder.rknn
sync_file "${RKNN_ENCODER}" model/encoder.rknn
sync_file "${SAMPLE_PATH}" sample.wav

echo "=== Start ${BINARY_NAME} on ${DEVICE} ==="
exec ssh -tt -- "${DEVICE}" "cd ${remote_dir_arg} &&
  LD_LIBRARY_PATH=\"\$PWD/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\" \
  exec ./${BINARY_NAME} --enable-timestamps model/encoder.rknn model/decoder.rknn en sample.wav"
