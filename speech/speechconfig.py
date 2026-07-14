
#transcriber
MODEL_NAME = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 5

#recorder
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1024
INPUT_DEVICE = 5 
OUTPUT_DEVICE = 7
SILENCE_TIMEOUT = 2

#VAD
VAD_SAMPLE_RATE = 16000

#TTS
TTS_MODEL_PATH = "speech/text_to_speech/models/en_US-lessac-medium.onnx"
TTS_DEVICE = "cpu"