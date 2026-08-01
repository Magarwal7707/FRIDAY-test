from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

#transcriber
MODEL_NAME = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 5

#recorder
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1024
INPUT_DEVICE = None 
OUTPUT_DEVICE = None
SILENCE_TIMEOUT = 2

#VAD
VAD_SAMPLE_RATE = 16000

#TTS
TTS_MODEL_PATH = str(BASE_DIR / "text_to_speech" / "models" / "en_US-lessac-medium.onnx")
TTS_DEVICE = "cpu"