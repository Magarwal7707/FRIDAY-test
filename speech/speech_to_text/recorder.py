"""
This is where I will use sounddevice and numpy to get the audio input
"""

from collections import deque
import queue
import sounddevice as sd
import numpy as np
import time
from speech.speechconfig import (
    SAMPLE_RATE,
    CHANNELS,
    BLOCK_SIZE,
    INPUT_DEVICE,
    SILENCE_TIMEOUT
)
from speech.speech_to_text.vad import VAD
from utils.cli import CLI

class Recorder:
    def __init__(self):
        self.audio_queue = queue.Queue()
        self.stream = None
        self.vad = VAD()
        self.rolling_buffer = deque(maxlen=8) # decrease maxlen for higher responsiveness but accuracy might decrease
        self.speech_buffer = []
        self.is_recording = False
        self.last_speech_time = None
        self.silence_timeout = SILENCE_TIMEOUT

    def _callback(self, indata, frames, time, status):
        if status:
            print(status)
        self.audio_queue.put(indata.copy())

    def start(self):
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            blocksize=BLOCK_SIZE,
            device=INPUT_DEVICE,
            callback=self._callback,
            dtype="float32"
        )
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

    def listen(self):
        while True:
            chunk = self.audio_queue.get().flatten()
            self.rolling_buffer.append(chunk)
            if len(self.rolling_buffer) < self.rolling_buffer.maxlen:
                continue

            audio = np.concatenate(self.rolling_buffer)
            speech = self.vad.has_speech(audio)

            if speech:
                self.last_speech_time = time.time()
                if not self.is_recording:
                    CLI.print_listening()
                    self.is_recording = True                    
                    self.speech_buffer = list(self.rolling_buffer) # Save the audio that happened BEFORE detection
                else:
                    self.speech_buffer.append(chunk)

            elif self.is_recording:
                self.speech_buffer.append(chunk)
                if time.time() - self.last_speech_time > self.silence_timeout:
                    CLI.print_processing()
                    audio = np.concatenate(self.speech_buffer)
                    self.speech_buffer.clear()
                    self.rolling_buffer.clear()
                    self.is_recording = False
                    return audio