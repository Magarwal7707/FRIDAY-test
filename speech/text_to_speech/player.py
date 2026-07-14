import sounddevice as sd

from speech.speechconfig import OUTPUT_DEVICE


class Player:
    def __init__(self):
        self.output_device = OUTPUT_DEVICE
        self.stream = None
        self.is_playing = False

    def play(self, audio_chunks):
        self.is_playing = True
        first_chunk = True
        for chunk in audio_chunks:
            if first_chunk:
                self.stream = sd.OutputStream(
                    samplerate=chunk.sample_rate,
                    channels=chunk.sample_channels,
                    dtype="float32",
                    device=self.output_device,
                )
                self.stream.start()
                first_chunk = False
            self.stream.write(chunk.audio_float_array)
        self.stop()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        self.is_playing = False