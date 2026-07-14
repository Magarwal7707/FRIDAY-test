"""
This is where I will connect all the speech files to give a connected output
"""
from speech.speech_to_text.recorder import Recorder
from speech.speech_to_text.transcriber import Transcriber


class SpeechPipeline:

    def __init__(self):

        self.recorder = Recorder()

        self.transcriber = Transcriber()

        self.recorder.start()

    def listen(self):

        audio = self.recorder.listen()

        text = self.transcriber.transcribe(audio)

        return text

    def stop(self):

        self.recorder.stop()