from speech.text_to_speech.speaker import Speaker
from speech.text_to_speech.player import Player


def play_audio(text):
    speaker = Speaker()
    player = Player()

    chunks = speaker.generate(text)

    player.play(chunks)


