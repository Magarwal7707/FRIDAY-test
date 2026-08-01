

#Import files
#Wait for starting the voicebot 
#Call speech to text
#call ai to analyze text and give intent
#call required function library from modules diff module for os functions then diff for apps and all 
#get text from module to tell what actually happened wether succesfull or not 
#convert text to speech 
#restart the loop from call speech to text

from speech.speech_to_text.stt_pipeline import SpeechPipeline
from speech.text_to_speech.tts_pipeline import play_audio
import sounddevice as sd
print(sd.query_devices())

pipeline = SpeechPipeline()
try:

    while True:

        text = pipeline.listen()

        print(f"You said: {text}")

        pipeline.stop()

        play_audio(text)

        pipeline = SpeechPipeline()

except KeyboardInterrupt:

    pipeline.stop()