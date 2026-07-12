

#Import files
#Wait for starting the voicebot 
#Call speech to text
#call ai to analyze text and give intent
#call required function library from modules diff module for os functions then diff for apps and all 
#get text from module to tell what actually happened wether succesfull or not 
#convert text to speech 
#restart the loop from call speech to text

from speech_to_text.pipeline import SpeechPipeline

pipeline = SpeechPipeline()

try:

    while True:

        text = pipeline.listen()

        print(f"You said: {text}")

except KeyboardInterrupt:

    pipeline.stop()