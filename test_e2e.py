import asyncio
from config.settings import Settings
from core.container import ServiceContainer


async def main() -> None:
    s = Settings.load()
    c = ServiceContainer(s)
    await c.initialise()
    a = c.assistant
    a.initialize()
    await a.start()

    # 1) TTS-only: synthesise a greeting
    print("=== TTS test ===")
    tts = c.tts
    wav = await tts.synthesise_to_bytes_async("Hello, I am Friday, your assistant.")
    print("audio bytes:", len(wav))

    # 2) STT: transcribe that WAV back via the ASR endpoint
    print("\n=== STT test ===")
    stt = c.stt
    text = await stt.transcribe_async(wav)
    print("transcribed:", text)

    # 3) Orchestrator: feed text → get reply
    print("\n=== Orchestrator test ===")
    reply = await a.handle_text_input("Tell me a short joke about robots.")
    print("reply:", reply)

    await c.shutdown()


asyncio.run(main())
