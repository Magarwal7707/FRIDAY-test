import asyncio
from config.settings import Settings
from core.container import ServiceContainer


async def go() -> None:
    s = Settings.load()
    c = ServiceContainer(s)
    await c.initialise()
    a = c.assistant
    a.initialize()
    await a.start()
    try:
        r = await a.handle_text_input("hello, what is 2 plus 2?")
        print("REPLY:", repr(r))
    except Exception as exc:
        print("ORCHESTRATOR ERROR:", type(exc).__name__, exc)
    finally:
        await c.shutdown()


asyncio.run(go())
