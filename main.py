"""
main.py – JARVIS / FRIDAY AI Desktop Assistant Bootstrapper
===========================================================
Entry point for the application. Sets up DI container and boots the assistant.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from config.settings import Settings
from config.logging_config import configure_logging, get_logger
from core.container import ServiceContainer

# Setup initial bootstrapped logger
logger = get_logger("boot")


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="friday",
        description="JARVIS / FRIDAY – AI Desktop Assistant",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a custom .env configuration file",
    )
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    """
    Bootstrap the application services and transition assistant to IDLE.
    """
    # 1. Print the startup banner
    print("======================================")
    print("JARVIS / FRIDAY\n")
    sys.stdout.flush()

    # Load configuration and configure logging
    settings = Settings.load(env_file=args.config)
    configure_logging(settings)

    # 2. Loading configuration log
    logger.info("Loading configuration…")

    # 3. Initializing logger log
    logger.info("Initializing logger…")

    # 4. Initializing EventBus log
    logger.info("Initializing EventBus…")
    container = ServiceContainer(settings)
    await container.initialise()

    # 5. Creating Assistant log
    logger.info("Creating Assistant…")
    assistant = container.assistant
    assistant.initialize()

    # 6. Start Assistant (transitions to IDLE)
    await assistant.start()

    # Allow async log flush
    await asyncio.sleep(0.05)

    # Print state and graceful exit notice (part of startup interface sequence)
    print(f"\nState: {assistant.state.value}\n")
    print("Application exits gracefully on Ctrl+C.")
    sys.stdout.flush()

    # Sleep forever until KeyboardInterrupt
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        # Graceful stop on cancellation
        await assistant.stop()
        await container.shutdown()


def main() -> None:
    """
    Synchronous entry point.
    """
    args = parse_args()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    main_task = loop.create_task(run(args))
    
    try:
        loop.run_until_complete(main_task)
    except KeyboardInterrupt:
        # Stop main run loop gracefully on Ctrl+C
        main_task.cancel()
        try:
            loop.run_until_complete(main_task)
        except asyncio.CancelledError:
            pass
    finally:
        loop.close()


if __name__ == "__main__":
    main()
