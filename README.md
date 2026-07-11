# JARVIS / FRIDAY

Production-ready architecture blueprint and project scaffold for the AI Desktop Assistant.

## Project Structure
- `core/`: Application lifecycle, DI container, state definitions, event bus.
- `config/`: Configuration schemas, logging interfaces, constants.
- `utils/`: Custom exception hierarchies, validation and helper signatures, decorators.
- `speech/`: Audio IO, recording, text-to-speech, speech-to-text.
- `wakeword/`: Wake word detector loop and custom ONNX model signatures.
- `llm/`: Base LLM, NVIDIA NIM, and mock LLM specifications.
- `planner/`: Intent classification, planner, task routing.
- `skills/`: Extensible skill registry and manager.
- `tests/`: Module test templates.

## Developer Instructions
1. This is a modular monolithic scaffold.
2. All concrete logic must be implemented inside the respective packages.
3. No method implementations are provided.
4. Developers must start from the method signatures and define the implementation details.