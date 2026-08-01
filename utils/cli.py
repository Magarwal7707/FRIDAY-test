import sys

class CLI:
    @staticmethod
    def print_startup():
        print("\n====================================================")
        print("            🤖 JARVIS / FRIDAY")
        print("====================================================\n")
        print("Welcome back!\n")
        print("Voice Assistant is ready.\n")
        print("────────────────────────────────────────────\n")
        print("🎤 Say something...")
        print("(Press Ctrl+C anytime to exit.)\n")
        print("────────────────────────────────────────────\n")
        sys.stdout.flush()

    @staticmethod
    def print_listening():
        print("🎙️ Listening...\n")
        sys.stdout.flush()

    @staticmethod
    def print_processing():
        print("📝 Processing...\n")
        sys.stdout.flush()

    @staticmethod
    def print_user_input(text: str):
        print("You:")
        print(f"> {text}\n")
        sys.stdout.flush()

    @staticmethod
    def print_jarvis_response(text: str):
        print("JARVIS:")
        print(f"> {text}\n")
        print("────────────────────────────────────────────\n")
        print("🎤 Ready for next command...\n")
        sys.stdout.flush()

    @staticmethod
    def print_shutdown():
        print("\n────────────────────────────────────────────\n")
        print("👋 Shutting down...\n")
        print("Thanks for using JARVIS.")
        print("Have a great day!\n")
        sys.stdout.flush()
