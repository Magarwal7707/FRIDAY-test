import main


def test_parse_args_supports_voice_flag() -> None:
    args = main.parse_args(["--voice"])

    assert args.voice is True
