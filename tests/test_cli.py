from gram_stain_ai.cli import build_parser


def test_cli_has_public_commands() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    for command in ["tile", "extract-features", "train", "predict", "heatmap"]:
        assert command in help_text
