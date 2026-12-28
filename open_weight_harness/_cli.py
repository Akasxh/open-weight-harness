"""Keep the Pythia backend optional for a core install."""

import sys


def pythia():
    try:
        from wsp.__main__ import main
    except ModuleNotFoundError as exc:
        if exc.name not in {"tokenizers", "huggingface_hub", "huggingface_hub.constants"}:
            raise
        print(
            "The Pythia adapter requires the sdk extra. From the source directory "
            "run uv pip install '.[sdk]' in your Python 3.12 environment.",
            file=sys.stderr,
        )
        return 2
    return main()
