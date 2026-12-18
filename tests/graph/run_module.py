"""Run a production module as ``__main__`` and report which files it loaded.

``run_module.py <module> <report.json>``. Before the module starts, the file
of every Bob-relevant module is written to ``report.json`` so a test can prove
the process ran the sources under review and not a copy baked into the image.
The module itself is untouched: it is run with ``runpy`` exactly like
``python -m <module>``.
"""

import importlib
import json
import os
import runpy
import sys

WATCH = (
    "voice_assistant.chat",
    "voice_assistant.text_chat_service",
    "pib_hermes_config.build_assistant",
    "pib_api_client.voice_assistant_client",
)


def main() -> None:
    module, report = sys.argv[1], sys.argv[2]
    paths = {}
    for name in WATCH:
        try:
            paths[name] = os.path.realpath(importlib.import_module(name).__file__)
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            paths[name] = f"import failed: {type(exc).__name__}"
    with open(report, "w") as fh:
        json.dump(paths, fh)
    sys.argv = [module]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
