"""Start ComiShift; paths dropped on the executable go to its chapter list."""
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portable import LOGS, Session


def main() -> int:
    # The launcher also needs the portable paths for its Qt error dialog.
    session = Session()
    os.environ.update(session.env)
    # The first argument is the executable's launch mode; every mode opens the chapter list.
    _mode, *paths = sys.argv[1:] or ["gui"]
    try:
        with session:
            session.env.update(
                BT_PORTABLE_EDITOR="1",
                BT_PORTABLE_TOOLS=str(Path(__file__).resolve().parent),
                BT_PORTABLE_INPUTS=json.dumps(paths, ensure_ascii=False),
            )
            session.editor()
    except Exception as error:
        LOGS.mkdir(exist_ok=True)
        with (LOGS / "launcher.log").open("a", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        from PyQt6.QtWidgets import QApplication, QMessageBox
        app = QApplication([sys.argv[0]])
        QMessageBox.warning(None, "无法打开 ComiShift", str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
