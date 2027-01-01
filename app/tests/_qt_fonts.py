"""Use the same font discovery, aliases and hinting as the offscreen editor."""
from functools import lru_cache
import os
from pathlib import Path
from unittest import SkipTest

from qtpy import QT6
from qtpy.QtGui import QFont, QFontInfo
from qtpy.QtWidgets import QApplication

from ballontranslator.utils import shared

CJK_FONT = 'Noto Sans CJK SC'


@lru_cache(maxsize=1)
def ensure_test_fonts() -> QApplication:
    """Keep a single application and its registered fonts alive in this process."""
    from ballontranslator.launch import initialize_fonts

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    shared.FLAG_QT6 = QT6
    initialize_fonts(
        app, 'zh_CN', headless=True,
        font_registry_path=Path(shared.RESOURCE_DIR) / 'font_registry_overrides.json',
    )
    if CJK_FONT not in shared.FONT_FAMILIES:
        raise RuntimeError(f'Missing test font {CJK_FONT} in {shared.PROGRAM_PATH}/fonts')
    return app


def require_font(*families: str) -> str:
    """Select an installed face for a font-specific check, never a silent substitute."""
    ensure_test_fonts()
    for family in families:
        if QFontInfo(QFont(family)).family() == family:
            return family
    raise SkipTest('None of these fonts is installed: ' + ', '.join(families))
