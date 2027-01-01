import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QPointF, QRectF, QEvent, QCoreApplication
from qtpy.QtGui import QFont, QFontMetricsF, QRawFont, QTransform

from tests._qt_fonts import CJK_FONT, ensure_test_fonts, require_font

from ballontranslator.ui.text_engine import layout
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine.rendering.glyph import glyph_geometry
from ballontranslator.utils.textblock import TextBlock


def reference_font(family: str, points: float) -> QFont:
    # Starting from the application font preserves its hinting when measuring
    # the independent Qt reference. QFont(family) uses the platform defaults.
    font = QFont()
    font.setFamily(family)
    font.setPointSizeF(points)
    return font


class FontMetricsFallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = ensure_test_fonts()

    def tearDown(self) -> None:
        layout.clear_font_metrics_cache()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_supported_reference_keeps_tight_ink(self) -> None:
        font = reference_font(CJK_FONT, 30)
        self.assertTrue(all(QRawFont.fromFont(font).supportsCharacter(ord(c)) for c in '木fg'))
        metrics = QFontMetricsF(font)
        for text in ('fg', '木fg'):
            with self.subTest(text=text):
                tight, bounds = layout.get_punc_rect(text, font.family(), 30, font.weight(), False)
                self.assertEqual(tight, metrics.tightBoundingRect(text))
                self.assertEqual(bounds, metrics.boundingRect(text))

    def test_valid_substitute_glyph_metrics_keep_vertical_spacing(self) -> None:
        for candidates in (('Arial', 'DejaVu Sans'), ('Times New Roman', 'Liberation Serif'),
                           ('Consolas', 'Noto Sans')):
            with self.subTest(candidates=candidates):
                family = require_font(*candidates)
                font = reference_font(family, 30)
                metrics = QFontMetricsF(font)
                self.assertFalse(QRawFont.fromFont(font).supportsCharacter(ord('木')))
                expected = metrics.tightBoundingRect('木')
                self.assertFalse(expected.isEmpty())
                actual, _ = layout.get_punc_rect('木', family, 30, font.weight(), False)
                self.assertEqual(actual, expected)
                item = TextBlkItem(TextBlock(
                    xyxy=[0, 0, 200, 500], _bounding_rect=[0, 0, 200, 500],
                    translation='木木', text_layout_version=1,
                    fontformat={'font_family': family, 'font_size': 40,
                                'vertical': True, 'letter_spacing': 1},
                ), 0)
                try:
                    lines = item.document().firstBlock().layout()
                    self.assertAlmostEqual(
                        lines.lineAt(1).y() - lines.lineAt(0).y(), expected.height(),
                    )
                finally:
                    item.deleteLater()

    def test_empty_ink_uses_bounds_then_line_metrics(self) -> None:
        metrics = Mock()
        metrics.tightBoundingRect.return_value = QRectF()
        metrics.ascent.return_value = 24.0
        metrics.descent.return_value = 6.0
        metrics.horizontalAdvance.return_value = 18.0
        raw_font = Mock()
        raw_font.isValid.return_value = True
        raw_font.supportsCharacter.return_value = True
        for bounds, expected in (
            (QRectF(1, -20, 18, 25), QRectF(1, -20, 18, 25)),
            (QRectF(), QRectF(0, -24, 18, 30)),
        ):
            with self.subTest(bounds=bounds), patch.object(
                layout, 'QFontMetricsF', return_value=metrics,
            ), patch.object(layout.QRawFont, 'fromFont', return_value=raw_font):
                layout.clear_font_metrics_cache()
                metrics.boundingRect.return_value = bounds
                tight, _ = layout.get_punc_rect('木fg', 'Sans Serif', 30, QFont.Weight.Normal, False)
                self.assertEqual(tight, expected)

    def test_missing_reference_glyphs_do_not_clip_horizontal_text(self) -> None:
        # An open symbol font exercises valid fallback ink from another face;
        # no proprietary legacy Korean font or synthetic font dependency.
        family = require_font('Noto Sans Symbols 2', 'Noto Sans Symbols2')
        font = reference_font(family, 97.5)
        raw = QRawFont.fromFont(font)
        self.assertTrue(raw.isValid())
        self.assertIn('Symbols', raw.familyName())
        self.assertFalse(any(raw.supportsCharacter(ord(c)) for c in '木fg'))
        self.assertTrue(raw.supportsCharacter(ord('☝')))
        metrics = QFontMetricsF(font)
        tight, bounds = layout.get_punc_rect('木fg', font.family(), 97.5, font.weight(), False)
        self.assertEqual(tight.top(), -metrics.ascent())
        self.assertEqual(tight.height(), metrics.ascent() + metrics.descent())
        self.assertEqual(bounds, metrics.boundingRect('木fg'))
        for alignment in (0, 1, 2):
            with self.subTest(alignment=alignment):
                item = TextBlkItem(TextBlock(
                    xyxy=[0, 0, 500, 800], _bounding_rect=[0, 0, 500, 800],
                    translation='☝\ufe0e\n☝\ufe0e',
                    fontformat={'font_family': font.family(), 'font_size': 130,
                                'alignment': alignment},
                ), 0)
                try:
                    saved = item.toHtml(), item.document().availableUndoSteps()
                    for _ in range(2):
                        item.refresh_font_metrics()
                        block = item.document().firstBlock()
                        while block.isValid():
                            line = block.layout().lineAt(0)
                            ink = glyph_geometry(
                                line, line.textStart(), line.textLength(),
                                QPointF(), QTransform(), 0.0,
                            ).bounds
                            self.assertFalse(ink.isEmpty())
                            self.assertGreaterEqual(ink.top(), 0)
                            block = block.next()
                    self.assertEqual((item.toHtml(), item.document().availableUndoSteps()), saved)
                finally:
                    item.deleteLater()


if __name__ == '__main__':
    unittest.main()
