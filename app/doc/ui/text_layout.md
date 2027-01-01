# Text layout

Read [Text engine](text_engine.md) first. This guide records the behavior and
ownership shared by shaping, wrapping, vertical flow, painting, and editing.
Implementation-specific algorithms belong in code comments and focused tests.

## Mental model

```text
QTextDocument rich text (Qt UTF-16 positions)
  -> SceneTextLayout fragment metrics
  -> horizontal lines or vertical columns
  -> settled placement
  -> fill, effects, annotations, cursor, selection, and hit testing
  -> TextItemGeometryController bounds and visual mapping
```

Qt remains the editable text model and shaper. The custom layouts place Qt
`QTextLine`s; they do not create a second text representation.

## Core contract

- `FontFormat` supplies item-wide writing mode, alignment, and compatibility
  defaults. `QTextDocument` formats own range-bound typography and
  paragraph-bound line spacing.
- Placement records, ink bounds, and caches are derived. Rebuild them together
  for one settled layout generation and never persist them.
- Fill, effects, annotations, cursor, selection, hit testing, and visual bounds
  must consume the same settled cells and transforms.
- Qt positions are UTF-16 code units. Use the shared UTF-16 and grapheme helpers
  wherever Python strings meet Qt positions; never expose a caret inside a
  surrogate pair or grapheme cluster.
- Effect padding and visible ink overflow belong to source geometry, not the
  persistent logical rectangle.

`TextBlock.text_layout_version` versions item-wide layout semantics. Missing or
version-zero vertical blocks migrate to right alignment, matching their earlier
effective placement. Inline HTML extensions remain versionless and follow the
compatibility rules in [Text engine](text_engine.md).

## Writing modes

### Horizontal

`HorizontalTextDocumentLayout` keeps Qt shaping, glyph runs, cursor behavior,
and word-boundary wrapping. It adds only the geometry Qt does not expose in the
form the editor needs. In particular, overflowing trailing U+0020 spaces stay
in the document but receive derived continuation-row cells so wrapping, box
growth, cursor, selection, and hit testing agree. Other Unicode separators keep
Qt behavior.

Common ligatures work under both bindings; discretionary/contextual ligatures
and oldstyle figures require Qt 6.11. Qt 5 preserves unsupported CSS without
applying it. Font-metric fallbacks and binding differences belong at the
layout/annotation boundary.

### Vertical

`VerticalTextDocumentLayout` normally creates one cell per grapheme and places
columns from right to left. Punctuation orientation and alignment are semantic
classes near the top of `vertical_layout.py`; extend those classes instead of
adding paint-time glyph exceptions.

Standard Roman mode keeps proportional Roman glyphs upright and centered. The
alternate mode rotates them clockwise and uses the Chinese mixed-layout
punctuation path. Compact punctuation shortens eligible punctuation cells
without clipping their ink. Repeated dashes, bars, leaders, and ellipses form
indivisible runs, with character spacing applied after the run.

Tate-chu-yoko (TCY) is an authored horizontal run occupying one vertical cell.
Only its selected range participates in shaping; surrounding whitespace keeps
vertical cells. Multi-character runs shape full-width forms as narrow equivalents
without changing document text or UTF-16 positions. Single-character runs and
unrelated compatibility characters stay unchanged. `TateChuYokoRun` owns index
mapping between the isolated run and source block. Native IME composition remains
authoritative until commit.

TCY ignores authored letter spacing. Standard Roman mode keeps its natural
shaped width; alternate mode shrinks excess width to one em. Visible ink is
centered, and overhang affects paint and interaction bounds without widening
neighboring columns.

Ruby/furigana is attached layout content, not a detached overlay. Group Ruby is
indivisible; mono Ruby may wrap only between base/reading pairs. Each unit uses
the larger of its base and annotation advances, and the shorter run is spaced
within that cell. Horizontal Ruby appears above or below; vertical Ruby remains
upright on the right or left. Ruby and TCY cannot overlap, and automatic Ruby
overhang is not supported.

## Flow and spacing

Koharu blocks (`TextBlock.det_model == 'koharu'`) use measured automatic fitting
when Auto layout is enabled, including Run -> Rendering. Pipeline Font Formatting
controls whether size is fitted or kept at the configured value. Other detectors
retain the image-based automatic layout during translation; render-only runs
preserve their existing wrapping. Explicit current frames take precedence;
new detections use their associated bubble, or the rotated source frame if none
was found. Automatic breaks remain derived Qt placements, preserving paragraphs,
rich-text ranges and the paired translation editor.

Koharu marks confidently backed, unoutlined vertical text with
`TextBlock.plain_text_panel`. The detector refines its strokes separately from
bubble masks. The detector compares the colour between columns with the
paper near the lettering to distinguish soft outlines from a backing.
Only connected strokes can extend the mask past the source rectangle.
Full-page and selection inpainting keep this fringe without enlarging the
editable box. The flag defaults to false in older projects and goes inactive
when an explicit bubble constraint is attached. Auto formatting omits the
default outline, anchors columns at the top right and caps fitting at the
measured source size. Fitting can try a slightly smaller size to keep closing
punctuation with the preceding text. The panel does not participate in
dialogue size sharing. Paragraphs remain ordinary editable text in one item.

`TextBlock.panel_column_pitch` stores the horizontal distance between source
column centres in image pixels. Zero means no reliable measurement. Automatic
vertical fitting uses spare horizontal room to approach this pitch after
selecting the font size and breaks. A narrower frame or a longer translation
can shrink the extra spacing again. Saving retains the fitted spacing in
the paragraph format. Manually varied paragraphs retain their own spacing.

## Outlined vertical text over artwork

Koharu's overlay detector looks for two recurring colours on opposite sides
of lettering edges and verifies that one surrounds the other at a measurable
distance. Only sufficiently supported instances get `TextBlock.overlay_columns`.
These are right-to-left xyxy rectangles in page pixels, including the source
outline. The list defaults to empty. Moving a detected block translates its
columns. An active bubble constraint takes precedence.

Numeric font-size changes preserve the frame and its column slots. Dragging
the font size scales the slots with the frame using `overlay_layout_scale`
(default 1). Resizing or redrawing the frame sets this field to `None` for
free wrapping. Both kinds of resize retain the source coordinates used by
OCR and inpainting.

Automatic vertical layout uses these column envelopes for soft wrapping and
the measured size as a ceiling. It keeps the real paragraph breaks and a
single editable item. Columns can end at different heights, so fitting does
not assume the whole rectangular detection area is free. This constraint
does not perform person segmentation. A translation that cannot fit the
available columns at minimum size retains the usual overflow warning.

The stored stroke mask covers both lettering and outline, including clipped
edge marks. Full-page repair and selection use the same column bounds.
On a dark scene with dense lettering, OCR can try the high-contrast stroke
tracks when ordinary column detection fails. Bubble dialogue and plain
panels bypass this fallback.

[`BubbleShape`](../../ballontranslator/utils/bubble_shape.py) stores a closed cubic
path as normalized `(anchor x/y, incoming handle x/y, outgoing handle x/y)` nodes
and an initial page frame. Tracing approximates the usable body, removing narrow
tails and spikes before preferring four-node rectangles or ellipses. Clipped and
compound bodies use short cubic chains with redundant anchors merged; bounded
fit error preserves significant concavities. Intricate contours retain simplified
corners when a short curve cannot represent them safely. Coverage of each block's
native text segmentation, clipped to its detected text box, is a separate adjustment
after fitting: keep a covering fit unchanged; otherwise tune its anchors and tangent
handles, splitting at most four additional anchors for difficult concavities. Full
retained foreground cells, including disconnected strokes, guide coverage; empty
bounding-box corners do not. Masks remain temporary detector data. The adjustment
never selects another fit.
Detection works on native mask crops, selects the component containing the source
text, and partitions shared bubbles using the original lettering masks. A neck
joining two notches is preferred when it clears the lettering by at least half
the margin of the best cut from a single notch. If no straight cut separates
the texts, native cells go to the nearest lettering in page coordinates.
Coincident source anchors without separate ink receive separate strips.
For shared bubbles the final editable curve is clipped against its neighbors
after fitting and coverage adjustment, before deskewing. Single outlines are unchanged.
Koharu often finds bubbles drawn into each other as one bubble. Where an outline still
separates their paper, text is split by paper region and each block is laid out in its
own region. Where the paper runs together, `bubble_lobes()` finds the neck in the shared
outline: text whose columns sit in both lobes becomes two blocks, and every block is laid
out in its own lobe, even with no other text in the bubble (sound effects switched off).
A column running across the neck keeps the text whole. Overlapping detections of the
same lines become one block first.
Text without a bubble above the detector's confidence threshold keeps its ordinary
text frame, even if several weak proposals overlap it.
`TextBlock.bubble_layout` records whether that path is active for wrapping. Koharu
enables it when a bubble was detected; missing fields use ordinary defaults.
Free text that Koharu scores nearly as high as a sound effect follows the sound-effect
label setting, so with sound effects off it is neither translated nor erased.
Koharu orders blocks panel by panel when `text_panels()` finds panels that barely
overlap and hold every block's centre; otherwise the page-wide order stays.
Resizing scales the local path without retracing. Automatic fitting honors this
switch, including user-created constraints on blocks from other detectors.

The anchor pen on the font panel's second row toggles the constraint. Enabled
blocks show the actual wrapping path instead of rectangular resize handles;
disabling retains the path, and enabling a block without one creates a rectangle.
The curved-arrow grip sits above the block in its own orientation and rotates
with it. Drag it to rotate the text and constraint together. Release commits
the angle to canvas undo. Escape cancels.
[`bubble_control.py`](../../ballontranslator/ui/text_engine/bubble_control.py)
owns anchor selection and editing: drag anchors/handles, Shift to select multiple
anchors or constrain movement, Alt to pull/break handles, double-click the curve
to insert an anchor or an anchor to switch smooth/corner, and Delete to remove
selected anchors (at least three remain). A context menu provides the same point
operations. Arrows nudge selected anchors; Escape cancels the gesture.

Each anchor or tangent drag previews live layout geometry and commits one canvas
undo command with the shape and logical frame. Reframing preserves the untransformed contour
while updating its logical frame. Save, history, selection and tool transitions
cancel unfinished drags. The outline and raster share `bubble_path()`; guides and
handles are excluded from export. Text, font size and document history are not
modified by anchor editing.

[`bubble_layout.py`](../../ballontranslator/ui/text_engine/bubble_layout.py) owns a
bounded raster profile retained by each live layout, reused across font probes and
resizes and replaced when the path changes. Both writing modes take the widest
continuous contour spans and derive a shared alignment axis from them. Vertical
columns follow the saved Top/Center/Bottom/Level-tops setting; whitespace/caret cells move
with the glyphs. Insets reserve three quarters of an ink band with a four-pixel floor; horizontal
flow measures the actual document text for both that band and baseline placement. Balanced line
breaks reuse Qt advances and legal boundaries and preserve mandatory paragraphs;
Ruby, bidi text and unusually long documents retain their native wrapping.
Automatic sizing probes detached Qt items before applying the result; fixed sizes
are laid out directly. Automatic sizing starts from a block's detected source size
and shrinks to fit. A translation that fits there but covers under three quarters of
the rectangle around the detected source lines grows towards that area, by at most
half again (`SPARSE_AREA`, `GROWTH_LIMIT`); without source lines the source size is
the cap. Koharu measures
it from the lettering's columns or lines inside the block's text mask. Bubble dialogue
and free text each take their page median when close to it (0.8–1.25×) or unmeasured.
With automatic sizing, `even_bubble_sizes()` groups fitted Koharu rectangles and
contour-wrapped dialogue by page, writing direction and measured source size
(rounded to 0.1 page pixels). The smallest fitted size caps shared growth. Within
each group, connected bubble outlines share the smallest size of that connected
set, even below the source size. All reductions in that set must pass trial layout.
Independent bubbles and rectangles can still shrink individually. Sound effects,
unmeasured boxes and fixed Pipeline sizes opt out.
This step runs during page layout only. Joined bubbles can still share translation
context even when the detected typography differs.

The format panel and canvas context menu share the common-size action.
It uses the most frequent size among selected nonempty boxes, or the page's same-direction
non-effect text for a single selection. Frequency follows the size field's display
precision (0.1 px). Ties prefer the mode closest to the median, then the smaller.
A unique-size sample falls back to the median. This action preserves relative
span sizes and frame geometry, checking ink before and after a detached reload
and trying smaller sizes if necessary. Rejected probes never enter document history.

Extract size stores the single selected box's maximum span size for the open
project. Apply size uses that number for the current selection. Its context menu
can apply it to all nonempty translations on this page or clear the sample.
Page changes retain the number and project reload clears it. The saved size uses
the manual size field's reflow, including automatic resizing of ordinary frames.
Mixed spans scale proportionally to the requested maximum. The saved and common
size actions each submit all changed items together to `AutoLayoutCommand` and
keep OCR regions independent of the layout frames.

Koharu also records the ink colour, and a halo colour as the stroke for
text over artwork; a later OCR run keeps these unless its module measures colours itself.
Arbitrary mid-word wrapping cannot qualify as a successful
automatic fit. Fitting reports overflow and sizes below 9 page pixels.
The minimum is a readability floor, not a guarantee that every translation
fits. Manual Auto Layout keeps the fitted result on overflow and continues through
the selection. Legacy horizontal blocks write the fitter's output, including its
spacing and punctuation normalization, to both editors. The selection is one canvas
undo command, preserving earlier typing history.
Save/export rebuild the same placements from the saved document.

For paragraph spacing, a caret formats its paragraph, a selection formats
intersected paragraphs, and Enter inherits the block format.

Whitespace remains document content and must consume explicit editable cells.
Horizontal and vertical layouts may represent those cells differently, but
neither may move whitespace into a second text model or drop it from cursor and
hit geometry. Vertical whitespace contributes flow advance, not the ink bounds
used to center the neighboring glyph in its column.

Character spacing is a trailing advance for the affected glyph or joined run.
On a squeezed single-column vertical item, increasing it may grow the logical
height to preserve that column; multi-column items keep normal fixed-area
reflow, and automatic growth never silently shrinks the box.

Line spacing is owned by the destination row or column. The first visual row or
column stays anchored without leading spacing; each later one uses its
paragraph's spacing value and mode. Paragraph boundaries do not restart this
visual leading-edge rule.

## Alignment and resize

The formatting panel shows Left/Center/Right in horizontal mode and
Top/Center/Bottom/Level tops in vertical mode. `FontFormat.vertical_alignment` aligns each
vertical column along its height, including bubble-guided flow. Center centres each
column on its own, so in a round bubble the column tops follow the outline. Level tops
plans like Top, then moves all columns down together until the longest is centred on
the bubble axis (or the frame middle), stopping where any column would leave its slot;
short text sits in the middle, long text at one common top, and bottoms differ.
It defaults to Top when absent in older projects/styles; detection sets Level tops on
new vertical blocks. The two settings are independent and
survive writing-mode changes; Pipeline Font Formatting's alignment override
copies both from the global format.

The existing `FontFormat.alignment` also controls horizontal placement of vertical
columns and their width-growth anchor:

| Alignment | Fixed growth anchor | Added-width movement |
| --- | --- | --- |
| Left | Top-left | Columns stay fixed and grow rightward |
| Center | Top-center | Columns move by half and grow evenly |
| Right | Top-right | Columns move with the right edge and grow leftward |

Horizontal column placement changes every placement and ink-bound record together
without reshaping text or changing document content. A width-only resize may reuse that
translation when the settled content still fits; height, padding, or flow
changes require full layout. The geometry controller preserves the matching
scene-space anchor, so layout and scene movement must not both compensate for
the same resize.

## Painting and interaction

`vertical_line_placement()` is the shared boundary for rotated glyphs, TCY,
emphasis, Glyph Slant, effects, and editing geometry. Ligatures and joined glyphs
may change shaping, but not the logical UTF-16 editing range.

Document backgrounds paint below selection, and glyph ink paints above it.
Foreground and effect layouts must reuse the same settled offsets. Caches tied
to placement must be invalidated with the layout generation and must not retain
records from a replaced document layout.

## Invalidation and verification

The normal path is:

```text
document or format change
  -> rebuild fragment metrics and position maps
  -> settle lines or columns
  -> update draw offsets and ink bounds
  -> publish size and refresh geometry/effects
```

Test relationships rather than exact font-dependent pixels. Cover affected
writing modes, fonts, spacing, annotations, effects, UTF-16 editing, resize, and
mode switches. Start with `tests/test_horizontal_whitespace.py`,
`tests/test_vertical_*.py`, `tests/test_rich_text_annotations.py`, and
`tests/test_ruby_furigana.py`; add focused font/effect suites when those owners change.

Follow the shared [text-engine verification](text_engine.md#invalidation-and-verification)
for binding and visual checks.
