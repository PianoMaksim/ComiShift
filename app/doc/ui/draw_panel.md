# Draw panel

Read this before changing drawing tools, canvas gestures, inpaint scheduling,
or drawing save/export behavior. Drawing shares the scene, cursors, and history
routing with the [text engine](text_engine.md); changes must preserve both modes.

## Ownership

| Concern | Owner |
| --- | --- |
| Tool selection, settings, accumulated masks, completion handling | [`DrawingPanel`](../../ballontranslator/ui/drawingpanel.py); its `DrawToolStrip` beside the canvas only shows and selects tools, with 魔棒 as the inpaint tool's wand shape |
| Text/paint mode switch (exactly one on), each mode's view options, the 并排原图 checkbox and the canvas zoom slider; wraps into rows when narrow | [`CanvasModeBar`](../../ballontranslator/ui/mainwindowbars.py), applied by `MainWindow.setPaintMode`/`setTextEditMode`/`setReferenceMode` |
| The page's original beside the canvas, at the canvas's zoom and place; scrolling it moves the canvas | [`ReferencePane`](../../ballontranslator/ui/reference_pane.py) |
| Input, gesture state, cancellation, previews, history routing | [`CustomGV` and `Canvas`](../../ballontranslator/ui/canvas.py) |
| Brush/shape rasterization and drawing composition | [`image_edit.py`](../../ballontranslator/ui/image_edit.py) |
| Reversible drawing and image/mask edits | [`drawing_commands.py`](../../ballontranslator/ui/drawing_commands.py) |
| Inpainter preparation, scheduling, request validity | [`ModuleManager`](../../ballontranslator/ui/module_manager.py) |
| Helper process for local drawing inpaints | [`InpaintHelper`](../../ballontranslator/ui/inpaint_helper.py) (editor side), [`modules/inpaint/helper.py`](../../ballontranslator/modules/inpaint/helper.py) (the process and its message format) |
| Saved tool preferences | [`DrawPanelConfig`](../../ballontranslator/utils/config.py) |
| Page changes and saving | [`MainWindow`](../../ballontranslator/ui/mainwindow.py), [`ProjImgTrans`](../../ballontranslator/utils/proj_imgtrans.py) |

Extend these owners rather than adding parallel gesture, composition, or
scheduling paths.

## State transitions

The selected tool, active gesture, retained mask, and outstanding inpaint request
have different lifetimes. A completed Ctrl-held mask survives mouse release;
an inpaint request can finish after the user changes tools or pages. A selected
tool can also be temporarily disabled while work is pending. Do not infer one
state from another.

A brush mask has two owners in turn. While it is drawn or accumulated with Ctrl
it is the canvas's current stroke, which later gestures continue and which
canvas cleanup (focus change, hiding) discards. On submission the scheduler
keeps a copy of the mask and processes strokes in submission order. The panel
shows the latest brush preview. Starting a later stroke can replace the earlier
preview while the submitted request remains scheduled. When a stroke fails,
only its own still-visible brush preview can become a kept mask for the next
brush stroke. Switching tools, leaving the drawing panel or changing pages
discards the preview.

Review press, move, release, cancellation, and asynchronous completion together.
Small changes to one handler can otherwise affect a later, unrelated action.

| Boundary | Contract to preserve |
| --- | --- |
| Mouse release | Only the initiating button can finish a gesture. A late release must not reuse a retained mask or turn it into an erase operation. An erase gesture must not take in a submitted or kept mask either. |
| Tool or brush-mode change | Clear the old gesture and incompatible pending state without forgetting physically held modifiers. Broad canvas cleanup is not interchangeable with tool cleanup. |
| Modifier release | Ctrl accumulates inpaint masks as well as constraining Shift segments. Releasing it during an active stroke must wait for mouse release before submission. It submits only a mask still being accumulated, never one already submitted or kept: Ctrl is also half of the save and undo shortcuts. |
| Escape, history changes, mode exit, hide/deactivation, page replacement | Cancel applicable gestures and invalidate their anchors so later input cannot commit stale work. Application shortcuts and scene handlers must agree on cancellation. |
| Inpaint completion or failure | Restore input only for the tool that is still selected and visible. A temporary busy state must preserve a valid line anchor. A late completion must leave the newer gesture intact. Failure notices may describe a retained mask only if it belongs to the failed request. |
| Leaving the view | Hide guides, and keep modifier-key events from recreating them outside the canvas. |

Keep brush, shape-fill, and text-creation gestures independent. Paint and eraser
anchors must not connect to each other, and magic wand must remain outside the
brush-segment path. Coordinate conversion must agree between mouse events,
keyboard-driven previews, and committed pixels at every zoom level.

## Asynchronous work

The drawing panel uses `pcfg.drawpanel.inpainter`, independently of the
pipeline's `pcfg.module.inpainter`. Both use the selected module's parameters.
On submission the scheduler captures the selected inpainter, source pixels and
mask. A LaMa request also captures its parameters and both time limits. Before
starting, retrying or applying work, compare both the source pixels and the
saved project mask inside the requested rectangle. Undo can change only the
mask on a flat background. Edits outside this region leave the request valid.

Tool/page changes and late worker results must be safe in either order. Discard
obsolete results without terminating native inference. Preparation completion
is not necessarily thread completion; preserve the continuation path that waits
for the worker to become available. The reverse order happens too: the load
run's queued `QThread.finished` can arrive after the stroke has started on the
same thread, so that handler ends the stroke's timeout and busy state only once
the stroke's own job has left the worker (`InpaintThread.job_returned`).

A drawing inpaint that never returns, in inference or while its model loads
behind the modal prepare dialog, is given up on a timer and its worker is
replaced; the old worker stays referenced until it returns. Nothing may then
wait on the whole GPU, which would wait for that worker too: CUDA cache release
is skipped while `ABANDONED_GPU_WORK` is set, model unloads asked for during a
drawing inpaint run once the worker returns, and the editor exits without
interpreter cleanup. A worker that does return has its model dropped at once,
but the cache is handed back only while no other job uses the GPU, otherwise at
the next unload. The timeout log records the worker's step and every thread's
stack. While a worker given up during its model load has not returned,
`_prepare_modules_then` refuses every request that still needs a model load and
emits `model_load_blocked`: model loading is serialized by one lock, so another
load could wait behind the stuck one inside the modal prepare dialog.

The bundled LaMa Large (`lama_large_512px`) is the sole member of
`ISOLATED_CANVAS_INPAINTERS`. Its drawing requests run in one helper process
that keeps the model loaded between strokes, so a request that never returns
can be ended with its process. The scheduler still owns the request: the same
freeze, the same source validation before applying, one request at a time. When
the helper gives no result within the load limit (until it reports the
`inpainting` step) or the inference limit, it is killed, and only after the
system has confirmed that it is gone is the stroke sent once more to a new
process, and only if the request is still current and its source still matches.
Otherwise, or when the second run ends the same way, the stroke fails. Its
request key reaches the panel before the notice is shown so the notice can
describe that stroke's retained mask accurately. A crash can trigger a retry.
A regular error from an abandoned page is logged quietly. In portable mode,
preparation checks installed files and dependencies and reports what to
restore if anything is missing. The helper loads LaMa for the drawing request.
Page runs, box OCR and translation, page comparison, explicit model preparation
and the chapter queue wait for confirmed helper exit before using the GPU.
This releases the resident LaMa model on an 8 GB card. The next drawing inpaint
loads it again. Changing the selected model alone does not start preparation.
The portable queue blocks editor-side model preparation while it is active.
A page switch cancels a pending page action. An unconfirmed exit blocks new
GPU work, while text editing, saving and closing remain available. The
built-in OpenCV inpainter (`opencv-tela`) uses the editor worker thread.

Preview work has a separate lifetime from inference. Invalidate obsolete previews
when their inputs change, avoid copying entire pages on every pointer movement,
and keep workers independent of widget lifetime.

## History and persistence

Pen and shape edits belong to the drawing layer; inpaint and restoration belong
to the page image and mask. Apply a completed inpaint to the drawing undo stack
even if the user switched to text mode. Its request key owns only that gesture's
preview and cleanup. A late success or failure must leave newer input intact.
Shape fill must not acquire an inpainting dependency.

Display and saving consume the same drawing composite. Changes must invalidate
it even when an existing image is edited in place. Guides must be excluded from
export, but hiding a guide does not cancel a gesture or remove its live pixels.
An inpaint mask stroke on the canvas (being drawn, waiting for its result, or
kept after a failure) and the rectangle tool's mask preview are excluded as
well; pen strokes are page content.

Review opacity must not alter saved pixels; intrinsic stroke/fill alpha must
survive saving. Bordered shape previews use the same page-clipped rasterizer as
committed shapes, composing fill and border before review opacity is applied.
Preview and drawing-layer display use smooth raster sampling at canvas zoom;
preview crops include a transparent sampling margin within the page. Saved
pixels remain at page resolution.
Check both the saved inpainted image and final result, and restore
temporary render state even when export fails. Persist tool preferences, not
anchors, pressed buttons, or previews.

## Verification

Follow [verification instructions](../../../docs/BUILD.md#verification). Exercise real
input sequences, including both release orders for overlapping mouse buttons,
held modifiers across tool changes, cancellation during a stroke, and late
inpaint completion after page/history changes. Include save/reload and export
failure paths when changing drawing pixels or render state.

| Area | Tests |
| --- | --- |
| Brush and shape gestures | `tests/test_brush_lines.py`, `tests/test_shape_fill.py` |
| Stroke cleanup and cursor handoff | `tests/test_canvas_stroke_lifecycle.py`, `tests/test_canvas_cursor_lifecycle.py` |
| Inpaint scheduling, drawing model selection, and GPU cache release | `tests/test_canvas_inpaint_lifecycle.py`, `tests/test_drawing_inpainter.py`, `tests/test_gpu_cache_release.py` |
| Helper process: retry, request validity, exit confirmation | `tests/test_inpaint_helper.py` (a stand-in program speaks the real message format) |
| Wand selection and preview lifetime | `tests/test_inpaint_magic_wand.py`, `tests/test_magic_wand_canvas.py` |
| Configuration and save/export | `tests/test_drawpanel_config.py`, `tests/test_editing_layer_opacity.py` |
| Mode switch and tool strip | `tests/test_canvas_mode_bar.py` |

Shared scene-event changes also need coverage for path ordering, text alpha-mask
editing, and text-transform undo. Verify binding-sensitive behavior under both
PyQt5 and PyQt6; report any native behavior that offscreen tests cannot establish.
