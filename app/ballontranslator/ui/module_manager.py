import sys
import threading
import time
import traceback
from collections import deque
from copy import copy, deepcopy
from functools import partial
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union
import os
import os.path as osp

import numpy as np
from packaging.requirements import Requirement
from qtpy.QtCore import QThread, Signal, QObject, QLocale, QTimer, Qt
from qtpy.QtWidgets import QFileDialog, QMessageBox, QCheckBox

from .funcmaps import get_maskseg_method
from .selected_run import SelectionRun
from .packageinstall_thread import PackageInstallThread
from .package_manager import create_package_manager
from .torch_install_dialog import confirm_torch_install_device
from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.portable_models import is_portable
from ballontranslator.utils.registry import LazyModuleError, Registry
from ballontranslator.utils.imgproc_utils import get_block_mask
from ballontranslator.utils.io_utils import text_is_empty
from ballontranslator.modules.translators import MissingTranslatorParams
from ballontranslator.modules.exceptions import (
    LLMRequestStopped,
    LLMUserActionRequiredError,
    ModuleRunError,
    PageTranslationError,
)
from ballontranslator.modules.base import ABANDONED_GPU_WORK, BaseModule, soft_empty_cache
from ballontranslator.modules import INPAINTERS, TRANSLATORS, TEXTDETECTORS, OCR, \
    GET_VALID_TRANSLATORS, GET_VALID_TEXTDETECTORS, GET_VALID_INPAINTERS, GET_VALID_OCR, \
    BaseTranslator, InpainterBase, TextDetectorBase, OCRBase, merge_config_module_params
import ballontranslator.modules as modules
modules.translators.SYSTEM_LANG = QLocale.system().name()
from ballontranslator.utils.textblock import TextBlock, sort_regions
from ballontranslator.utils.original_text import mark_originals, original_area, withhold_ink
from ballontranslator.utils.erase_mask import has_unclaimed_ink, pack_mask, page_masks, unpack_mask, union_masks
from ballontranslator.modules.translators.base import translate_page_blocks
from ballontranslator.utils import shared
from ballontranslator.utils.message import create_error_dialog, create_info_dialog
from ballontranslator.utils.download_util import DownloadCancelled, sizeof_fmt
from ballontranslator.modules.inpaint.base import repair_block, repair_recorded_strokes, repair_window, stroke_mask_region
from ballontranslator.modules.prepare_local_files import (
    MissingDependency, ensure_module_files, module_files_present,
)
from ballontranslator.utils.py_package_manager import (
    MissingModuleRequirements,
    collect_missing_module_requirements,
)
from .custom_widget import ImgtransProgressMessageBox, ParamComboBox, ProgressMessageBox
from .inpaint_helper import InpaintHelper
from .configpanel import ConfigPanel
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.config import pcfg, RunStatus, save_config
from ballontranslator.utils.global_callbacks import register_global_callback

if TYPE_CHECKING:
    from .selected_overlap import PartialRepair

cfg_module = pcfg.module

def _create_page_error_dialog(
    exception: Exception,
    error_msg: str,
    exception_type: str,
    page_key: Optional[str] = None,
    page_label: str = 'Page',
) -> None:

    if page_key:
        error_msg = f'{error_msg}\n{page_label}: {page_key}'

    create_error_dialog(
        exception,
        error_msg,
        exception_type,
    )


def _show_llm_user_action_required_dialog(
    error: LLMUserActionRequiredError,
    error_msg: str,
    exception_type: str,
    page_key: Optional[str] = None,
    page_label: str = 'Page',
) -> None:
    """Report a local model failure with its page and profile context."""
    profile_id = str(getattr(error, 'profile_id', '') or '')
    _create_page_error_dialog(
        error,
        error_msg,
        f'{exception_type}:{type(error).__name__}:{profile_id}',
        page_key,
        page_label,
    )


def _record_page_failure(project: ProjImgTrans, page_key: str, error: PageTranslationError) -> bool:
    """The normal queue callback saves this note with the translation bit still unset."""
    if not (shared.HEADLESS and os.environ.get('BT_STAGE_PAGES')):
        return False
    project.record_translation_failure(page_key, error.box, error.reason)
    LOGGER.warning('翻译未完成，保留本页并继续下一页。%s · %s', page_key, error)
    return True


def _mark_translation_finished(
    project: ProjImgTrans,
    page_key: str,
    translator: BaseTranslator,
) -> None:
    """Mark completion, then let the owning translator commit page context."""
    project.mark_translation_finished(page_key, translator.lang_target)
    translator.on_page_translation_finished(project, page_key)


class ModuleThread(QThread):
    """Worker thread that prepares and swaps one lazily selected module.

    Dependency checks, file preparation, imports, and model loading happen here
    so the active module remains usable if preparation is cancelled.

    Example:
        >>> thread = ModuleThread('ocr', registry)  # doctest: +SKIP
        >>> thread.requestCancelModuleInit()  # doctest: +SKIP
        >>> thread.cancel_event.is_set()  # doctest: +SKIP
        True
    """

    finish_set_module = Signal()
    module_prepare_progress = Signal(dict)
    _failed_set_module_msg = 'Failed to set module.'
    module_thread_stopped = Signal()

    def __init__(self, module_key: str, MODULE_REGISTER: Registry, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.job = None
        self.module: Union[TextDetectorBase, BaseTranslator, InpainterBase, OCRBase] = None
        self.module_register = MODULE_REGISTER
        self.module_key = module_key

        self.pipeline_pagekey_queue = []
        self.finished_counter = 0
        self.num_process_pages = 0
        self.imgtrans_proj: ProjImgTrans = None
        self.pipeline_stop_event = None
        # Shared with download helpers so Stop can cancel preparation cooperatively.
        self.cancel_event = threading.Event()
        self.last_set_success = False
        self.last_set_module_name = ''
        self.last_error = None
        self.last_missing_requirements = []

    def _emit_prepare_progress(self, payload: dict):
        payload = dict(payload)
        payload.setdefault('module_key', self.module_key)
        payload.setdefault('module', self.last_set_module_name)
        self.module_prepare_progress.emit(payload)

    def _ensure_module_files(self, module_name: str) -> None:
        spec = self.module_register.get_spec(module_name)
        if spec is None:
            raise KeyError(f'Unknown {self.module_key} module: {module_name}')
        self._emit_prepare_progress({'event': 'checking_dependencies', 'message': self.tr('Checking dependencies')})
        if not ensure_module_files(spec, progress_callback=self._emit_prepare_progress, cancel_event=self.cancel_event):
            raise RuntimeError(f'Failed to prepare files for {self.module_key} module: {module_name}')
        if self.cancel_event.is_set():
            raise DownloadCancelled('Module preparation cancelled by user.')

    def _prepare_module_class(self, module_name: str) -> type[BaseModule]:
        # Resolving the class is the first real import.
        self._ensure_module_files(module_name)
        self._emit_prepare_progress({'event': 'importing', 'message': self.tr('Importing module')})
        module_class = self.module_register.resolve_module(module_name)
        if module_class is None:
            raise KeyError(f'Failed to resolve {self.module_key} module: {module_name}')
        return module_class

    def _discard_module_instance(self, module, empty_cache: bool = True):
        if module is None:
            return
        try:
            module.unload_model(empty_cache=empty_cache)
        except Exception as e:
            LOGGER.warning(f'Failed to unload {self.module_key} module after failed preparation: {e}')

    def _set_module(self, module_name: str, *, files_only: bool = False) -> None:
        old_module = self.module
        new_module = None
        self.last_set_module_name = module_name
        self.last_set_success = False
        self.last_error = None
        self.last_missing_requirements = []
        self.cancel_event.clear()
        try:
            if files_only:
                self._ensure_module_files(module_name)
                # A page run or Settings may already have loaded LaMa here.
                # Release it on this worker before the helper acquires its copy.
                if old_module is not None and old_module.name in ISOLATED_CANVAS_INPAINTERS:
                    self._emit_prepare_progress({'event': 'releasing_model', 'message': self.tr('Unloading model')})
                    old_module.unload_model(empty_cache=True)
                    self.module = None
                self.last_set_success = True
                return
            same_module = old_module is not None and old_module.name == module_name
            if same_module and old_module.all_model_loaded():
                self.last_set_success = True
                return
            module: Union[TextDetectorBase, BaseTranslator, InpainterBase, OCRBase] = self._prepare_module_class(module_name)
            if same_module:
                new_module = old_module
                old_module = None
            else:
                params = cfg_module.get_params(self.module_key).get(module_name)
                self._emit_prepare_progress({'event': 'instantiating', 'message': self.tr('Creating module')})
                if params is not None:
                    new_module = module(**params)
                else:
                    new_module = module()
            if self.cancel_event.is_set():
                raise DownloadCancelled('Module preparation cancelled by user.')
            self._emit_prepare_progress({'event': 'loading_model', 'message': self.tr('Loading model')})
            new_module.load_model()
            if self.cancel_event.is_set():
                raise DownloadCancelled('Module preparation cancelled by user.')
            if old_module is not None:
                old_module.unload_model(empty_cache=True)
                old_module = None
            self.module = new_module
            new_module = None
            self.last_set_success = True
        except DownloadCancelled as e:
            self.last_error = e
            LOGGER.info(f'Cancelled preparing {self.module_key} module {module_name}.')
        except MissingDependency as e:
            self.last_error = e
            self.last_missing_requirements = e.requirements
        except Exception as e:
            missing = self._missing_requirements_from_exception(module_name, e)
            if missing:
                self.last_error = e
                self.last_missing_requirements = missing
            else:
                self.last_error = e
        finally:
            # A failed module switch clears the selection. Preparing files for
            # another process never takes ownership of the editor's existing model.
            if not self.last_set_success and not files_only:
                self.module = None
                self._discard_module_instance(new_module)
                self._discard_module_instance(old_module)
            self.finish_set_module.emit()

    def _missing_requirements_from_exception(self, module_name: str, exception: Exception) -> List[str]:
        spec = self.module_register.get_spec(module_name)
        dependencies = spec.dependencies if spec is not None and spec.dependencies else []
        if not dependencies:
            return []

        import_name = None
        probe = exception
        while probe is not None:
            if isinstance(probe, ModuleNotFoundError):
                import_name = probe.name or import_name
                if import_name:
                    break
            if isinstance(probe, LazyModuleError) and isinstance(probe.__cause__, ModuleNotFoundError):
                import_name = probe.__cause__.name or import_name
                if import_name:
                    break
            probe = probe.__cause__ or probe.__context__

        if not import_name:
            return []
        requirement = create_package_manager().requirement_for_import_name(import_name, dependencies)
        return [requirement] if requirement is not None else []

    def installMissingPackagesAndSetModule(
        self,
        module_name: str,
        requirements: List[str],
        torch_device: str = None,
        torch_cuda_version: str = None,
    ):
        self.job = lambda: self._install_missing_then_set(
            module_name,
            requirements,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )
        self.start()

    def _install_missing_then_set(
        self,
        module_name: str,
        requirements: List[str],
        torch_device: str = None,
        torch_cuda_version: str = None,
    ):
        self.last_set_module_name = module_name
        self.last_set_success = False
        self.last_error = None
        self.last_missing_requirements = []
        self.cancel_event.clear()
        self._emit_prepare_progress({'event': 'installing_packages', 'message': self.tr('Installing packages')})
        result = create_package_manager().install(
            requirements,
            progress_callback=self._emit_prepare_progress,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )
        if not result.ok:
            self.last_error = RuntimeError(
                f'Failed to install package(s): {", ".join(requirements)}\n'
                f'Command: {result.command_text}\n'
                f'Exit code: {result.returncode}\n'
                f'{result.stderr or result.stdout or result.error}'
            )
            self.finish_set_module.emit()
            return
        self._set_module(module_name)

    def pipeline_finished(self):
        if self.imgtrans_proj is None:
            return True
        elif self.finished_counter >= self.num_process_pages:
            return True
        return False

    def initImgtransPipeline(self, proj: ProjImgTrans, stop_event: threading.Event = None):
        if self.isRunning():
            self.terminate()
        self.imgtrans_proj = proj
        self.finished_counter = 0
        self.pipeline_pagekey_queue.clear()
        self.pipeline_stop_event = stop_event

    def requestCancelModuleInit(self):
        self.cancel_event.set()

    def run(self):
        try:
            if self.job is not None:
                self.job()
        except LLMUserActionRequiredError as e:
            _show_llm_user_action_required_dialog(
                e,
                self.tr('Module task failed.'),
                f'ModuleThreadFailed:{self.module_key}',
            )
            if self.pipeline_stop_event is not None:
                self.pipeline_stop_event.set()
        except LLMRequestStopped:
            LOGGER.info(f'{self.module_key} task stopped by user.')
        except Exception as e:
            create_error_dialog(e, self.tr('Module task failed.'), f'ModuleThreadFailed:{self.module_key}')
        finally:
            self.job = None


class InpaintThread(ModuleThread):

    finish_inpaint = Signal(dict)
    inpainting = False
    inpaint_failed = Signal(object)
    # Where the drawing inpaint is, and on which Python thread, for the timeout report.
    step = 'not started'
    worker_ident: Optional[int] = None
    job_returned: Optional[threading.Event] = None
    # Given up while its model was still loading; see ModuleManager._model_load_stuck.
    load_given_up = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__('inpainter', INPAINTERS, *args, **kwargs)

    @property
    def inpainter(self) -> InpainterBase:
        return self.module

    helper_files_only = False

    def setInpainter(self, inpainter: str, *, files_only: bool = False) -> None:
        self.helper_files_only = files_only
        self.job = lambda : self._set_module(inpainter)
        self.start()

    def _set_module(self, module_name: str) -> None:
        self.worker_ident = threading.get_ident()
        self.step = 'preparing'
        super()._set_module(module_name, files_only=self.helper_files_only)

    def _emit_prepare_progress(self, payload: dict) -> None:
        self.step = f"preparing: {payload.get('event', '')}"
        super()._emit_prepare_progress(payload)

    def inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect=None, *, use_mask: bool = True) -> None:
        # A canvas request must not inherit a stopped pipeline's event.
        self.pipeline_stop_event = threading.Event()
        # QThread.finished is queued and names no job: this tells whether the
        # job started here has left the worker when such a notification arrives.
        self.job_returned = returned = threading.Event()

        def job() -> None:
            try:
                self._inpaint(img, mask, img_key, inpaint_rect, use_mask=use_mask)
            finally:
                returned.set()

        self.job = job
        self.start()
    
    def _inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect=None, *, use_mask: bool = True) -> None:
        inpaint_dict = {}
        self.inpainting = True
        self.worker_ident = threading.get_ident()
        self.step = 'starting'
        module_name = getattr(self.inpainter, 'name', type(self.inpainter).__name__)
        context = (
            f'inpainter={module_name!r}, '
            f'rectangle={inpaint_rect}, use_mask={use_mask}'
        )
        LOGGER.info('Draw inpaint started: %s', context)
        started = time.monotonic()
        outcome = 'failed'
        try:
            if hasattr(self.inpainter, 'set_stop_event'):
                self.inpainter.set_stop_event(self.pipeline_stop_event)
            if not use_mask:
                # Alpha preservation and undo metadata share the actual edited area.
                mask = np.full_like(mask, 255)
            # inpaint() loads the model first if it has to; the stack in a timeout report
            # tells that load (or a wait for the shared model-loading lock) from inference.
            self.step = 'inpainting'
            inpainted = self.inpainter.inpaint(img, mask)
            self.step = 'delivering result'
            inpaint_dict = {
                'inpainted': inpainted,
                'img': img,
                'mask': mask,
                'img_key': img_key,
                'inpaint_rect': inpaint_rect
            }
            outcome = 'completed'
            self.finish_inpaint.emit(inpaint_dict)
        except LLMUserActionRequiredError as e:
            outcome = 'requires-action'
            _show_llm_user_action_required_dialog(
                e,
                self.tr('Inpainting Failed.'),
                'InpaintFailed',
            )
            if self.pipeline_stop_event is not None:
                self.pipeline_stop_event.set()
            self.inpaint_failed.emit(img_key)
        except LLMRequestStopped:
            outcome = 'cancelled'
            self.inpaint_failed.emit(img_key)
        except Exception as e:
            create_error_dialog(e, self.tr('Inpainting Failed.'), 'InpaintFailed')
            self.inpaint_failed.emit(img_key)
        finally:
            self.inpainting = False
            self.step = 'returned'
            # Dialog helpers already log failure details; keep timing context quiet.
            log = LOGGER.debug if outcome in ('failed', 'requires-action') else LOGGER.info
            log('Draw inpaint %s: %s, elapsed=%.3fs', outcome, context, time.monotonic() - started)


class TextDetectThread(ModuleThread):
    
    finish_detect_page = Signal(str)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__('textdetector', TEXTDETECTORS, *args, **kwargs)

    def setTextDetector(self, textdetector: str):
        self.job = lambda : self._set_module(textdetector)
        self.start()

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.module


class OCRThread(ModuleThread):

    finish_ocr_page = Signal(str)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__('ocr', OCR, *args, **kwargs)

    def setOCR(self, ocr: str):
        self.job = lambda : self._set_module(ocr)
        self.start()
    
    @property
    def ocr(self) -> OCRBase:
        return self.module


class TranslateThread(ModuleThread):

    progress_changed = Signal(int)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__('translator', TRANSLATORS, *args, **kwargs)
        self.translator: BaseTranslator = self.module
        self.service_failed = False

    def _set_translator(self, translator: str):
        
        old_translator = self.translator
        new_translator = None
        source, target = cfg_module.translate_source, cfg_module.translate_target
        self.last_set_module_name = translator
        self.last_set_success = False
        self.last_error = None
        self.last_missing_requirements = []
        self.cancel_event.clear()
        try:
            same_translator = old_translator is not None and old_translator.name == translator
            if same_translator and old_translator.all_model_loaded():
                self.last_set_success = True
                self.finish_set_module.emit()
                return
            params = cfg_module.translator_params.get(translator)
            translator_module: BaseTranslator = self._prepare_module_class(translator)
            if same_translator:
                new_translator = old_translator
                old_translator = None
            else:
                self._emit_prepare_progress({'event': 'instantiating', 'message': self.tr('Creating module')})
                if params is not None:
                    new_translator = translator_module(source, target, raise_unsupported_lang=False, **params)
                else:
                    new_translator = translator_module(source, target, raise_unsupported_lang=False)
            if self.cancel_event.is_set():
                raise DownloadCancelled('Module preparation cancelled by user.')
            self._emit_prepare_progress({'event': 'loading_model', 'message': self.tr('Loading model')})
            new_translator.load_model()
            if self.cancel_event.is_set():
                raise DownloadCancelled('Module preparation cancelled by user.')
            cfg_module.translate_source = new_translator.lang_source
            cfg_module.translate_target = new_translator.lang_target
            cfg_module.translator = new_translator.name
            if old_translator is not None:
                old_translator.unload_model(empty_cache=True)
                old_translator = None
            self.translator = new_translator
            new_translator = None
            self.last_set_success = True
        except DownloadCancelled as e:
            self.translator = None
            self._discard_module_instance(new_translator)
            self._discard_module_instance(old_translator)
            self.last_error = e
            LOGGER.info(f'Cancelled preparing translator {translator}.')
        except MissingDependency as e:
            self.translator = None
            self._discard_module_instance(new_translator)
            self._discard_module_instance(old_translator)
            self.last_error = e
            self.last_missing_requirements = e.requirements
        except Exception as e:
            self.translator = None
            self._discard_module_instance(new_translator)
            self._discard_module_instance(old_translator)
            missing = self._missing_requirements_from_exception(translator, e)
            if missing:
                self.last_error = e
                self.last_missing_requirements = missing
            else:
                self.last_error = e
        finally:
            self.module = self.translator
            self.finish_set_module.emit()

    def setTranslator(self, translator: str):
        self.job = lambda : self._set_translator(translator)
        self.start()

    def installMissingPackagesAndSetModule(
        self,
        translator: str,
        requirements: List[str],
        torch_device: str = None,
        torch_cuda_version: str = None,
    ):
        self.job = lambda: self._install_missing_then_set_translator(
            translator,
            requirements,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )
        self.start()

    def _install_missing_then_set_translator(
        self,
        translator: str,
        requirements: List[str],
        torch_device: str = None,
        torch_cuda_version: str = None,
    ):
        self.last_set_module_name = translator
        self.last_set_success = False
        self.last_error = None
        self.last_missing_requirements = []
        self.cancel_event.clear()
        self._emit_prepare_progress({'event': 'installing_packages', 'message': self.tr('Installing packages')})
        result = create_package_manager().install(
            requirements,
            progress_callback=self._emit_prepare_progress,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )
        if not result.ok:
            self.last_error = RuntimeError(
                f'Failed to install package(s): {", ".join(requirements)}\n'
                f'Command: {result.command_text}\n'
                f'Exit code: {result.returncode}\n'
                f'{result.stderr or result.stdout or result.error}'
            )
            self.module = self.translator
            self.finish_set_module.emit()
            return
        self._set_translator(translator)

    def _translate_page(
        self,
        project: ProjImgTrans,
        page_key: str,
    ):
        page = project.pages[page_key]
        # A failed or partially completed full-page request must never leave the
        # old page eligible as history.
        project.begin_full_page_translation(page_key)
        success = True
        if hasattr(self.translator, 'set_stop_event'):
            self.translator.set_stop_event(self.pipeline_stop_event)
        try:
            translate_page_blocks(self.translator, page, project=project, page_key=page_key)
            _mark_translation_finished(project, page_key, self.translator)
        except PageTranslationError as error:
            success = False
            if not _record_page_failure(project, page_key, error):
                _create_page_error_dialog(error, self.tr('Translation Failed.'),
                                          'TranslationFailed', page_key, self.tr('Page'))
        except LLMUserActionRequiredError as e:
            success = False
            self.service_failed = True
            _show_llm_user_action_required_dialog(
                e,
                self.tr('Translation Failed.'),
                'TranslationFailed',
                page_key,
                self.tr('Page'),
            )
            if self.pipeline_stop_event is not None:
                self.pipeline_stop_event.set()
        except LLMRequestStopped:
            success = False
            LOGGER.info('Translation stopped by user.')
        except Exception as e:
            success = False
            _create_page_error_dialog(
                e,
                self.tr('Translation Failed.'),
                'TranslationFailed',
                page_key,
                self.tr('Page'),
            )
        return success

    def push_pagekey_queue(self, page_key: str):
        self.pipeline_pagekey_queue.append(page_key)

    def runTranslatePipeline(self, imgtrans_proj: ProjImgTrans, stop_event: threading.Event):
        self.initImgtransPipeline(imgtrans_proj, stop_event)
        self.job = self._run_translate_pipeline
        self.start()


    def _run_translate_pipeline(self):
        delay = self.translator.delay()
        stop_event = self.pipeline_stop_event or threading.Event()

        while not self.pipeline_finished():
            if stop_event.is_set():
                self.module_thread_stopped.emit()
                break

            if len(self.pipeline_pagekey_queue) == 0:
                stop_event.wait(0.1)
                continue
            
            page_key = self.pipeline_pagekey_queue.pop(0)
            self.blockSignals(True)
            try:
                self._translate_page(self.imgtrans_proj, page_key)
            except Exception as e:
                # TODO: allowing retry/skip/terminate
                msg = '{}\n{}: {}'.format(
                    self.tr('Translation Failed.'),
                    self.tr('Page'),
                    page_key,
                )
                if isinstance(e, MissingTranslatorParams):
                    msg = msg + '\n' + self.tr('{param} is required for {translator}').format(
                        param=str(e),
                        translator=self.translator.name,
                    )
                    
                self.blockSignals(False)
                create_error_dialog(e, msg, 'TranslationFailed')
                # self.imgtrans_proj = None
                # self.finished_counter = 0
                # self.pipeline_pagekey_queue = []
                # return
            self.blockSignals(False)
            if stop_event.is_set():
                self.module_thread_stopped.emit()
                break
            self.finished_counter += 1
            self.progress_changed.emit(self.finished_counter)

            if not self.pipeline_finished() and delay > 0:
                stop_event.wait(delay)


def _detected_angle(block: TextBlock) -> Optional[float]:
    """Recover the source direction from detection data, not the rotated translation."""
    if block.lines is None or not len(block.lines):
        return None
    # Koharu stores its original line direction even after the frame moves.
    # Its angle search uses half-degree steps. Avoid interpreting rounding
    # of a short side as evidence that originally tilted lettering was upright.
    if block.det_model == 'koharu' and np.shape(block.vec) == (2,):
        x, y = block.vec
        if block.src_is_vertical:
            x, y = y, -x
        if x > 0 and abs(y) <= x:
            angle = float(np.degrees(np.arctan2(y, x)))
            if abs(angle - block.angle) <= np.degrees(np.arctan2(1., x)):
                return block.angle
            return round(angle * 2) / 2
    edges = np.diff(block.lines_array().reshape(-1, 4, 2), axis=1)
    if not np.any((edges[..., 0] != 0) & (edges[..., 1] != 0)):
        return 0.
    return None


def _repair_source(block: TextBlock, roi: tuple[slice, slice], shape: tuple[int, int]) -> Optional[TextBlock]:
    """Choose a model window at the original letters, never edit the live frame."""
    rows, cols = roi
    h, w = shape
    left, top, right, bottom = block.xyxy

    def coverage(l: int, t: int, r: int, b: int) -> int:
        return (max(0, min(cols.stop, r) - max(cols.start, l))
                * max(0, min(rows.stop, b) - max(rows.start, t)))

    current = coverage(left, top, right, bottom)
    angle = _detected_angle(block)
    if angle is None and block.angle and current:
        # No reliable angle. A clearly misaligned window must not clip the
        # strokes. Two pixels allow for integer rounding in both transforms.
        if block.lines is not None and len(block.lines):
            _, _, aligned = block.unrotated_polygons()
            delta = np.abs(np.diff(aligned.reshape(-1, 4, 2), axis=1))
            if (delta.min(axis=2) > 2).all():
                return None
        return block
    turned = angle is not None and angle != block.angle
    fallback = block if current and not turned else None
    source = copy(block)
    source.angle = angle or 0
    if block.bubble_shape is not None:
        x, y, width, height = block.bubble_shape.frame
        source._bounding_rect = [round(x), round(y), int(np.ceil(width)), int(np.ceil(height))]
    elif block.lines is not None and len(block.lines):
        points = np.asarray(block.lines).reshape(-1, 2)
        # The detector rounded rotated corners down to integer pixels. Use
        # their pixel centers to undo that rotation about the original box.
        offset = .5 if source.angle else 0
        source.xyxy = np.r_[points.min(axis=0), points.max(axis=0)] + offset
        source._bounding_rect = None
        source._bounding_rect = source.bounding_rect()
    else:
        return fallback
    source.xyxy = list(block.xyxy)
    source.sync_xyxy_from_bounding_rect()
    l, t, r, b = source.xyxy
    # A detected bubble path can extend past the page. The original repair
    # window clips the two margins symmetrically. Keep it if it still covers
    # the record's center after clipping.
    mx, my = max(0, -l, r - w), max(0, -t, b - h)
    if not (l + mx <= (cols.start + cols.stop) / 2 < r - mx
            and t + my <= (rows.start + rows.stop) / 2 < b - my):
        return fallback
    if not turned:
        if coverage(l, t, r, b) < current:
            return fallback
        if max(abs(l - left), abs(t - top), abs(r - right), abs(b - bottom)) <= 1:
            return block
    # Some saved frames still have their columns at the original coordinates.
    if block.overlay_columns:
        before = sum(coverage(*rect) for rect in block.overlay_columns)
        after = sum(coverage(*rect) for rect in source.overlay_columns)
        if before > after:
            source.overlay_columns, source.overlay_marks = block.overlay_columns, block.overlay_marks
    return source


class ImgtransThread(QThread):

    pipeline_stopped = Signal()
    _check_stop = Signal(object)
    update_detect_progress = Signal(int)
    update_ocr_progress = Signal(int)
    update_translate_progress = Signal(int)
    update_inpaint_progress = Signal(int)

    finish_blktrans_stage = Signal(str, int)
    finish_blktrans = Signal(object)
    unload_modules = Signal(list)

    detect_counter = 0
    ocr_counter = 0
    translate_counter = 0
    inpaint_counter = 0

    def __init__(self, 
                 textdetect_thread: TextDetectThread,
                 ocr_thread: OCRThread,
                 translate_thread: TranslateThread,
                 inpaint_thread: InpaintThread,
                 *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.textdetect_thread = textdetect_thread
        self._drawn_page = None
        self.ocr_thread = ocr_thread
        self.translate_thread = translate_thread
        self.translate_thread.module_thread_stopped.connect(self.on_module_thread_stopped)
        self.portable_chapter_run = False
        self.translate_thread.finished.connect(self.on_module_thread_stopped)
        self.inpaint_thread = inpaint_thread
        self.job = None
        self.imgtrans_proj: ProjImgTrans = None
        self.stop_event = threading.Event()
        self._pipeline_stop_emitted = False
        self.page_run_pending = False
        self._pipeline_page: Optional[str] = None
        self.finished.connect(self.on_module_thread_stopped)
        self._check_stop.connect(self.on_module_thread_stopped, Qt.ConnectionType.QueuedConnection)
        self.pages_to_process = None
        # Blocks 保留已有文字行 kept from before the current run, by id; holding them keeps the ids unique.
        # The page step reads it after each page and must not take their sizes for measured ones.
        self.kept_lines: Dict[int, TextBlock] = {}
        register_global_callback('user_request_stop', self.isStopRequested)

    def on_module_thread_stopped(self, event: Optional[threading.Event] = None) -> None:
        if self.page_run_pending and (event is None or event is self.stop_event):
            self._emit_pipeline_stopped_if_ready()

    def isStopRequested(self):
        return self.stop_event.is_set()

    def clearStopRequest(self) -> None:
        # Each job has its own cancellation and transport-cache identity; late
        # work from the previous job must retain its previous stop signal.
        self.stop_event = threading.Event()
        self.translate_thread.service_failed = False
        self._pipeline_stop_emitted = False
        self.page_run_pending = False

    def _emit_pipeline_stopped_if_ready(self) -> None:
        if not self.isStopRequested() or self._pipeline_stop_emitted:
            return
        if self.isRunning() or self.translate_thread.isRunning():
            return
        self._pipeline_stop_emitted = True
        self.page_run_pending = False
        self.pipeline_stopped.emit()

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.textdetect_thread.textdetector

    @property
    def ocr(self) -> OCRBase:
        return self.ocr_thread.ocr
    
    @property
    def translator(self) -> BaseTranslator:
        return self.translate_thread.translator

    @property
    def inpainter(self) -> InpainterBase:
        return self.inpaint_thread.inpainter

    def runImgtransPipeline(
        self,
        imgtrans_proj: ProjImgTrans,
        pages_to_process=None,
    ):
        self.imgtrans_proj = imgtrans_proj
        self.pages_to_process = pages_to_process  # 保存需要处理的页面列表
        self.num_pages = len(self.imgtrans_proj.pages)
        self.clearStopRequest()
        # 创建处理索引到实际页面索引的映射
        self.process_idx_to_page_idx = {}
        self.page_run_pending = True
        self.job = self._imgtrans_pipeline
        self.start()
    
    def requestStop(self) -> None:
        """Request cancellation, including while the UI is delivering the last pages."""
        event = self.stop_event
        event.set()
        # The worker may already have passed its last stop check. Defer
        # notification until the page callback returns, scoped to this run.
        if self.page_run_pending and not self.isRunning():
            self._check_stop.emit(event)

    def _stop_on_stage_failure(
        self,
        exception: ModuleRunError,
        error_msg: str,
        exception_type: str,
        page_key: str = None,
    ):
        _create_page_error_dialog(
            exception,
            error_msg,
            exception_type,
            page_key,
            self.tr('Page'),
        )
        self.requestStop()

    def runBlktransPipeline(self, run: SelectionRun):
        self.clearStopRequest()
        self.job = partial(self._blktrans_pipeline, run)
        self.start()

    def _translate_textblocks(
        self,
        blk_list: List[TextBlock],
        *,
        project: ProjImgTrans = None,
        page_key: str = None,
        full_page: bool = False,
        translator: BaseTranslator = None,
    ) -> bool:
        if translator is None:
            translator = self.translate_thread.module or self.translate_thread.translator
        if translator is None:
            _create_page_error_dialog(
                RuntimeError('Translator is not loaded.'),
                self.tr('Translation Failed.'),
                'TranslationFailed',
                page_key,
                self.tr('Page'),
            )
            return False
        if hasattr(translator, 'set_stop_event'):
            translator.set_stop_event(self.stop_event)
        try:
            if full_page:
                translate_page_blocks(translator, blk_list, project=project, page_key=page_key)
            else:
                translator.translate_textblk_lst(blk_list, project=project, page_key=page_key, full_page=False)
            return True
        except PageTranslationError as error:
            if not full_page or not _record_page_failure(project, page_key, error):
                _create_page_error_dialog(error, self.tr('Translation Failed.'),
                                          'TranslationFailed', page_key, self.tr('Page'))
        except LLMUserActionRequiredError as e:
            self.translate_thread.service_failed = True
            _show_llm_user_action_required_dialog(
                e,
                self.tr('Translation Failed.'),
                'TranslationFailed',
                page_key,
                self.tr('Page'),
            )
            self.requestStop()
        except LLMRequestStopped:
            LOGGER.info('Translation stopped by user.')
        except Exception as e:
            _create_page_error_dialog(
                e,
                self.tr('Translation Failed.'),
                'TranslationFailed',
                page_key,
                self.tr('Page'),
            )
        return False

    def _translate_full_page(
        self,
        project: ProjImgTrans,
        page_key: str,
        blk_list: List[TextBlock],
    ) -> bool:
        project.begin_full_page_translation(page_key)
        # The editor shares these blocks with the scene. A model can write
        # partial results or return normally after the user requested Stop.
        previous = ([(b, b.translation, b.rich_text) for b in blk_list]
                    if self.portable_chapter_run else None)
        committed = False
        try:
            success = self._translate_textblocks(
                blk_list, project=project, page_key=page_key, full_page=True,
            )
            if not success or self.isStopRequested():
                return False
            _mark_translation_finished(project, page_key, self.translator)
            committed = True
            return True
        finally:
            if previous is not None and not committed:
                for block, translation, rich_text in previous:
                    block.translation = translation
                    block.rich_text = rich_text
                project.invalidate_translation(page_key)

    def _prepare_drawn(self, run):
        from .selected_detection import DetectionPage

        project = run.project
        if run.detection_regions.keys() <= run.blank:
            return
        page = self._drawn_page
        detector = getattr(self.textdetect_thread, 'textdetector', None)
        if run.detect_settings[0] != 'koharu' or getattr(detector, 'name', None) != 'koharu':
            detector = None
        if page is None or not page.current(project, run.detect_settings):
            self._drawn_page = None
            if detector is None:
                run.prepare_drawn([], None)
                return
            page = DetectionPage.detect(project, detector, run.detect_settings)
            if self.isStopRequested():
                return
            self._drawn_page = page
        run.prepare_drawn(page.blocks, page.mask, detector, grouped=True)

    def _blktrans_pipeline(self, run: SelectionRun):
        """Perform the stages privately. Only the final signal may change the canvas."""
        run.stop_event = self.stop_event
        project, page_key, mode = run.project, run.page_key, run.mode
        kept_targets = {i for i in run.indices if run.page[i].keep_original}
        legacy_kept = {i for i in kept_targets
                       if run.page[i].kept_mask is None and run.page[i].erase_mask is None}
        stage = 'OCR'
        try:
            if self.isStopRequested() or project.img_array is None:
                return
            if 0 <= mode < 3:
                previous = deepcopy(run.blocks)
            if run.detection_regions and run.detect_settings is not None:
                stage = 'TextDetect'
                self._prepare_drawn(run)
                if self.isStopRequested():
                    return
                self.finish_blktrans_stage.emit('detect', 100)
            if 0 <= mode < 3:
                stage = 'OCR'
                targets = [run.page[i] for i in run.indices if i not in run.blank]
                if targets:
                    ocr = self.ocr_thread.module
                    if hasattr(ocr, 'set_stop_event'):
                        ocr.set_stop_event(self.stop_event)
                    ocr.run_ocr(project.img_array.copy(), targets, split_textblk=True)
                run.finish_drawn_ocr()
                run.skip_empty(previous)
                self.finish_blktrans_stage.emit('ocr', 100)
            elif mode == -1:
                run.skip_empty(run.blocks)
            if self.isStopRequested() or not run.blocks:
                return
            repairs = {}
            if run.redraw_sources:
                from .selected_overlap import partial_repairs
                stage = 'Inpainting'
                repairs = partial_repairs(run)
            if mode != 0:
                for block in run.blocks:
                    if block.keep_original:
                        block.keep_original = False
            translating = mode in (-1, 1, 2)
            if translating:
                stage = 'Translation'
                run.prepare_translation(self.translate_thread.module or self.translate_thread.translator)
                if not self._translate_textblocks(run.blocks, project=project, page_key=page_key,
                                                  translator=run.translator):
                    return
                if self.isStopRequested():
                    return
                for index, block in zip(run.indices, run.blocks):
                    if not str(block.translation or '').strip():
                        raise PageTranslationError(self.tr('译文为空，已保留原内容。'), index + 1)
                self.finish_blktrans_stage.emit('translate', 100)
            if mode > 1:
                stage = 'Inpainting'
                from .selected_detection import redrawn_originals
                run.replacements = redrawn_originals(run)
                protected = [b for i, b in enumerate(run.page) if b.keep_original or i in run.skipped]
                owners = {id(run.page[i]): run.page[j] for i, j in run.replacements.items()}
                self._inpaint_selected(project, page_key, run.blocks, protected, run.drawn_masks, owners, repairs)
                if self.isStopRequested():
                    return
                for i in run.indices:
                    region = run.page[i].region_inpaint_dict
                    if i in kept_targets and not (region and region.get('erase_mask')):
                        from .selected_overlap import brushed_original
                        if i in legacy_kept and brushed_original(run, i):
                            run.page[i].region_inpaint_dict = None
                            run.page[i].erase_mask = []
                            continue
                        raise ValueError(self.tr('第 {} 框未找到可擦除的原字，已保留原图。').format(i + 1))
                    if (i in run.covered_originals or i in run.replacements) and region is None:
                        raise ValueError(self.tr('第 {} 框未找到可擦除的原字，请直接选中原保留框重试。').format(i + 1))
            if translating and not self.isStopRequested():
                stage = 'Translation'
                run.finish_translation(_mark_translation_finished)
            run.successful = not self.isStopRequested()
        except LLMUserActionRequiredError as error:
            self.requestStop()
            _show_llm_user_action_required_dialog(error, self.tr('选区处理失败。'),
                                                  stage + 'Failed', page_key, self.tr('Page'))
        except LLMRequestStopped:
            self.requestStop()
        except Exception as error:
            self.requestStop()
            _create_page_error_dialog(error, self.tr('选区处理失败，已保留原内容。'),
                                      stage + 'Failed', page_key, self.tr('Page'))
        finally:
            self.finish_blktrans.emit(run)

    def _inpaint_selected(self, project, page_key, blk_list, skipped=(), drawn_masks=None, owners=None,
                          repairs: Optional[dict[int, "PartialRepair"]] = None) -> None:
        tgt_img, tgt_mask = project.img_array, project.mask_array
        if hasattr(self.inpaint_thread.inpainter, 'set_stop_event'):
            self.inpaint_thread.inpainter.set_stop_event(self.stop_event)
        to_inpaint = project.inpainted_array
        stroke_ids = {id(blk) for blk in blk_list if blk.uses_stroke_mask}
        if stroke_ids:
            page = getattr(project, 'pages', {}).get(page_key, blk_list)
            neighbours = [blk for blk in page if id(blk) not in stroke_ids]
        # History replaces entire rectangles. Compose overlapping selections
        # on private pixels so the next rectangle includes earlier work.
        compose = len(blk_list) > 1
        processed = np.zeros_like(tgt_mask, bool) if len(stroke_ids) > 1 else None
        if compose:
            to_inpaint = to_inpaint.copy()
            tgt_mask = tgt_mask.copy()
        im_h, im_w = tgt_img.shape[:2]

        def protected_area(owner=None):
            # Release a redrawn original only for its own replacement, even
            # when several other boxes share the same repair window.
            if not skipped:
                return None
            protected = np.zeros((im_h, im_w), bool)
            for empty in skipped:
                if empty is owner:
                    continue
                # A kept symbol can share a bubble with the selected dialogue.
                # Only a skipped selection also protects its editing rectangle.
                if empty.keep_original and empty.kept_mask:
                    _, x, y, width, height, _ = empty.kept_mask
                    protected[y:y+height, x:x+width] |= unpack_mask(empty.kept_mask) != 0
                    continue
                boxes = [empty.xyxy, *empty.overlay_marks]
                if not empty.keep_original and empty._bounding_rect is not None:
                    x, y, width, height = empty._bounding_rect
                    boxes.append((x, y, x + width, y + height))
                for left, top, right, bottom in boxes:
                    x1, x2 = np.clip([left, right], 0, im_w).astype(int)
                    y1, y2 = np.clip([top, bottom], 0, im_h).astype(int)
                    protected[y1:y2, x1:x2] = True
            return protected

        shared_protection = protected_area() if not owners or len(owners) < len(blk_list) else None
        progress_prod = 100. / len(blk_list) if len(blk_list) > 0 else 0
        for ii, blk in enumerate(blk_list):
            if self.isStopRequested():
                break
            owner = owners.get(id(blk)) if owners else None
            protected = protected_area(owner) if owner is not None else shared_protection
            repair = repairs.get(id(blk)) if repairs else None
            xyxy_ori = np.array(blk.xyxy if repair is None else repair.box, dtype=np.int64)
            xyxy_ori[::2] = np.clip(xyxy_ori[::2], 0, im_w)
            xyxy_ori[1::2] = np.clip(xyxy_ori[1::2], 0, im_h)
            ox1, oy1, ox2, oy2 = xyxy_ori
            blk.region_inpaint_dict = None
            if oy2 - oy1 > 2 and ox2 - ox1 > 2:
                box = xyxy_ori.tolist()
                drawn = (drawn_masks or {}).get(id(blk))
                fresh_mask = drawn[1] if drawn else None
                held = blk.kept_mask if blk.erase_mask is None and not drawn else None
                precise = id(blk) in stroke_ids or fresh_mask is not None or bool(held)
                marks = None
                if repair is not None:
                    # A fully clean target can still need a shared record.
                    # Never reconstruct an intentionally empty mask.
                    precise = True
                    local = repair.paint
                elif held:
                    # A translation-only edit does not yet own an erasure.
                    # A subsequent single-box repair needs the withheld ink.
                    _, x, y, width, height, _ = held
                    if x + width > im_w or y + height > im_h:
                        raise ValueError('Preserved text lies outside this page')
                    box = [x, y, x + width, y + height]
                    ox1, oy1, ox2, oy2 = box
                    local = unpack_mask(held) * 255
                elif id(blk) in stroke_ids:
                    # Existing brush marks belong to the page. They do not
                    # prove that we have ink for a newly measured caption.
                    source = fresh_mask
                    if source is None:
                        source = np.zeros_like(tgt_mask) if drawn else tgt_mask
                    nearby = neighbours
                    if drawn:
                        from .selected_detection import protected_neighbours
                        nearby = protected_neighbours(blk, drawn[0], neighbours)
                    box, local = stroke_mask_region(source, blk, nearby)
                    # A missing mask file loads as zeros. An existing
                    # blank mask is intentional and must stay blank.
                    if not local.any() and (drawn or not osp.isfile(
                        project.get_mask_path(page_key, get_last_modified=True)
                    )):
                        from ballontranslator.modules.textdetector import detector_koharu
                        if blk.uses_overlay_layout:
                            overlay = detector_koharu._overlay_ink_region(tgt_img, blk, None)
                            recovered = (overlay.box, overlay.mask) if overlay is not None else None
                            if overlay is not None:
                                marks = overlay.marks
                        else:
                            panel = detector_koharu._panel_ink_region(tgt_img, blk, np.ones_like(local, dtype=bool))
                            recovered = panel[:2] if panel is not None else None
                        if recovered is not None:
                            (a, b, c, d), strokes = recovered
                            source = np.zeros_like(tgt_mask) if drawn else tgt_mask.copy()
                            source[b:d, a:c] |= strokes
                            box, local = stroke_mask_region(source, blk, nearby, recovered_marks=marks)
                    ox1, oy1, ox2, oy2 = box
                    if processed is not None:
                        local[processed[oy1:oy2, ox1:ox2]] = 0
                elif fresh_mask is not None:
                    local = fresh_mask[oy1:oy2, ox1:ox2]
                x1, y1, x2, y2 = repair_window(blk, box, im_w, im_h, ratio=2.5)
                im = np.copy(to_inpaint[y1: y2, x1: x2])
                if precise:
                    mask = np.zeros(im.shape[:2], np.uint8)
                    mask[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1] = local
                else:
                    maskseg_method = get_maskseg_method()
                    inpaint_mask_array, ballon_mask, bub_dict = maskseg_method(im, mask=tgt_mask[y1: y2, x1: x2])
                    mask = self.post_process_mask(inpaint_mask_array)
                if drawn and repair is None:
                    from .selected_detection import restrict_mask
                    # A slightly undersized redraw still owns the detected lettering.
                    bounds = blk.xyxy if owner is not None and fresh_mask is not None else drawn[0]
                    mask = restrict_mask(mask, x1, y1, blk, bounds, project.pages[page_key])
                if protected is not None:
                    mask = mask.copy()
                    keep = protected[y1:y2, x1:x2]
                    if owner is not None and fresh_mask is not None and keep.any():
                        from .selected_detection import protect_overhanging_ink
                        protect_overhanging_ink(mask, fresh_mask[y1:y2, x1:x2], keep)
                    mask[keep] = 0
                if repair is not None:
                    shared = repair.shared
                    if protected is not None:
                        shared = shared & ~protected[oy1:oy2, ox1:ox2]
                    if not mask.any():
                        # [] prevents the legacy rectangle restore from
                        # claiming unrelated brush work on deletion.
                        blk.erase_mask = pack_mask(shared, ox1, oy1)
                    elif shared.any():
                        # Reset only the broken part of the old repair, in
                        # private model input. Keep intact strokes and brushes.
                        patch = im[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1]
                        cut = shared & (local > 0)
                        patch[cut] = tgt_img[oy1:oy2, ox1:ox2][cut]
                if mask.any() and not self.isStopRequested():
                    engine = self.inpaint_thread.inpainter
                    inpainted = repair_block(blk, im, mask, engine, engine.inpaint)
                    rx1, ry1 = max(0, ox1 - x1), max(0, oy1 - y1)
                    rx2, ry2 = min(x2 - x1, ox2 - x1), min(y2 - y1, oy2 - y1)
                    if ry2 > ry1 and rx2 > rx1:
                        roi = np.s_[ry1:ry2, rx1:rx2]
                        page_roi = np.s_[oy1:oy2, ox1:ox2]
                        pixels, saved = inpainted[roi], mask[roi]
                        # Share the matched old strokes without claiming other
                        # repairs in the saved rectangle.
                        owned = saved if repair is None else (saved > 0) | shared
                        erased = pack_mask(owned, ox1, oy1)
                        if processed is not None and id(blk) in stroke_ids:
                            # Only the final, clipped mask owns these pixels.
                            processed[page_roi] |= saved > 0
                        if precise or drawn:
                            # The undo rectangle may also contain untouched
                            # islands from a neighbour or a manual brush.
                            pixels = np.where(saved[:, :, None] > 0, pixels, im[roi])
                        # A second pass over a cleaned balloon may find only
                        # a speck. The original ink is still needed on rerun.
                        saved = saved | tgt_mask[page_roi]
                        if protected is not None:
                            keep = protected[page_roi]
                            pixels = np.where(keep[..., None], to_inpaint[page_roi], pixels)
                            saved = np.where(keep, tgt_mask[page_roi], saved)
                        blk.region_inpaint_dict = {
                            'img': im[roi], 'mask': saved,
                            'inpaint_rect': box, 'inpainted': pixels, 'erase_mask': erased,
                        }
                        if marks is not None and marks != blk.overlay_marks:
                            blk.region_inpaint_dict['overlay_marks'] = marks
                        if compose:
                            to_inpaint[page_roi] = pixels
                            tgt_mask[page_roi] = saved
                self.finish_blktrans_stage.emit('inpaint', int((ii+1) * progress_prod))

    def _repair_page(self, name: str, image: np.ndarray, mask: np.ndarray,
                     blocks: List[TextBlock], protected: Optional[np.ndarray]) -> bool:
        """Publish page-coordinate erasures only after the repaired image is saved."""
        project = self.imgtrans_proj
        identity = getattr(project, 'load_identity', None)
        original = tuple(blocks)
        targets = [b for b in original if not b.keep_original]
        unresolved = set()
        active_indices = []
        active = []
        # Release withheld detector pixels on the first whole-page repair
        # after correction, import or translation-only. Ordinary repairs and
        # intentional local restorations must keep using the current mask.
        incoming = mask
        for number, block in enumerate(original, 1):
            if block.keep_original or block.erase_mask is not None:
                continue
            if block.kept_mask:
                _, x, y, width, height, _ = block.kept_mask
                if x + width > mask.shape[1] or y + height > mask.shape[0]:
                    raise ValueError('Preserved text lies outside this page')
                if mask is incoming:
                    mask = mask.copy()
                mask[y:y+height, x:x+width] |= unpack_mask(block.kept_mask) * 255
            elif block.kept_mask == [] or (block.keep_original is False and block.translation):
                if not has_unclaimed_ink(block, incoming, original, protected):
                    problem = f'第 {number} 框没有可用的原字蒙版，请选中此框单独修补。'
                    if not (shared.HEADLESS and os.environ.get('BT_STAGE_PAGES')):
                        raise ValueError(problem)
                    LOGGER.warning('%s · %s', name, problem)
                    unresolved.add(id(block))
        context = mask
        previous = {}
        records = [[] for _ in targets]
        h, w = mask.shape
        for i, block in enumerate(targets):
            if id(block) in unresolved:
                continue
            record = block.erase_mask if block.erase_mask is not None else block.kept_mask or None
            if record == []:
                # A replacement can outlive its original owner. Only reopen
                # the frame for assignment if the page still has orphan ink.
                if not has_unclaimed_ink(block, incoming, original, protected):
                    continue
                record = None
            if record:
                _, x, y, width, height, _ = record
                if x + width > w or y + height > h:
                    raise ValueError('Recorded text lies outside this page')
                roi = np.s_[y:y + height, x:x + width]
                # Present whole glyphs to the model, even if an earlier
                # paste restored part of one. A broken edge can make the
                # model extend the stroke beyond that pasted rectangle.
                raw = unpack_mask(record) != 0
                # Keep the entire footprint while any part still needs
                # repair, except pixels reserved by keep-original. Once
                # fully restored the frame can no longer claim new ink.
                if protected is not None and (raw & protected[roi]).any():
                    raw &= ~protected[roi]
                    record = pack_mask(raw, x, y)
                ink = raw & (mask[roi] != 0)
                if not ink.any():
                    continue
                records[i] = record
                if (raw & ~ink).any():
                    if context is mask:
                        context = mask.copy()
                    context[roi][raw & ~ink] = 255
                previous[i] = roi, ink
                block = _repair_source(block, roi, mask.shape)
                if block is None:
                    continue
            active_indices.append(i)
            active.append(block)
        written = np.zeros_like(mask)
        engine = self.inpainter
        if not active or (protected is not None or previous) and not mask.any():
            repaired = image.copy()
        else:
            if isinstance(engine, InpainterBase):
                repaired = engine.inpaint(image, context, active, written_mask=written)
            else:
                # External engines with the original three-argument interface.
                written[:] = context
                repaired = engine.inpaint(image, context, active)
            if protected is not None:
                repaired[protected] = image[protected]
                written[protected] = 0
        if self.isStopRequested():
            return False
        # Context is never permission to erase or own a restored pixel.
        if context is not mask:
            restored = (context != 0) & (mask == 0)
            repaired[restored] = image[restored]
            written[restored] = 0
        # A partial first pass can extend visible strokes back into the
        # repaired part. Replace that whole result, not just the missed tail.
        # Shared pixels already corrected by a prior retry stay untouched.
        corrected = None
        for i, (roi, ink) in previous.items():
            if not (ink & (written[roi] == 0)).any():
                continue
            if corrected is None:
                corrected = np.zeros_like(mask, bool)
            retry = ink & ~corrected[roi]
            repaired[roi][retry] = image[roi][retry]
            repair_recorded_strokes(targets[i], repaired, context, roi, retry, engine)
            written[roi][retry] = mask[roi][retry]
            corrected[roi] |= retry
            if self.isStopRequested():
                return False
        # Only newly erased ink needs a geometric owner. Retain every
        # previous owner of a shared pixel, including a redrawn translation.
        for roi, ink in previous.values():
            written[roi][ink] = 0
        if written.any():
            for i, fresh in zip(active_indices, page_masks(written, active)):
                records[i] = union_masks((records[i], fresh)) if records[i] else fresh

        def current() -> bool:
            return (not self.isStopRequested() and project is self.imgtrans_proj
                    and getattr(project, 'load_identity', None) is identity
                    and project.pages.get(name) is blocks and len(blocks) == len(original)
                    and all(now is then for now, then in zip(blocks, original)))

        if not current():
            return False
        if mask is incoming:
            project.save_inpainted(name, repaired)
        else:
            # A failed image write must not publish newly released lettering.
            project.save_mask(name, mask)
            saved = False
            try:
                if not current():
                    return False
                project.save_inpainted(name, repaired)
                saved = True
            finally:
                if not saved and getattr(project, 'load_identity', None) is identity:
                    project.save_mask(name, incoming)
        if not current():
            return False
        for block, record in zip(targets, records):
            if id(block) in unresolved:
                # Publish the missing-source state only with a successful
                # page repair. No erasure took place for this translation.
                block.kept_mask = []
                continue
            block.erase_mask = record
            block.kept_mask = None
        for block in blocks:
            if block.keep_original:
                block.erase_mask = None
        return True

    def _imgtrans_pipeline(self) -> None:
        self.kept_lines = {}
        self.detect_counter = 0
        self.ocr_counter = 0
        self.translate_counter = 0
        self.inpaint_counter = 0
        
        # 如果指定了pages_to_process，只处理这些页面
        all_pages = list(self.imgtrans_proj.pages.keys())
        if self.pages_to_process is not None and len(self.pages_to_process) > 0:
            pages_to_iterate = self.pages_to_process
            self.num_pages = num_pages = len(self.pages_to_process)
            # 建立处理索引到实际页面索引的映射
            for process_idx, page_name in enumerate(pages_to_iterate):
                if page_name in all_pages:
                    self.process_idx_to_page_idx[process_idx] = all_pages.index(page_name)
            LOGGER.info(f'Processing specific pages: {len(pages_to_iterate)} pages')
        else:
            pages_to_iterate = all_pages
            self.num_pages = num_pages = len(self.imgtrans_proj.pages)
            # 处理索引等于实际页面索引
            for i in range(num_pages):
                self.process_idx_to_page_idx[i] = i
            LOGGER.info(f'Processing all {num_pages} pages')
        if cfg_module.enable_translate and self.translator is not None:
            describe_run = getattr(
                self.translator,
                'translation_run_description',
                None,
            )
            if callable(describe_run):
                try:
                    LOGGER.info(describe_run())
                except Exception as error:
                    # Diagnostics must never make an otherwise valid run fail.
                    LOGGER.debug(
                        f'Unable to describe translation run settings: {error}'
                    )
        self.textdetect_thread.num_process_pages = self.num_pages
        self.ocr_thread.num_process_pages = self.num_pages
        self.inpaint_thread.num_process_pages = self.num_pages
        self.translate_thread.num_process_pages = self.num_pages

        low_vram_trans = False
        if self.translator is not None:
            low_vram_trans = self.translator.low_vram_mode
            self.parallel_trans = not self.portable_chapter_run and not self.translator.is_computational_intensive() and not low_vram_trans
        else:
            self.parallel_trans = False
        if self.parallel_trans and cfg_module.enable_translate:
            self.translate_thread.runTranslatePipeline(self.imgtrans_proj, self.stop_event)

        for imgname in pages_to_iterate:
            
            # 检查是否请求停止
            if self.isStopRequested():
                LOGGER.info('Image translation pipeline stopped by user')
                break
                
            self._pipeline_page = imgname
            img = self.imgtrans_proj.read_img(imgname)
            mask = blk_list = None
            need_save_mask = False
            blk_removed: List[TextBlock] = []
            if cfg_module.enable_detect:
                # Detection can replace or reorder blocks, so old translations
                # are never compatible even if detection later fails.
                self.imgtrans_proj.begin_detection(imgname)
                try:
                    mask, blk_list = self.textdetector.detect(img, self.imgtrans_proj)
                    need_save_mask = True
                except ModuleRunError as e:
                    self._stop_on_stage_failure(
                        e,
                        self.tr('Text Detection Failed.'),
                        'TextDetectFailed',
                        imgname,
                    )
                    break
                self.detect_counter += 1
                if pcfg.module.keep_exist_textlines:
                    self.kept_lines.update((id(blk), blk) for blk in self.imgtrans_proj.pages[imgname])
                    blk_list = self.imgtrans_proj.pages[imgname] + blk_list
                    blk_list = sort_regions(blk_list)
                    existed_mask = self.imgtrans_proj.load_mask_by_imgname(imgname)
                    if existed_mask is not None:
                        mask = np.bitwise_or(mask, existed_mask)
                self.imgtrans_proj.pages[imgname] = blk_list

                if mask is not None and not cfg_module.enable_ocr:
                    self.imgtrans_proj.save_mask(imgname, mask)
                    need_save_mask = False
                    
                self.imgtrans_proj.update_page_progress(imgname, RunStatus.FIN_DET)
                self.update_detect_progress.emit(self.detect_counter)

            if blk_list is None:
                blk_list = self.imgtrans_proj.pages[imgname] if imgname in self.imgtrans_proj.pages else []

            if cfg_module.enable_ocr:
                if hasattr(self.ocr, 'set_stop_event'):
                    self.ocr.set_stop_event(self.stop_event)
                try:
                    ocr_result = self.ocr.run_ocr(img, blk_list)
                    if isinstance(ocr_result, list):
                        blk_list = ocr_result
                    self.imgtrans_proj.pages[imgname] = blk_list

                    if pcfg.restore_ocr_empty:
                        blk_list_updated = []
                        for blk in blk_list:
                            text = blk.get_text()
                            if text_is_empty(text):
                                blk_removed.append(blk)
                            else:
                                blk_list_updated.append(blk)

                        if len(blk_removed) > 0:
                            blk_list.clear()
                            blk_list += blk_list_updated

                            if mask is None:
                                mask = self.imgtrans_proj.load_mask_by_imgname(imgname)
                            if mask is not None:
                                inpainted = None
                                if not cfg_module.enable_inpaint:
                                    inpainted = self.imgtrans_proj.load_inpainted_by_imgname(imgname)
                                for blk in blk_removed:
                                    xywh = blk.bounding_rect()
                                    blk_mask, xyxy = get_block_mask(xywh, mask, blk.angle)
                                    if blk_mask is not None:
                                        x1, y1, x2, y2 = xyxy
                                        if inpainted is not None:
                                            # blk_mask can be a view; restore before clearing it.
                                            mskpnt = np.where(blk_mask)
                                            inpainted[y1: y2, x1: x2][mskpnt] = img[y1: y2, x1: x2][mskpnt]
                                        mask[y1: y2, x1: x2] = 0
                                        need_save_mask = True
                                if inpainted is not None and need_save_mask:
                                    self.imgtrans_proj.save_inpainted(imgname, inpainted)
                                if need_save_mask:
                                    self.imgtrans_proj.save_mask(imgname, mask)
                                    need_save_mask = False
                except LLMUserActionRequiredError as e:
                    _show_llm_user_action_required_dialog(
                        e,
                        self.tr('OCR Failed.'),
                        'OCRFailed',
                        imgname,
                        self.tr('Page'),
                    )
                    self.requestStop()
                    break
                except LLMRequestStopped:
                    LOGGER.info('OCR stopped by user.')
                    self.requestStop()
                    break
                except ModuleRunError as e:
                    self._stop_on_stage_failure(
                        e,
                        self.tr('OCR Failed.'),
                        'OCRFailed',
                        imgname,
                    )
                    break
                # Only fresh page OCR can opt a block in. Never infer a
                # preference from missing translations in an older project.
                if (cfg_module.translate_source == '日本語' and cfg_module.translate_target == '简体中文'
                        and (cfg_module.enable_detect or not self.imgtrans_proj.get_page_progress(
                            imgname, RunStatus.FIN_INPAINT))):
                    mark_originals([b for b in blk_list if id(b) not in self.kept_lines])

            protected = None
            if (cfg_module.enable_ocr or cfg_module.enable_inpaint) and any(b.keep_original for b in blk_list):
                protected = original_area(blk_list, img.shape[:2])
                if mask is None and self.imgtrans_proj.directory:
                    mask = self.imgtrans_proj.load_mask_by_imgname(imgname)
                if mask is not None:
                    # A kept editing frame may have moved over a neighbour.
                    # Its new position never revokes existing source ownership.
                    for block in blk_list:
                        record = block.erase_mask or block.kept_mask
                        if block.keep_original or not record:
                            continue
                        _, x, y, width, height, _ = record
                        roi = np.s_[y:y + height, x:x + width]
                        if protected[roi].any() and protected[roi].shape == (height, width):
                            protected[roi] &= unpack_mask(record) == 0
                    if cfg_module.enable_ocr:
                        withhold_ink(blk_list, mask, protected)
                    if mask[protected].any():
                        mask[protected] = 0
                        need_save_mask = True
            if need_save_mask and mask is not None:
                self.imgtrans_proj.save_mask(imgname, mask)
                need_save_mask = False

            if cfg_module.enable_ocr:
                # The completion callback reloads the page immediately. Publish
                # only after replacing the mask, so it cannot read the old file.
                self.ocr_counter += 1
                self.imgtrans_proj.update_page_progress(imgname, RunStatus.FIN_OCR)
                self.update_ocr_progress.emit(self.ocr_counter)

            # Headless mode uses this same router; it has no translation-only branch.
            if cfg_module.enable_translate:
                if self.parallel_trans:
                    self.translate_thread.push_pagekey_queue(imgname)
                elif not low_vram_trans:
                    self._translate_full_page(
                        self.imgtrans_proj,
                        imgname,
                        blk_list,
                    )
                    if self.isStopRequested():
                        break
                    self.translate_counter += 1
                    self.update_translate_progress.emit(self.translate_counter)

            if self.isStopRequested():
                LOGGER.info('Image translation pipeline stopped.')
                break
                        
            if cfg_module.enable_inpaint:
                if hasattr(self.inpainter, 'set_stop_event'):
                    self.inpainter.set_stop_event(self.stop_event)
                if mask is None:
                    mask = self.imgtrans_proj.load_mask_by_imgname(imgname)
                # Legacy pages may have only typeset boxes and no repair file.
                # A recorded repair, in contrast, needs its current mask.
                if mask is None and any(b.erase_mask or b.kept_mask is not None for b in blk_list):
                    _create_page_error_dialog(
                        ValueError(self.tr('缺少本页的擦字蒙版，未执行修补。')),
                        self.tr('Inpainting Failed.'), 'InpaintFailed', imgname, self.tr('Page'),
                    )
                    self.requestStop()
                    break
                if mask is not None:
                    try:
                        if not self._repair_page(imgname, img, mask, blk_list, protected):
                            # Page callbacks are sequential. Advancing after a
                            # discarded result would export the wrong page.
                            self.requestStop()
                            break
                        if self.isStopRequested():
                            break
                    except LLMUserActionRequiredError as e:
                        _show_llm_user_action_required_dialog(
                            e,
                            self.tr('Inpainting Failed.'),
                            'InpaintFailed',
                            imgname,
                            self.tr('Page'),
                        )
                        self.requestStop()
                        break
                    except LLMRequestStopped:
                        LOGGER.info('Inpainting stopped by user.')
                        self.requestStop()
                        break
                    except Exception as e:
                        _create_page_error_dialog(
                            e,
                            self.tr('Inpainting Failed.'),
                            'InpaintFailed',
                            imgname,
                            self.tr('Page'),
                        )
                        self.requestStop()
                        break
                    
                self.inpaint_counter += 1
                # The portable editor commits this bit after its queued export
                # has reached disk. An earlier preview can have the same name.
                if not self.portable_chapter_run and not (shared.HEADLESS and os.environ.get('BT_STAGE_PAGES')):
                    self.imgtrans_proj.update_page_progress(imgname, RunStatus.FIN_INPAINT)
                self.update_inpaint_progress.emit(self.inpaint_counter)
            else:
                if len(blk_removed) > 0:
                    self.imgtrans_proj.load_mask_by_imgname
        
        if cfg_module.enable_translate and low_vram_trans and not self.isStopRequested():
            unload_modules(self, ['textdetector', 'inpainter', 'ocr'])
            for imgname in pages_to_iterate:
                # 检查是否请求停止
                if self.isStopRequested():
                    LOGGER.info('Translation stopped by user')
                    break
                    
                self._pipeline_page = imgname
                blk_list = self.imgtrans_proj.pages[imgname]
                self._translate_full_page(
                    self.imgtrans_proj,
                    imgname,
                    blk_list,
                )
                if self.isStopRequested():
                    break
                self.translate_counter += 1
                self.update_translate_progress.emit(self.translate_counter)

        self._emit_pipeline_stopped_if_ready()

    def detect_finished(self) -> bool:
        if self.imgtrans_proj is None:
            return True
        return self.detect_counter == self.num_pages or not cfg_module.enable_detect

    def ocr_finished(self) -> bool:
        if self.imgtrans_proj is None:
            return True
        return self.ocr_counter == self.num_pages or not cfg_module.enable_ocr

    def translate_finished(self) -> bool:
        if self.imgtrans_proj is None \
            or not cfg_module.enable_ocr \
            or not cfg_module.enable_translate:
            return True
        if self.parallel_trans:
            # 检查翻译计数器是否达到需要处理的页面数
            return self.translate_thread.finished_counter >= self.num_pages
        return self.translate_counter == self.num_pages or not cfg_module.enable_translate

    def inpaint_finished(self) -> bool:
        if self.imgtrans_proj is None or not cfg_module.enable_inpaint:
            return True
        return self.inpaint_counter == self.num_pages or not cfg_module.enable_inpaint

    def run(self) -> None:
        try:
            if self.job is not None:
                self.job()
        except LLMUserActionRequiredError as e:
            _show_llm_user_action_required_dialog(
                e,
                self.tr('Image translation failed.'),
                'ImageTranslationFailed',
            )
            self.requestStop()
            self._emit_pipeline_stopped_if_ready()
        except LLMRequestStopped:
            LOGGER.info('Image translation task stopped by user.')
            self._emit_pipeline_stopped_if_ready()
        except Exception as e:
            _create_page_error_dialog(e, self.tr('Image translation failed.'), 'ImageTranslationFailed',
                                      self._pipeline_page, self.tr('Page'))
            # Failed page I/O never reaches the final progress callback. Wake
            # the headless queue and the editor through the same stop path.
            if self.page_run_pending:
                self.requestStop()
                self._emit_pipeline_stopped_if_ready()
        finally:
            self._pipeline_page = None
            self.job = None

    def recent_finished_index(self, ref_counter: int) -> int:
        if cfg_module.enable_detect:
            ref_counter = min(ref_counter, self.detect_counter)
        if cfg_module.enable_ocr:
            ref_counter = min(ref_counter, self.ocr_counter)
        if cfg_module.enable_inpaint:
            ref_counter = min(ref_counter, self.inpaint_counter)
        if cfg_module.enable_translate:
            if self.parallel_trans:
                ref_counter = min(ref_counter, self.translate_thread.finished_counter)
            else:
                ref_counter = min(ref_counter, self.translate_counter)

        process_idx = ref_counter - 1
        # 将处理索引转换为实际页面索引
        if hasattr(self, 'process_idx_to_page_idx') and process_idx in self.process_idx_to_page_idx:
            return self.process_idx_to_page_idx[process_idx]
        return process_idx


def unload_modules(self, module_names) -> bool:
    """Unload the named modules' models; True if any was freed (the GPU cache is then emptied too)."""
    model_deleted = False
    for module in module_names:
        module: BaseModule = getattr(self, module)
        if module is not None:
            module_deleted = module.unload_model()
            model_deleted = model_deleted or module_deleted
    if model_deleted:
        soft_empty_cache()
    return bool(model_deleted)


def thread_stacks(first: Optional[int] = None) -> str:
    """Every Python thread's current stack, thread ``first`` on top, for a hang report.

    Reads frames only, so it cannot block on a thread that is stuck in native code.

    >>> thread_stacks(threading.get_ident()).startswith('--- stuck worker')
    True
    """
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    frames = sys._current_frames()
    parts = []
    for ident in sorted(frames, key=lambda ident: ident != first):
        label = 'stuck worker' if ident == first else names.get(ident, 'Qt thread')
        parts.append(f'--- {label} ({ident}) ---\n' + ''.join(traceback.format_stack(frames[ident])))
    return '\n'.join(parts)


def canvas_inpaint_timeout_seconds(device: object) -> int:
    """How long a drawing inpaint may run before the worker is given up.

    >>> canvas_inpaint_timeout_seconds('cuda'), canvas_inpaint_timeout_seconds('cpu')
    (30, 120)
    """
    return 120 if device == 'cpu' else 30


# How long the drawing inpainter may take from importing its module to having
# its model loaded. A local model loads in seconds; this only has to catch a
# load that never returns (stuck in the driver, or waiting for the
# model-loading lock that a given-up worker still holds) without cutting off a
# slow first import. Downloads come before this and are not timed.
CANVAS_INPAINT_LOAD_SECONDS = 90

# Local inpainters whose drawing requests run in the helper process
# (``ui/inpaint_helper.py``), where an inpaint that never returns can be ended
# and run once more. Every other drawing request, and every page run, stays on
# the inpaint worker thread.
ISOLATED_CANVAS_INPAINTERS = ('lama_large_512px',)
# How long a killed helper may take to be confirmed gone before its stroke is given up.
HELPER_EXIT_SECONDS = 5


class ModuleManager(QObject):
    imgtrans_proj: ProjImgTrans = None

    canvas_inpaint_finished = Signal(dict)
    canvas_inpaint_failed = Signal()
    canvas_inpaint_request_failed = Signal(object)  # submitted img_key, for the drawing panel
    # True when a drawing inpaint starts on the worker, False when it ends or is given up.
    canvas_inpaint_busy = Signal(bool)
    # Seconds waited before a stuck drawing inpaint was given up.
    canvas_inpaint_timed_out = Signal(int, object)  # seconds, submitted img_key
    # Seconds waited before the drawing inpainter's stuck model load was given up.
    canvas_inpaint_load_timed_out = Signal(int)
    # An operation was refused because it needs a model load while a given-up load is still stuck.
    model_load_blocked = Signal()
    helper_gpu_blocked = Signal()
    # The helper process gave no result in time and was ended; the same stroke is running again in a new one.
    canvas_inpaint_retrying = Signal()
    # Why a stroke was not applied, and which brush mask, if any, can be retried.
    # Delivered after the drawing panel has handled canvas_inpaint_request_failed.
    canvas_inpaint_unapplied = Signal(str, object)
    inpaint_th_finished = Signal()

    imgtrans_pipeline_finished = Signal()
    blktrans_pipeline_finished = Signal(object)
    page_trans_finished = Signal(int)
    module_selection_changed = Signal(str, str)

    is_waiting_th = False
    block_set_inpainter = False

    def __init__(self, 
                 imgtrans_proj: ProjImgTrans,
                 *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.imgtrans_proj = imgtrans_proj
        # Only the head may be prepared or dispatched. Each gesture owns its crop.
        self._canvas_inpaint_queue: deque[dict] = deque()
        self._canvas_inpaint_request: Optional[dict] = None
        # A drawing job is on the worker; the timer gives it up if it never returns.
        self._canvas_job_running = False
        # Set once that job has left the worker (InpaintThread.job_returned).
        self._canvas_job_returned: Optional[threading.Event] = None
        self.canvas_job_seconds = 0
        self.canvas_inpaint_timer = QTimer(self)
        self.canvas_inpaint_timer.setSingleShot(True)
        self.canvas_inpaint_timer.timeout.connect(self._on_canvas_inpaint_timeout)
        # Loading the drawing inpainter is timed as well: the prepare dialog is
        # modal, so a load that never returned would leave no way to save or close.
        self.canvas_load_timer = QTimer(self)
        self.canvas_load_timer.setSingleShot(True)
        self.canvas_load_timer.timeout.connect(self._on_canvas_load_timeout)
        # Workers stuck in native code cannot be stopped; they are kept
        # referenced until they return so Qt never destroys a running thread.
        self._abandoned_inpaint_threads: List[QThread] = []
        self.inpaint_helper = InpaintHelper(self)
        self.inpaint_helper.step.connect(self._on_helper_step)
        self.inpaint_helper.result.connect(self._on_helper_result)
        self.inpaint_helper.error.connect(self._on_helper_error)
        self.inpaint_helper.exited.connect(self._on_helper_exited)
        # The stroke the helper is working on: its request, id, attempt (1 or 2),
        # the helper's last reported step and the seconds allowed for inference.
        self._helper_job: Optional[dict] = None
        # A killed helper was not confirmed gone in time; nothing is sent until it is.
        self._helper_stuck = False
        # At most one operation may claim the GPU when an idle helper exits: (resume it, give it up, what it asked for).
        self._helper_handoff: Optional[tuple[Callable[[], None], Callable[[], None], Callable[[], None]]] = None
        self._helper_page_revision = 0
        self._selected_run = None
        self.helper_exit_timer = QTimer(self)
        self.helper_exit_timer.setSingleShot(True)
        self.helper_exit_timer.timeout.connect(self._on_helper_exit_unconfirmed)
        # Inpainters found to have their files and packages in place.
        self._helper_ready_modules: set[str] = set()
        # An unload asked for while the inpaint worker ran; done once it returns.
        self._unload_when_idle = False
        # A model was freed while its memory had to stay in the CUDA cache.
        self._cache_release_due = False
        self.check_inpaint_fin_timer = QTimer(self)
        self.check_inpaint_fin_timer.timeout.connect(self.check_inpaint_th_finished)
        self.prepare_msgbox: ProgressMessageBox = None
        self._preparing_thread: ModuleThread = None
        self._pending_prepare_queue = []
        self._pending_prepare_success = None
        self._pending_prepare_failure = None
        self._pending_batch_package_queue = []
        self._pending_batch_package_success = None
        self._pending_batch_package_failure = None
        self._package_install_retried = set()
        self.package_install_thread: PackageInstallThread = None
        self.config_panel: ConfigPanel = None
        self.parent_widget = None
        # Set by an owner that runs models in another process (the portable
        # chapter queue). It tells the user and returns True while box
        # OCR/translation and canvas inpainting must wait for the GPU.
        self.inference_blocked: Optional[Callable[[], bool]] = None

    def setupThread(
        self,
        config_panel: ConfigPanel,
        imgtrans_progress_msgbox: ImgtransProgressMessageBox,
        parent_widget=None,
    ):
        self.config_panel = config_panel
        self.parent_widget = parent_widget
        self.textdetect_thread = TextDetectThread()

        self.ocr_thread = OCRThread()
        
        self.translate_thread = TranslateThread()
        self.translate_thread.progress_changed.connect(self.on_update_translate_progress)

        self.inpaint_thread = InpaintThread()
        self._connect_inpaint_thread(self.inpaint_thread)

        self.prepare_msgbox = ProgressMessageBox(self.tr('Preparing module: '), True, parent_widget)
        self.prepare_msgbox.stop_clicked.connect(self.cancelModulePreparation)

        for module_thread in [self.textdetect_thread, self.ocr_thread, self.translate_thread]:
            module_thread.module_prepare_progress.connect(self.on_module_prepare_progress)
            module_thread.finish_set_module.connect(lambda th=module_thread: self.on_module_prepare_finished(th))
            module_thread.finished.connect(self._continue_pending_prepare)

        self.package_install_thread = PackageInstallThread()
        self.package_install_thread.package_prepare_progress.connect(self.on_module_prepare_progress)
        self.package_install_thread.finish_install.connect(self.on_batch_package_install_finished)

        self.progress_msgbox = imgtrans_progress_msgbox
        self.progress_msgbox.stop_clicked.connect(self.stopImgtransPipeline)

        self.imgtrans_thread = ImgtransThread(self.textdetect_thread, self.ocr_thread, self.translate_thread, self.inpaint_thread)
        self.imgtrans_thread.imgtrans_proj = self.imgtrans_proj
        self.imgtrans_thread.update_detect_progress.connect(self.on_update_detect_progress)
        self.imgtrans_thread.update_ocr_progress.connect(self.on_update_ocr_progress)
        self.imgtrans_thread.update_translate_progress.connect(self.on_update_translate_progress)
        self.imgtrans_thread.update_inpaint_progress.connect(self.on_update_inpaint_progress)
        self.imgtrans_thread.finish_blktrans_stage.connect(self.on_finish_blktrans_stage)
        self.imgtrans_thread.finish_blktrans.connect(self.on_finish_blktrans)
        self.imgtrans_thread.pipeline_stopped.connect(self.on_imgtrans_thread_stopped)
        self.imgtrans_thread.finished.connect(self._continue_canvas_inpaint)

        merge_config_module_params(
            cfg_module.translator_params, GET_VALID_TRANSLATORS(), TRANSLATORS.get)
        merge_config_module_params(
            cfg_module.inpainter_params, GET_VALID_INPAINTERS(), INPAINTERS.get)
        merge_config_module_params(
            cfg_module.textdetector_params, GET_VALID_TEXTDETECTORS(), TEXTDETECTORS.get)
        merge_config_module_params(
            cfg_module.ocr_params, GET_VALID_OCR(), OCR.get)

        config_panel.unload_models.connect(self.unload_all_models)
        config_panel.prepare_selected_modules.connect(self.prepareSelectedModules)
        config_panel.reinstall_torch.connect(self.reinstallTorch)


    def _connect_inpaint_thread(self, thread: InpaintThread) -> None:
        thread.finish_inpaint.connect(self.on_finish_inpaint)
        thread.inpaint_failed.connect(self.on_canvas_inpaint_failed)
        thread.finished.connect(self._on_inpaint_thread_finished)
        thread.module_prepare_progress.connect(self.on_module_prepare_progress)
        thread.module_prepare_progress.connect(self._on_inpaint_prepare_progress)
        thread.finish_set_module.connect(self._on_inpaint_prepare_finished)
        thread.finished.connect(self._continue_pending_prepare)

    def _disconnect_inpaint_thread(self, thread: InpaintThread) -> None:
        thread.finish_inpaint.disconnect(self.on_finish_inpaint)
        thread.inpaint_failed.disconnect(self.on_canvas_inpaint_failed)
        thread.finished.disconnect(self._on_inpaint_thread_finished)
        thread.module_prepare_progress.disconnect(self.on_module_prepare_progress)
        thread.module_prepare_progress.disconnect(self._on_inpaint_prepare_progress)
        thread.finish_set_module.disconnect(self._on_inpaint_prepare_finished)
        thread.finished.disconnect(self._continue_pending_prepare)

    def _on_inpaint_prepare_progress(self, payload: dict) -> None:
        # Only a drawing stroke's own preparation is timed, from the first step after its files are in place.
        if (payload.get('event') in ('importing', 'instantiating', 'loading_model', 'releasing_model')
                and not self.canvas_load_timer.isActive()
                and self._canvas_inpaint_queue
                and self._pending_prepare_success == self._start_canvas_inpaint):
            self.canvas_load_timer.start(int(CANVAS_INPAINT_LOAD_SECONDS * 1000))

    def _on_inpaint_prepare_finished(self) -> None:
        self.canvas_load_timer.stop()
        self.on_module_prepare_finished(self.inpaint_thread)

    def _thread_for_module_key(self, module_key: str) -> ModuleThread:
        return {
            'textdetector': self.textdetect_thread,
            'ocr': self.ocr_thread,
            'translator': self.translate_thread,
            'inpainter': self.inpaint_thread,
        }[module_key]

    def _setter_for_module_key(self, module_key: str):
        return {
            'textdetector': self.setTextDetector,
            'ocr': self.setOCR,
            'translator': self.setTranslator,
            'inpainter': self.setInpainter,
        }[module_key]

    def _registry_for_module_key(self, module_key: str) -> Registry:
        return {
            'textdetector': TEXTDETECTORS,
            'ocr': OCR,
            'translator': TRANSLATORS,
            'inpainter': INPAINTERS,
        }[module_key]

    def _module_ready(self, module_key: str, module_name: str) -> bool:
        thread = self._thread_for_module_key(module_key)
        module = thread.module
        return module is not None and module.name == module_name and module.all_model_loaded()

    def translator_metadata(self, translator: str = None):
        if translator is None:
            translator = cfg_module.translator
        if self.translator is not None and self.translator.name == translator:
            src_list = self.translator.supported_src_list
            tgt_list = self.translator.supported_tgt_list
            source = self.translator.lang_source
            target = self.translator.lang_target
        else:
            spec = TRANSLATORS.get_spec(translator)
            default_langs = list(modules.translators.LANGMAP_GLOBAL.keys())
            src_list = spec.supported_src_list if spec is not None and spec.supported_src_list else default_langs
            tgt_list = spec.supported_tgt_list if spec is not None and spec.supported_tgt_list else default_langs
            if not src_list:
                src_list = default_langs
            if not tgt_list:
                tgt_list = default_langs
            source = cfg_module.translate_source if cfg_module.translate_source in src_list else src_list[0]
            target = cfg_module.translate_target if cfg_module.translate_target in tgt_list else tgt_list[0]
        return {
            'name': translator,
            'supported_src_list': src_list,
            'supported_tgt_list': tgt_list,
            'lang_source': source,
            'lang_target': target,
        }

    def _prepare_modules_then(self, required_modules: List[tuple], on_success: Callable, on_failure: Callable = None):
        # RUN may need several stages; prepare them serially to keep one modal dialog.
        queue = [
            (module_key, module_name) for module_key, module_name in required_modules
            if self._thread_for_module_key(module_key).isRunning()
            or (on_success == self._start_canvas_inpaint and module_key == 'inpainter'
                and module_name in ISOLATED_CANVAS_INPAINTERS)
            or not self._module_ready(module_key, module_name)
        ]
        if not queue:
            on_success()
            return
        if self._model_load_stuck():
            LOGGER.warning('Not preparing %s: a model load that was given up has still not returned.',
                           [module_name for _, module_name in queue])
            if on_failure is not None:
                on_failure()
            self.model_load_blocked.emit()
            return
        missing_modules = self._missing_module_requirements_for_modules(queue)
        if missing_modules:
            self._handle_batch_missing_packages(queue, missing_modules, on_success, on_failure)
            return
        self._begin_prepare_queue(queue, on_success, on_failure)

    def _model_load_stuck(self) -> bool:
        """A drawing inpainter given up while its model loaded has still not returned.

        Model loading is serialized by one lock. Another load could wait behind
        the stuck one forever, inside the modal prepare dialog, where the window
        can be neither saved nor closed. So nothing that needs a model load is
        started meanwhile; work with models already loaded, text editing, saving
        and closing stay available. It ends by itself if that load returns.
        """
        return any(thread.load_given_up for thread in self._abandoned_inpaint_threads)

    def model_load_refused(self) -> bool:
        """Tell the user and return True while ``_model_load_stuck`` holds.

        For callers that change the project before they ask for their modules:
        a page run first clears page progress and, with detection on, the
        pages' text blocks, so it asks here before touching anything.
        """
        if not self._model_load_stuck():
            return False
        LOGGER.warning('Not starting a run: a model load that was given up has still not returned.')
        self.model_load_blocked.emit()
        return True

    def _begin_prepare_queue(self, queue: List[tuple], on_success: Callable, on_failure: Callable = None):
        self._package_install_retried.clear()
        self._pending_prepare_queue = queue
        self._pending_prepare_success = on_success
        self._pending_prepare_failure = on_failure
        self._continue_pending_prepare()

    def _missing_module_requirements_for_modules(self, required_modules: List[tuple]) -> List[MissingModuleRequirements]:
        module_specs = []
        for module_key, module_name in required_modules:
            spec = self._registry_for_module_key(module_key).get_spec(module_name)
            if spec is None:
                continue
            module_specs.append((module_key, module_name, spec))
        return collect_missing_module_requirements(module_specs, create_package_manager())

    def _continue_pending_prepare(self) -> None:
        if self._pending_prepare_success is None and self._pending_prepare_failure is None:
            return
        while self._pending_prepare_queue:
            module_key, module_name = self._pending_prepare_queue[0]
            # A preparation signal can arrive before native work leaves run().
            if self._thread_for_module_key(module_key).isRunning():
                return
            if (module_key == 'inpainter' and module_name in ISOLATED_CANVAS_INPAINTERS
                    and self._pending_prepare_success == self._start_canvas_inpaint):
                if module_name not in self._helper_ready_modules or self._editor_has_drawing_lama():
                    self.setInpainter(module_name, files_only=True)
                    return
                self._pending_prepare_queue.pop(0)
                continue
            if self._module_ready(module_key, module_name):
                self._pending_prepare_queue.pop(0)
                continue
            self._setter_for_module_key(module_key)(module_name)
            return

        on_success = self._pending_prepare_success
        self._pending_prepare_success = None
        self._pending_prepare_failure = None
        self._package_install_retried.clear()
        if on_success is not None:
            on_success()

    @staticmethod
    def _combined_missing_requirements(missing_modules: List[MissingModuleRequirements]) -> List[str]:
        """Return a de-duplicated install list for a batch of modules.

        >>> items = [
        ...     MissingModuleRequirements('ocr', 'mit48px', ['torch', 'einops']),
        ...     MissingModuleRequirements('textdetector', 'ctd', ['torch', 'torchvision']),
        ... ]
        >>> ModuleManager._combined_missing_requirements(items)
        ['torch', 'einops', 'torchvision']
        """

        return list(dict.fromkeys(
            requirement
            for missing_module in missing_modules
            for requirement in missing_module.requirements
        ))

    @staticmethod
    def _missing_modules_text(missing_modules: List[MissingModuleRequirements]) -> str:
        """Format missing packages for the batch install dialog.

        >>> item = MissingModuleRequirements('ocr', 'mit48px', ['torch', 'einops'])
        >>> ModuleManager._missing_modules_text([item])
        'ocr/mit48px: torch, einops'
        """

        return '\n'.join(
            f'{item.module_key}/{item.module_name}: {", ".join(item.requirements)}'
            for item in missing_modules
        )

    def _install_and_auto_install_checked(self, msgbox: QMessageBox, install_btn, auto_install_checker: QCheckBox) -> bool:
        should_install = msgbox.clickedButton() is install_btn
        if should_install and auto_install_checker.isChecked():
            pcfg.package_manager.auto_install_missing_packages = True
            if self.config_panel is not None and not self.config_panel.package_auto_install_checker.isChecked():
                self.config_panel.package_auto_install_checker.setChecked(True)
            save_config()
        return should_install

    def _handle_batch_missing_packages(
        self,
        queue: List[tuple],
        missing_modules: List[MissingModuleRequirements],
        on_success: Callable,
        on_failure: Callable = None,
    ):
        requirements = self._combined_missing_requirements(missing_modules)
        missing_text = self._missing_modules_text(missing_modules)
        if is_portable():
            create_error_dialog(ModuleNotFoundError(f'请从完整便携包恢复以下依赖：\n{missing_text}'))
            if on_failure is not None:
                on_failure()
            return

        if pcfg.package_manager.auto_install_missing_packages:
            self._install_batch_missing_packages(queue, requirements, on_success, on_failure)
            return

        if shared.HEADLESS:
            LOGGER.error(f'Selected modules require package(s):\n{missing_text}')
            if on_failure is not None:
                on_failure()
            return

        if self._ask_install_missing_package_batch(missing_modules, requirements):
            self._install_batch_missing_packages(queue, requirements, on_success, on_failure)
            return

        if on_failure is not None:
            on_failure()

    def _ask_install_missing_package_batch(
        self,
        missing_modules: List[MissingModuleRequirements],
        requirements: List[str],
    ) -> bool:
        command_preview = create_package_manager().preview_command(requirements)
        msgbox = QMessageBox()
        msgbox.setIcon(QMessageBox.Question)
        msgbox.setWindowTitle(self.tr('Missing packages'))
        msgbox.setText(
            self.tr('Selected modules require missing package(s):\n{modules}').format(
                modules=self._missing_modules_text(missing_modules),
            )
        )
        msgbox.setInformativeText(self.tr('Install the missing package(s) now?'))
        msgbox.setDetailedText(command_preview)
        install_btn = msgbox.addButton(self.tr('Install'), QMessageBox.AcceptRole)
        msgbox.addButton(self.tr('Not Now'), QMessageBox.RejectRole)
        auto_install_checker = QCheckBox(self.tr("Install all missing packages and don't show again"))
        msgbox.setCheckBox(auto_install_checker)
        msgbox.exec()
        return self._install_and_auto_install_checked(msgbox, install_btn, auto_install_checker)

    def _install_batch_missing_packages(
        self,
        queue: List[tuple],
        requirements: List[str],
        on_success: Callable,
        on_failure: Callable = None,
    ):
        if self.package_install_thread is None:
            raise RuntimeError('Package install thread is not initialized.')
        if self.package_install_thread.isRunning():
            LOGGER.warning('Package installation is already running.')
            if on_failure is not None:
                on_failure()
            return
        accepted, torch_device, torch_cuda_version = self._confirm_torch_install_device(requirements)
        if not accepted:
            if on_failure is not None:
                on_failure()
            return
        self._pending_batch_package_queue = queue
        self._pending_batch_package_success = on_success
        self._pending_batch_package_failure = on_failure
        self._show_package_install_dialog(requirements)
        self.package_install_thread.installPackages(
            requirements,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )

    def _confirm_torch_install_device(self, requirements: List[str]):
        if shared.HEADLESS:
            return True, None, None
        return confirm_torch_install_device(requirements, parent=self.parent_widget)

    def reinstallTorch(self) -> None:
        if is_portable():
            LOGGER.warning('便携版使用随包的 Torch，重装已关闭。')
            return
        if self.package_install_thread is None or self.package_install_thread.isRunning():
            LOGGER.warning('Package installation is already running.')
            return
        accepted, torch_device, torch_cuda_version = confirm_torch_install_device(
            ['torch'], parent=self.config_panel,
        )
        if not accepted:
            return
        self.config_panel.setTorchInstalling()
        self._show_package_install_dialog(['torch'])
        if not self.package_install_thread.installPackages(
            ['torch'],
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        ):
            self.config_panel.refreshTorchStatus()

    def _show_package_install_dialog(self, requirements: List[str]):
        if shared.HEADLESS:
            LOGGER.info(f'Installing package(s): {", ".join(requirements)}')
            return
        self.prepare_msgbox.zero_progress()
        self.prepare_msgbox.setTaskName(self.tr('Installing packages: '))
        self.prepare_msgbox.updateTaskProgress(0, self._installing_packages_summary(requirements))
        if self.prepare_msgbox.stop_button is not None:
            self.prepare_msgbox.stop_button.setEnabled(False)
            self.prepare_msgbox.stop_button.setText(self.tr('Installing...'))
        self.prepare_msgbox.setFixedWidth(self.progress_msgbox.sizeHint().width())
        self.prepare_msgbox.show_fitted()

    def on_batch_package_install_finished(self):
        if not shared.HEADLESS:
            self.prepare_msgbox.done(0)
        if self.config_panel is not None:
            self.config_panel.refreshTorchStatus()

        queue = self._pending_batch_package_queue
        on_success = self._pending_batch_package_success
        on_failure = self._pending_batch_package_failure
        self._pending_batch_package_queue = []
        self._pending_batch_package_success = None
        self._pending_batch_package_failure = None

        if self.package_install_thread.last_success:
            if shared.HEADLESS:
                self._begin_prepare_queue(queue, on_success, on_failure)
            else:
                QTimer.singleShot(0, lambda: self._begin_prepare_queue(queue, on_success, on_failure))
            return

        if self.package_install_thread.last_error is not None:
            create_error_dialog(
                self.package_install_thread.last_error,
                self.tr('Failed to install packages'),
                'InstallPackages:batch',
            )
        if on_failure is not None:
            on_failure()

    def _show_prepare_dialog(self, thread: ModuleThread, module_name: str):
        self._preparing_thread = thread
        if shared.HEADLESS:
            LOGGER.info(f'Preparing {thread.module_key} module: {module_name}')
            return
        # Match the RUN progress widget geometry/style for first-run preparation.
        self.prepare_msgbox.zero_progress()
        self.prepare_msgbox.setTaskName(self.tr('Preparing module: '))
        self.prepare_msgbox.updateTaskProgress(0, module_name)
        self.prepare_msgbox.setFixedWidth(self.progress_msgbox.sizeHint().width())
        self.prepare_msgbox.show_fitted()

    def cancelModulePreparation(self):
        if self._preparing_thread is not None:
            self._preparing_thread.requestCancelModuleInit()

    @staticmethod
    def _installing_packages_summary(requirements: List[str]) -> str:
        """Return a compact install summary for the modal progress panel.

        >>> ModuleManager._installing_packages_summary(['torch', 'torchvision'])
        'torch...'
        >>> ModuleManager._installing_packages_summary(['einops'])
        'einops'
        """

        reqs = list(dict.fromkeys(requirements))
        if not reqs:
            return 'packages'
        try:
            first = Requirement(reqs[0]).name
        except Exception:
            first = str(reqs[0])
        return first + ('...' if len(reqs) > 1 else '')

    def _package_download_progress_message(self, payload: dict):
        """Format installer download progress for the preparation dialog.

        >>> manager = ModuleManager.__new__(ModuleManager)
        >>> manager._package_download_progress_message({
        ...     'message': 'Downloading torch.whl',
        ...     'downloaded': 50,
        ...     'total': 100,
        ...     'speed': 25,
        ...     'eta': 2,
        ... })
        ('Downloading torch.whl', '50.0% | 25.0 B/s | ETA 0:00:02')
        """

        message = payload.get('message') or self.tr('Downloading package')
        downloaded = payload.get('downloaded') or 0
        total = payload.get('total')
        status = []
        if total:
            percent = downloaded / total * 100
            status.append(f'{percent:.1f}%')

        speed = payload.get('speed')
        if speed:
            status.append(self.tr('{speed}/s').format(speed=sizeof_fmt(speed)))
        eta = payload.get('eta')
        if eta is not None:
            status.append(self.tr('ETA {eta}').format(eta=self._format_duration(eta)))
        return message, ' | '.join(status)

    @staticmethod
    def _format_duration(seconds: int) -> str:
        seconds = max(int(seconds), 0)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f'{hours}:{minutes:02d}:{seconds:02d}'

    def on_module_prepare_progress(self, payload: dict):
        # Download callbacks report bytes; imports/model-loads report coarse stages.
        event = payload.get('event', '')
        module_name = payload.get('module', '')
        message = payload.get('message', '')
        verbose_message = None
        path = payload.get('path') or payload.get('file') or ''
        if path:
            path = osp.basename(path)

        progress = {
            'checking_dependencies': 5,
            'module_file_group': 10,
            'file_check': 15,
            'file_start': 20,
            'archive_extract': 75,
            'archive_move': 85,
            'installing_packages': 25,
            'package_output': 25,
            'package_download_progress': 30,
            'importing': 88,
            'instantiating': 92,
            'loading_model': 96,
            'file_done': 100,
        }.get(event, 0)
        if event == 'file_progress':
            total = payload.get('total')
            downloaded = payload.get('downloaded') or 0
            if total:
                progress = max(20, min(74, int(downloaded / total * 54) + 20))
            else:
                progress = 35
        elif event == 'package_download_progress':
            message, verbose_message = self._package_download_progress_message(payload)
            total = payload.get('total')
            downloaded = payload.get('downloaded') or 0
            if total:
                progress = max(0, min(100, int(downloaded / total * 100)))
        elif event in {'installing_packages', 'package_output'}:
            verbose_message = ''
        if not message:
            message = path or module_name

        if shared.HEADLESS:
            if event in {'checking_dependencies', 'file_start', 'archive_extract', 'installing_packages', 'package_output', 'importing', 'loading_model'}:
                LOGGER.info(f'{message}: {event}')
            return
        if self.prepare_msgbox is not None:
            self.prepare_msgbox.updateTaskProgress(progress, message, verbose_message)

    def on_module_prepare_finished(self, thread: ModuleThread):
        if isinstance(thread, InpaintThread) and thread.helper_files_only and thread.last_set_success:
            self._helper_ready_modules.add(thread.last_set_module_name)
        if self._preparing_thread is thread:
            if not shared.HEADLESS:
                self.prepare_msgbox.done(0)
            self._preparing_thread = None

        if not thread.last_set_success and thread.last_missing_requirements:
            if self._handle_missing_packages(thread):
                return

        if self._pending_prepare_success is None and self._pending_prepare_failure is None:
            if not thread.last_set_success and thread.last_error is not None:
                self._show_module_prepare_failure(thread)
            return

        if thread.last_set_success:
            if shared.HEADLESS:
                self._continue_pending_prepare()
            else:
                # Let Qt finish closing the prepare dialog before showing RUN progress.
                QTimer.singleShot(0, self._continue_pending_prepare)
        else:
            self._show_module_prepare_failure(thread)
            self._finish_pending_prepare_failure()

    def _finish_pending_prepare_failure(self):
        on_failure = self._pending_prepare_failure
        self._pending_prepare_queue = []
        self._pending_prepare_success = None
        self._pending_prepare_failure = None
        self._package_install_retried.clear()
        if on_failure is not None:
            on_failure()

    def _clear_install_retry_if_standalone_prepare(self):
        if self._pending_prepare_success is None and self._pending_prepare_failure is None:
            self._package_install_retried.clear()

    def _handle_missing_packages(self, thread: ModuleThread) -> bool:
        if is_portable():
            # The normal preparation-failure path displays this error and stops.
            deps = ', '.join(thread.last_missing_requirements)
            thread.last_error = ModuleNotFoundError(f'{thread.last_set_module_name} 缺少依赖，请从完整便携包恢复 {deps}')
            return False
        requirements = list(dict.fromkeys(thread.last_missing_requirements))
        retry_key = (thread.module_key, thread.last_set_module_name, tuple(requirements))
        if retry_key in self._package_install_retried:
            self._show_module_prepare_failure(thread)
            if self._pending_prepare_success is not None or self._pending_prepare_failure is not None:
                self._finish_pending_prepare_failure()
            return True

        if pcfg.package_manager.auto_install_missing_packages:
            self._install_missing_packages_and_retry(thread, requirements, retry_key)
            return True

        if shared.HEADLESS:
            LOGGER.error(
                f'Module {thread.last_set_module_name} requires package(s): '
                f'{", ".join(requirements)}'
            )
            return False

        should_install = self._ask_install_missing_packages(thread, requirements)
        if should_install:
            self._install_missing_packages_and_retry(thread, requirements, retry_key)
            return True
        return False

    def _ask_install_missing_packages(self, thread: ModuleThread, requirements: List[str]) -> bool:
        command_preview = create_package_manager().preview_command(requirements)
        msgbox = QMessageBox()
        msgbox.setIcon(QMessageBox.Question)
        msgbox.setWindowTitle(self.tr('Missing packages'))
        msgbox.setText(
            self.tr('Module "{module}" requires missing package(s):\n{packages}').format(
                module=thread.last_set_module_name,
                packages=', '.join(requirements),
            )
        )
        msgbox.setInformativeText(self.tr('Install the missing package(s) now?'))
        msgbox.setDetailedText(command_preview)
        install_btn = msgbox.addButton(self.tr('Install'), QMessageBox.AcceptRole)
        msgbox.addButton(self.tr('Not Now'), QMessageBox.RejectRole)
        auto_install_checker = QCheckBox(self.tr("Install all missing packages and don't show again"))
        msgbox.setCheckBox(auto_install_checker)
        msgbox.exec()
        return self._install_and_auto_install_checked(msgbox, install_btn, auto_install_checker)

    def _install_missing_packages_and_retry(self, thread: ModuleThread, requirements: List[str], retry_key: tuple):
        accepted, torch_device, torch_cuda_version = self._confirm_torch_install_device(requirements)
        if not accepted:
            return
        self._package_install_retried.add(retry_key)
        self._show_prepare_dialog(thread, thread.last_set_module_name)
        thread.installMissingPackagesAndSetModule(
            thread.last_set_module_name,
            requirements,
            torch_device=torch_device,
            torch_cuda_version=torch_cuda_version,
        )

    def _show_module_prepare_failure(self, thread: ModuleThread):
        if thread.last_error is None:
            return
        msg = self.tr('Failed to set module ') + thread.last_set_module_name
        create_error_dialog(thread.last_error, msg, f'FailedSetModule:{thread.module_key}:{thread.last_set_module_name}')

    def unload_all_models(self) -> None:
        """Free every module's model now, or as soon as the inpaint worker returns.

        Unloading mid-inpaint would pull the model from under the worker, and
        freeing the CUDA cache waits for all work on the device: called from
        the window thread, it would freeze the window until the inpaint ended.
        The helper process holds a model of its own; it finishes its stroke
        first and is then ended, and the next stroke starts a new one.
        """
        if self.inpaint_thread.isRunning() or self._helper_job is not None:
            if not self._unload_when_idle:
                LOGGER.info('Model unload deferred until the drawing inpaint returns.')
            self._unload_when_idle = True
            return
        self._unload_when_idle = False
        if self.inpaint_helper.process is not None:
            self._end_helper()
        freed = unload_modules(self, ('textdetector', 'inpainter', 'ocr', 'translator'))
        if self._cache_release_due and not freed:
            soft_empty_cache()
        if freed or self._cache_release_due:
            # While a given-up worker may still run, soft_empty_cache keeps the cache.
            self._cache_release_due = ABANDONED_GPU_WORK.is_set()

    def _unload_if_deferred(self) -> None:
        # A queued stroke would only have to load the model again.
        if self._unload_when_idle and not self._canvas_inpaint_queue:
            self.unload_all_models()

    @property
    def translator(self) -> BaseTranslator:
        return self.translate_thread.translator

    @property
    def inpainter(self) -> InpainterBase:
        return self.inpaint_thread.inpainter

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.textdetect_thread.textdetector

    @property
    def ocr(self) -> OCRBase:
        return self.ocr_thread.ocr

    def inpainterBusy(self):
        return self.inpaint_thread.isRunning()

    def inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect = None, *, use_mask: bool = True, **kwargs: object) -> None:
        if self.inpaint_thread.isRunning():
            LOGGER.warning('Waiting for inpainting to finish')
            return
        self.inpaint_thread.inpaint(img, mask, img_key, inpaint_rect, use_mask=use_mask)

    def terminateRunningThread(self) -> None:
        if self.textdetect_thread.isRunning():
            self.textdetect_thread.quit()
        if self.ocr_thread.isRunning():
            self.ocr_thread.quit()
        if self.inpaint_thread.isRunning():
            if self.inpaint_thread.pipeline_stop_event is not None:
                self.inpaint_thread.pipeline_stop_event.set()
            self.inpaint_thread.quit()
        if self.translate_thread.isRunning():
            self.translate_thread.quit()

    def helper_inpaint_running(self) -> bool:
        """A drawing stroke is in the helper process (no module thread runs for it)."""
        return self._helper_job is not None

    def defer_for_inpaint_helper(self, on_ready: Callable[[], None],
                                on_blocked: Optional[Callable[[], None]] = None, *,
                                same_page: bool = False) -> bool:
        """Return False if a GPU operation may start now. Otherwise handle it here.

        A running stroke keeps the GPU. An idle helper gives it up asynchronously;
        only the exit signal permits the waiting operation to start. Page operations
        opt out of resuming after any page reload, including an away-and-back switch.

        >>> if not manager.defer_for_inpaint_helper(start_page_ocr, same_page=True):  # doctest: +SKIP
        ...     start_page_ocr()
        """
        blocked = on_blocked if on_blocked is not None else self.helper_gpu_blocked.emit
        if (self._helper_stuck or self._helper_job is not None
                or self._helper_handoff is not None or self._canvas_inpaint_queue):
            blocked()
            return True
        if self.inpaint_helper.process is None:
            return False
        revision = self._helper_page_revision

        def resume() -> None:
            if not same_page or revision == self._helper_page_revision:
                on_ready()

        self._helper_handoff = (resume, blocked, on_ready)
        self._end_helper()
        return True

    def withdraw_helper_wait(self, on_ready: Callable[[], None]) -> None:
        """Stop waiting for the helper to end on behalf of ``on_ready``, if that wait is still on.

        The helper still ends. What asks for the GPU next waits for that, rather
        than being refused because a wait nobody wants any more holds the place.

        >>> manager.withdraw_helper_wait(retranslate)  # doctest: +SKIP
        """
        if self._helper_handoff is not None and self._helper_handoff[2] is on_ready:
            self._helper_handoff = None

    def _module_preparation_running(self) -> bool:
        module_threads = [self.textdetect_thread, self.ocr_thread, self.translate_thread, self.inpaint_thread]
        package_running = self.package_install_thread is not None and self.package_install_thread.isRunning()
        return package_running or any(thread.isRunning() for thread in module_threads)

    def _selected_modules(self) -> List[tuple]:
        return [
            ('textdetector', cfg_module.textdetector),
            ('ocr', cfg_module.ocr),
            ('translator', cfg_module.translator),
            ('inpainter', cfg_module.inpainter),
        ]

    def prepareSelectedModules(self):
        if self.imgtrans_thread.isRunning() or self._module_preparation_running():
            create_info_dialog(self.tr('Module preparation is already running.'))
            return
        if self.inference_blocked is not None and self.inference_blocked():
            return
        if self.defer_for_inpaint_helper(self.prepareSelectedModules):
            return
        self._prepare_modules_then(
            self._selected_modules(),
            lambda: create_info_dialog(self.tr('Selected modules are ready.')),
        )

    def check_inpaint_th_finished(self):
        if self.inpaint_thread.isRunning():
            return
        self.block_set_inpainter = False
        self.check_inpaint_fin_timer.stop()
        self.inpaint_th_finished.emit()

    def runImgtransPipeline(
        self,
        pages_to_process=None,
        render_only=False,
    ):
        if self.imgtrans_proj.is_empty:
            LOGGER.info('proj file is empty, nothing to do')
            self.progress_msgbox.hide()
            return
        self.last_finished_index = -1
        self.terminateRunningThread()
        
        if (render_only or cfg_module.all_stages_disabled()) and \
                self.imgtrans_proj is not None and self.imgtrans_proj.num_pages > 0:
            # Rendering reuses the normal page-finished path without preparing
            # or running any pipeline module.
            page_indexes = range(self.imgtrans_proj.num_pages)
            if not render_only and pages_to_process is not None:
                page_index_by_name = {
                    page_name: index
                    for index, page_name in enumerate(self.imgtrans_proj.pages)
                }
                page_indexes = (
                    page_index_by_name[page_name]
                    for page_name in pages_to_process
                    if page_name in page_index_by_name
                )
            for ii in page_indexes:
                self.page_trans_finished.emit(ii)
            self.imgtrans_pipeline_finished.emit()
            return

        required_modules = []
        if cfg_module.enable_detect:
            required_modules.append(('textdetector', cfg_module.textdetector))
        if cfg_module.enable_ocr:
            required_modules.append(('ocr', cfg_module.ocr))
        if cfg_module.enable_translate:
            required_modules.append(('translator', cfg_module.translator))
        if cfg_module.enable_inpaint:
            required_modules.append(('inpainter', cfg_module.inpainter))
        self._prepare_modules_then(
            required_modules,
            lambda: self._startImgtransPipeline(
                pages_to_process,
            ),
            on_failure=self.imgtrans_pipeline_finished.emit if shared.HEADLESS or self.imgtrans_thread.portable_chapter_run else None,
        )

    def _startImgtransPipeline(
        self,
        pages_to_process=None,
    ):
        if self.prepare_msgbox is not None and self.prepare_msgbox.isVisible():
            self.prepare_msgbox.done(0)
        self.progress_msgbox.detect_bar.setVisible(cfg_module.enable_detect)
        self.progress_msgbox.ocr_bar.setVisible(cfg_module.enable_ocr)
        self.progress_msgbox.translate_bar.setVisible(cfg_module.enable_translate)
        self.progress_msgbox.inpaint_bar.setVisible(cfg_module.enable_inpaint)
        self.progress_msgbox.zero_progress()
        self.progress_msgbox.show_fitted()
        self.imgtrans_thread.runImgtransPipeline(
            self.imgtrans_proj,
            pages_to_process,
        )
    
    def stopImgtransPipeline(self):
        """停止图像翻译流程"""
        LOGGER.info('Stopping image translation pipeline...')
        self.imgtrans_thread.requestStop()

    def runBlktransPipeline(self, run: SelectionRun):
        if self.inference_blocked is not None and self.inference_blocked():
            return
        if self.imgtrans_thread.isRunning() or self._selected_run is not None:
            return
        self.terminateRunningThread()
        mode = run.mode
        required_modules = []
        if run.check_blank():
            self._startBlktransPipeline(run)
            return
        if run.detection_regions:
            name = cfg_module.textdetector
            params = cfg_module.textdetector_params or {}
            run.detect_settings = (name, repr(params.get(name)), cfg_module.keep_exist_textlines)
            page = self.imgtrans_thread._drawn_page
            if name == 'koharu' and (page is None or page.needs_detector(run)):
                required_modules.append(('textdetector', name))
        if 0 <= mode < 3:
            required_modules.append(('ocr', cfg_module.ocr))
        if mode in (-1, 1, 2):
            required_modules.append(('translator', cfg_module.translator))
        if mode >= 2:
            required_modules.append(('inpainter', cfg_module.inpainter))
        self._prepare_modules_then(required_modules, partial(self._startBlktransPipeline, run))

    def _startBlktransPipeline(self, run: SelectionRun):
        if self.prepare_msgbox is not None and self.prepare_msgbox.isVisible():
            self.prepare_msgbox.done(0)
        if self._selected_run is not None or self.imgtrans_thread.isRunning():
            return
        self._selected_run = run
        mode = run.mode
        self.progress_msgbox.hide_all_bars()
        if run.detect_settings is not None:
            self.progress_msgbox.detect_bar.show()
        if mode >= 0 and mode < 3:
            self.progress_msgbox.ocr_bar.show()
        if mode >= 2:
            self.progress_msgbox.inpaint_bar.show()
        if mode != 0 and mode < 3:
            self.progress_msgbox.translate_bar.show()
        self.progress_msgbox.zero_progress()
        self.progress_msgbox.show_fitted()
        self.imgtrans_thread.runBlktransPipeline(run)

    def on_finish_blktrans_stage(self, stage: str, progress: int):
        if stage == 'detect':
            self.progress_msgbox.updateDetectProgress(progress)
        elif stage == 'ocr':
            self.progress_msgbox.updateOCRProgress(progress)
        elif stage == 'translate':
            self.progress_msgbox.updateTranslateProgress(progress)
        elif stage == 'inpaint':
            self.progress_msgbox.updateInpaintProgress(progress)
        else:
            raise NotImplementedError(f'Unknown stage: {stage}')
        
    def on_finish_blktrans(self, run: SelectionRun):
        if self._selected_run is not run:
            return
        try:
            if self.imgtrans_thread.stop_event is run.stop_event:
                self.blktrans_pipeline_finished.emit(run)
        finally:
            self._selected_run = None
            self.progress_msgbox.hide()

    def _on_update_stage_progress(self, stage: str, progress: int, update_progress: Callable[[int], None]):
        ri = self.imgtrans_thread.recent_finished_index(progress)
        if stage in shared.pbar:
            shared.pbar[stage].update(1)
        progress = int(progress / self.imgtrans_thread.num_pages * 100)
        update_progress(progress)
        if ri != self.last_finished_index:
            self.last_finished_index = ri
            self.page_trans_finished.emit(ri)
        if progress == 100:
            self.finishImgtransPipeline()

    def on_update_detect_progress(self, progress: int):
        self._on_update_stage_progress('detect', progress, self.progress_msgbox.updateDetectProgress)

    def on_update_ocr_progress(self, progress: int):
        self._on_update_stage_progress('ocr', progress, self.progress_msgbox.updateOCRProgress)

    def on_update_translate_progress(self, progress: int):
        self._on_update_stage_progress('translate', progress, self.progress_msgbox.updateTranslateProgress)

    def on_update_inpaint_progress(self, progress: int):
        self._on_update_stage_progress('inpaint', progress, self.progress_msgbox.updateInpaintProgress)

    def progress(self):
        progress = {}
        num_pages = self.imgtrans_thread.num_pages
        if cfg_module.enable_detect:
            progress['detect'] = self.imgtrans_thread.detect_counter / num_pages
        if cfg_module.enable_ocr:
            progress['ocr'] = self.imgtrans_thread.ocr_counter / num_pages
        if cfg_module.enable_inpaint:
            progress['inpaint'] = self.imgtrans_thread.inpaint_counter / num_pages
        if cfg_module.enable_translate:
            progress['translate'] = self.imgtrans_thread.translate_counter / num_pages
        return progress

    def proj_finished(self):
        if self.imgtrans_thread.detect_finished() \
            and self.imgtrans_thread.ocr_finished() \
                and self.imgtrans_thread.translate_finished() \
                    and self.imgtrans_thread.inpaint_finished():
            return True
        return False

    def finishImgtransPipeline(self) -> None:
        # Stopped runs finish through the worker shutdown path, not progress.
        if not self.imgtrans_thread.isStopRequested() and self.proj_finished():
            self.imgtrans_thread.page_run_pending = False
            self.progress_msgbox.hide()
            self.imgtrans_pipeline_finished.emit()
    
    def on_imgtrans_thread_stopped(self):
        """线程完成时确保关闭进度对话框"""
        # 线程完成了，直接关闭窗口
        self.progress_msgbox.hide()
        self.imgtrans_pipeline_finished.emit()

    def _select_module(self, module_key: str, module_name: str, valid_modules: List[str]):
        if module_name is None:
            module_name = getattr(cfg_module, module_key)
        if module_name not in valid_modules:
            LOGGER.warning(f'Ignoring invalid {module_key} module selection: {module_name}')
            return

        setattr(cfg_module, module_key, module_name)
        self.module_selection_changed.emit(module_key, module_name)

    def selectTranslator(self, translator: str = None):
        self._select_module('translator', translator, GET_VALID_TRANSLATORS())

    def selectInpainter(self, inpainter: str = None):
        self._select_module('inpainter', inpainter, GET_VALID_INPAINTERS())

    def selectTextDetector(self, textdetector: str = None):
        self._select_module('textdetector', textdetector, GET_VALID_TEXTDETECTORS())

    def selectOCR(self, ocr: str = None):
        self._select_module('ocr', ocr, GET_VALID_OCR())

    def setTranslator(self, translator: str = None):
        if translator is None:
            translator = cfg_module.translator
        if self.translate_thread.isRunning():
            LOGGER.warning('Cancelling a running translation/module preparation thread.')
            self.translate_thread.requestCancelModuleInit()
            return
        self._clear_install_retry_if_standalone_prepare()
        self._show_prepare_dialog(self.translate_thread, translator)
        self.translate_thread.setTranslator(translator)

    def setInpainter(self, inpainter: Optional[str] = None, *, files_only: bool = False) -> None:
        
        if self.block_set_inpainter:
            return
        
        if inpainter is None:
            inpainter =cfg_module.inpainter
        
        if self.inpaint_thread.isRunning():
            self.inpaint_thread.requestCancelModuleInit()
            return

        self._clear_install_retry_if_standalone_prepare()
        self._show_prepare_dialog(self.inpaint_thread, inpainter)
        self.inpaint_thread.setInpainter(inpainter, files_only=files_only)

    def setTextDetector(self, textdetector: str = None):
        if textdetector is None:
            textdetector = cfg_module.textdetector
        if self.textdetect_thread.isRunning():
            LOGGER.warning('Cancelling a running text detection/module preparation thread.')
            self.textdetect_thread.requestCancelModuleInit()
            return
        self._clear_install_retry_if_standalone_prepare()
        self._show_prepare_dialog(self.textdetect_thread, textdetector)
        self.textdetect_thread.setTextDetector(textdetector)

    def setOCR(self, ocr: str = None):
        if ocr is None:
            ocr = cfg_module.ocr
        if self.ocr_thread.isRunning():
            LOGGER.warning('Cancelling a running OCR/module preparation thread.')
            self.ocr_thread.requestCancelModuleInit()
            return
        self._clear_install_retry_if_standalone_prepare()
        self._show_prepare_dialog(self.ocr_thread, ocr)
        self.ocr_thread.setOCR(ocr)

    def on_finish_inpaint(self, inpaint_dict: dict) -> None:
        request = self._canvas_inpaint_request
        if request is not None and inpaint_dict.get('img_key') != request.get('img_key'):
            # A detached worker can already have queued its last notification.
            return
        apply_result = request is not None and self._canvas_inpaint_source_matches(request)
        self._canvas_inpaint_request = None
        if apply_result:
            self.canvas_inpaint_finished.emit(inpaint_dict)
        else:
            reason = 'source pixels or project mask changed' if request is not None else 'page changed or request cancelled'
            LOGGER.info('Draw inpaint result discarded: %s, rectangle=%s', reason, inpaint_dict.get('inpaint_rect'))
            if request is not None:
                self._notify_canvas_inpaint_failed(request, 'source-changed')

    def _notify_canvas_inpaint_failed(self, request: dict, notice_reason: Optional[str] = None) -> None:
        key = request.get('img_key')
        self.canvas_inpaint_request_failed.emit(key)
        self.canvas_inpaint_failed.emit()
        if notice_reason is not None:
            self.canvas_inpaint_unapplied.emit(notice_reason, key)

    def _canvas_inpaint_source_matches(self, request: dict) -> bool:
        source = request['source']
        if source is not self.imgtrans_proj.inpainted_array:
            return False
        rect = request.get('inpaint_rect')
        if rect is not None:
            x1, y1, x2, y2 = rect
            source = source[y1:y2, x1:x2]
        # Undo can change just the stored mask on a uniform background.
        return (np.array_equal(source, request['img'])
                and np.array_equal(self._project_mask_region(rect), request['source_mask']))

    def _project_mask_region(self, rect: Optional[List[int]]) -> Optional[np.ndarray]:
        mask = self.imgtrans_proj.mask_array
        if mask is None or rect is None:
            return mask
        x1, y1, x2, y2 = rect
        return mask[y1:y2, x1:x2]

    def canvas_inpaint(self, inpaint_dict: dict) -> None:
        """Freeze drawing selections until module preparation and the worker finish.

        >>> manager.canvas_inpaint(request)  # doctest: +SKIP
        """
        if self._helper_stuck:
            self._notify_canvas_inpaint_failed(inpaint_dict, 'stuck')
            return
        if self._helper_handoff is not None:
            self._notify_canvas_inpaint_failed(inpaint_dict)
            self.helper_gpu_blocked.emit()
            return
        if self.inference_blocked is not None and self.inference_blocked():
            # The drawing panel restores its tool state on failure.
            self._notify_canvas_inpaint_failed(inpaint_dict)
            return
        draw = pcfg.drawpanel
        use_mask = inpaint_dict.get('use_mask', True)
        LOGGER.info('Draw inpaint submitted: inpainter=%r, rectangle=%s, use_mask=%s',
                    draw.inpainter, inpaint_dict.get('inpaint_rect'), use_mask)
        # The page and drawing selections may change while an older job finishes.
        mask_region = self._project_mask_region(inpaint_dict.get('inpaint_rect'))
        request = {
            **inpaint_dict,
            'source': self.imgtrans_proj.inpainted_array,
            'source_mask': None if mask_region is None else mask_region.copy(),
            'img': inpaint_dict['img'].copy(),
            'mask': inpaint_dict['mask'].copy(),
            'inpainter': draw.inpainter,
            'use_mask': use_mask,
        }
        if draw.inpainter in ISOLATED_CANVAS_INPAINTERS:
            # Freeze at submission, even when another stroke is still ahead of this one.
            params = {
                key: deepcopy(param['value'] if isinstance(param, dict) and 'value' in param else param)
                for key, param in (cfg_module.get_params('inpainter').get(draw.inpainter) or {}).items()
                if not key.startswith('__') and key != 'description'
            }
            request['helper_params'] = params
            request['helper_limits'] = {'load': CANVAS_INPAINT_LOAD_SECONDS,
                                        'inpaint': canvas_inpaint_timeout_seconds(params.get('device'))}
        self._canvas_inpaint_queue.append(request)
        self._continue_canvas_inpaint()

    def _continue_canvas_inpaint(self) -> None:
        if (
            not self._canvas_inpaint_queue
            or self._canvas_inpaint_request is not None
            or self.inpaint_thread.isRunning()
            or self.imgtrans_thread.isRunning()
            or self._pending_prepare_success is not None
            or self._pending_batch_package_success is not None
            or self._helper_job is not None
        ):
            return
        request = self._canvas_inpaint_queue[0]
        if not self._canvas_inpaint_source_matches(request):
            self._fail_pending_canvas_inpaint(request, 'source-changed')
            return
        if self._helper_stuck:
            self._fail_pending_canvas_inpaint(request, 'stuck')
            return
        if self._uses_inpaint_helper(request) and not self._editor_has_drawing_lama():
            self._start_helper_inpaint()
            return
        if self.inpaint_helper.process is not None:
            # This stroke needs a different model in the editor. Resume on exited.
            self._end_helper()
            return
        self._prepare_modules_then(
            [('inpainter', request['inpainter'])],
            self._start_canvas_inpaint,
            partial(self._fail_pending_canvas_inpaint, request),
        )

    def _start_canvas_inpaint(self) -> None:
        # finish_set_module can be delivered before QThread.run() returns.
        # QThread.finished resumes the request if the worker is still busy.
        if (not self._canvas_inpaint_queue or self._canvas_inpaint_request is not None or self.inpaint_thread.isRunning()
                or self.imgtrans_thread.isRunning()):
            return
        request = self._canvas_inpaint_queue[0]
        if not self._canvas_inpaint_source_matches(request):
            self._fail_pending_canvas_inpaint(request, 'source-changed')
            return
        # The page may have changed during preparation. Recheck the current head.
        if (self._uses_inpaint_helper(request) or not self._module_ready('inpainter', request['inpainter'])):
            self._continue_canvas_inpaint()
            return
        inpaint_dict = self._canvas_inpaint_queue.popleft()
        self._canvas_inpaint_request = inpaint_dict
        worker_request = dict(inpaint_dict)
        worker_request.pop('source')
        worker_request.pop('source_mask')
        worker_request.pop('helper_params', None)
        worker_request.pop('helper_limits', None)
        worker_request.pop('inpainter')
        # Native modules may edit their input; keep the comparison snapshot intact.
        worker_request['img'] = inpaint_dict['img'].copy()
        self.inpaint(**worker_request)
        self._canvas_job_returned = self.inpaint_thread.job_returned
        inpainter = self.inpaint_thread.inpainter
        device = inpainter.get_param_value('device') if 'device' in getattr(inpainter, 'params', {}) else None
        self.canvas_job_seconds = canvas_inpaint_timeout_seconds(device)
        self._canvas_job_running = True
        self.canvas_inpaint_timer.start(int(self.canvas_job_seconds * 1000))
        self.canvas_inpaint_busy.emit(True)

    def _end_canvas_job(self) -> None:
        self.canvas_inpaint_timer.stop()
        self._canvas_job_returned = None
        if self._canvas_job_running:
            self._canvas_job_running = False
            self.canvas_inpaint_busy.emit(False)

    def _canvas_job_on_worker(self) -> bool:
        """Whether the drawing inpaint that owns the timeout is still on the worker.

        The thread first loads the model and then runs the stroke. The load
        run's finished notification is queued and can arrive after the stroke
        has started on the same thread; it must not end that stroke's timeout.
        """
        returned = self._canvas_job_returned
        return (self._canvas_job_running and returned is not None and not returned.is_set()
                and self.inpaint_thread.isRunning())

    def _on_inpaint_thread_finished(self) -> None:
        self.canvas_load_timer.stop()
        # A stroke in the helper process owns the timeout and busy state itself;
        # the worker thread can finish other work (a model load) meanwhile.
        if self._helper_job is None and not self._canvas_job_on_worker():
            self._end_canvas_job()
        self._unload_if_deferred()
        self._continue_canvas_inpaint()

    def _uses_inpaint_helper(self, request: dict) -> bool:
        """Whether this drawing request runs in the helper process.

        The editor prepares any missing files and packages. Once ready, even
        the first stroke loads and uses LaMa exclusively in the helper.
        """
        name = request['inpainter']
        if name not in ISOLATED_CANVAS_INPAINTERS:
            return False
        if name not in self._helper_ready_modules:
            spec = INPAINTERS.get_spec(name)
            if (spec is None or not module_files_present(spec)
                    or self._missing_module_requirements_for_modules([('inpainter', name)])):
                return False
            self._helper_ready_modules.add(name)
        return True

    def _editor_has_drawing_lama(self) -> bool:
        module = self.inpainter
        return module is not None and module.name in ISOLATED_CANVAS_INPAINTERS and module.all_model_loaded()

    def _start_helper_inpaint(self) -> None:
        if self.inpaint_helper.ending:
            # The last process is still going away; _on_helper_exited continues from here.
            return
        request = self._canvas_inpaint_queue.popleft()
        self._canvas_inpaint_request = request
        self._helper_job = {'request': request, 'attempt': 1}
        self._send_helper_job()
        self._canvas_job_running = True
        self.canvas_inpaint_busy.emit(True)

    def _send_helper_job(self) -> None:
        job = self._helper_job
        request = job['request']
        name = request['inpainter']
        # Alpha preservation and undo metadata share the actual edited area (as InpaintThread._inpaint).
        job['mask'] = request['mask'] if request['use_mask'] else np.full_like(request['mask'], 255)
        job['step'] = 'starting'
        job['started'] = time.monotonic()
        LOGGER.info('Draw inpaint sent to the helper process: inpainter=%r, rectangle=%s, attempt=%s',
                    name, request.get('inpaint_rect'), job['attempt'])
        job['id'] = self.inpaint_helper.request(
            name, request['helper_params'], request['img'], job['mask'], request['helper_limits'])
        # Starting the process and loading the model get the load limit; the
        # inference limit starts when the helper reports that step.
        self.canvas_job_seconds = request['helper_limits']['load']
        self.canvas_inpaint_timer.start(int(self.canvas_job_seconds * 1000))

    def _current_helper_job(self, ident: int) -> Optional[dict]:
        job = self._helper_job
        return job if job is not None and job.get('id') == ident else None

    def _on_helper_step(self, ident: int, step: str) -> None:
        job = self._current_helper_job(ident)
        if job is None:
            return
        job['step'] = step
        if step == 'inpainting':
            self.canvas_job_seconds = job['request']['helper_limits']['inpaint']
            self.canvas_inpaint_timer.start(int(self.canvas_job_seconds * 1000))

    def _on_helper_result(self, ident: int, inpainted: np.ndarray) -> None:
        job = self._current_helper_job(ident)
        if job is None:
            return
        request = job['request']
        LOGGER.info('Draw inpaint completed in the helper process: rectangle=%s, attempt=%s, elapsed=%.3fs',
                    request.get('inpaint_rect'), job['attempt'], time.monotonic() - job['started'])
        self._end_helper_job()
        # As for a worker's result: applied only if the request is still the
        # current one and its source pixels are unchanged, discarded otherwise.
        self.on_finish_inpaint({
            'inpainted': inpainted,
            'img': request['img'],
            'mask': job['mask'],
            'img_key': request.get('img_key'),
            'inpaint_rect': request.get('inpaint_rect'),
        })
        self._after_helper_job()

    def _on_helper_error(self, ident: int, message: str) -> None:
        job = self._current_helper_job(ident)
        if job is None:
            return
        # The helper answered, so it is kept; its traceback is in the log (inpaint helper: ...).
        LOGGER.error('Draw inpaint failed in the helper process: %s', message)
        current = self._canvas_inpaint_request is job['request']
        self._fail_helper_job(None)
        if current:
            create_error_dialog(RuntimeError(message), self.tr('Inpainting Failed.'), 'InpaintFailed')

    def _on_helper_timeout(self) -> None:
        """End the helper whose stroke gave no result in time; ``_on_helper_exited`` decides what follows."""
        job = self._helper_job
        LOGGER.warning(
            'Draw inpaint gave no result after %ss at step %r (attempt %s, %.1fs since it was sent); '
            'ending the helper process, rectangle=%s\nhelper output:\n%s',
            self.canvas_job_seconds, job['step'], job['attempt'], time.monotonic() - job['started'],
            job['request'].get('inpaint_rect'), '\n'.join(self.inpaint_helper.recent_output))
        self._end_helper()

    def _end_helper(self) -> None:
        if self.inpaint_helper.process is None:
            return
        if not self._helper_stuck and not self.helper_exit_timer.isActive():
            self.helper_exit_timer.start(int(HELPER_EXIT_SECONDS * 1000))
        if not self.inpaint_helper.ending:
            self.inpaint_helper.kill()

    def _on_helper_exited(self) -> None:
        self.helper_exit_timer.stop()
        self._helper_stuck = False
        if self._helper_handoff is not None:
            (resume, _, _), self._helper_handoff = self._helper_handoff, None
            resume()
            return
        job = self._helper_job
        if job is None:
            # An idle helper was ended, or one that had been stuck is gone at last.
            self._continue_canvas_inpaint()
            return
        # The process is gone with the stroke unanswered: ended after a timeout, or it crashed.
        request = job['request']
        if (job['attempt'] == 1 and self._canvas_inpaint_request is request
                and self._canvas_inpaint_source_matches(request)):
            # Same page, and nothing under the stroke was undone or edited: once more, in a new process.
            job['attempt'] = 2
            self._send_helper_job()
            self.canvas_inpaint_retrying.emit()
            return
        if job['attempt'] > 1:
            LOGGER.warning('Draw inpaint given up: the second helper process ended without a result as well.')
            self._fail_helper_job('retry-failed')
        else:
            LOGGER.info('Draw inpaint not run again: the page or the area under the stroke changed.')
            self._fail_helper_job('changed')

    def _on_helper_exit_unconfirmed(self) -> None:
        LOGGER.error('The drawing inpaint helper process is still not gone %ss after it was ended.',
                     HELPER_EXIT_SECONDS)
        self._helper_stuck = True
        if self._helper_handoff is not None:
            (_, blocked, _), self._helper_handoff = self._helper_handoff, None
            blocked()
        if self._helper_job is not None:
            self._fail_helper_job('stuck')
        elif self._canvas_inpaint_queue:
            self._fail_pending_canvas_inpaint(self._canvas_inpaint_queue[0], 'stuck')

    def _end_helper_job(self) -> None:
        self._helper_job = None
        self._end_canvas_job()

    def _fail_helper_job(self, reason: Optional[str]) -> None:
        """Give up the helper's stroke; ``reason`` is reported unless the user already left its page."""
        request = self._helper_job['request']
        self._end_helper_job()
        if self._canvas_inpaint_request is request:
            self._canvas_inpaint_request = None
            self._notify_canvas_inpaint_failed(request, reason)
        self._after_helper_job()

    def _after_helper_job(self) -> None:
        self._unload_if_deferred()
        self._continue_canvas_inpaint()

    def close_inpaint_helper(self) -> None:
        """End the helper process as the window closes; a stroke still in it is dropped."""
        self._helper_handoff = None
        self._canvas_inpaint_queue.clear()
        self._helper_job = None
        self.canvas_inpaint_timer.stop()
        process = self.inpaint_helper.process
        if process is None:
            return
        self._end_helper()
        if not process.waitForFinished(2000):
            # Destroying its QProcess would wait for it again; leave without cleanup (launch.main).
            LOGGER.warning('The drawing inpaint helper process did not end in time; exiting without cleanup.')
            ABANDONED_GPU_WORK.set()

    def _on_canvas_inpaint_timeout(self) -> None:
        """Give up a drawing inpaint that never returned and continue on a fresh worker."""
        if self._helper_job is not None:
            self._on_helper_timeout()
            return
        thread = self.inpaint_thread
        if not self._canvas_job_running or not thread.isRunning():
            return
        request = self._canvas_inpaint_request
        # The step and stacks show whether it hung loading the model, waiting
        # for the model-loading lock, in inference or copying the result back.
        LOGGER.warning('Draw inpaint timed out after %ss at step %r; giving up the worker, rectangle=%s\n%s',
                       self.canvas_job_seconds, thread.step, request.get('inpaint_rect') if request else None,
                       thread_stacks(thread.worker_ident))
        self._canvas_inpaint_request = None
        self._give_up_inpaint_thread()
        seconds = self.canvas_job_seconds
        self._end_canvas_job()
        if request is not None:
            self._notify_canvas_inpaint_failed(request)
            self.canvas_inpaint_timed_out.emit(seconds, request.get('img_key'))
        self._unload_if_deferred()
        # A page run that waited for this worker prepares its inpainter on the fresh one.
        self._continue_pending_prepare()
        self._continue_canvas_inpaint()

    def _on_canvas_load_timeout(self) -> None:
        """Give up a drawing inpainter whose model never finished loading.

        The pending stroke fails and the modal prepare dialog closes, so the
        window can be used, saved and closed again. Model loading is serialized
        by one lock, so a load stuck inside it blocks every later load: the
        notice asks for a restart instead of another try, and until the stuck
        load returns nothing that needs a model load is started (see
        ``_model_load_stuck``).
        """
        thread = self.inpaint_thread
        if not thread.isRunning():
            return
        LOGGER.warning('Draw inpaint model was not ready after %ss at step %r; giving up the worker\n%s',
                       CANVAS_INPAINT_LOAD_SECONDS, thread.step, thread_stacks(thread.worker_ident))
        # Should the load return after all, _set_module drops the model instead of keeping it.
        thread.requestCancelModuleInit()
        thread.load_given_up = True
        self._give_up_inpaint_thread()
        if self._preparing_thread is thread:
            if not shared.HEADLESS:
                self.prepare_msgbox.done(0)
            self._preparing_thread = None
        if self._pending_prepare_success == self._start_canvas_inpaint:
            self._finish_pending_prepare_failure()
        self.canvas_inpaint_load_timed_out.emit(CANVAS_INPAINT_LOAD_SECONDS)
        self._unload_if_deferred()
        self._continue_canvas_inpaint()

    def _give_up_inpaint_thread(self) -> None:
        """Detach the inpaint worker that never returned and continue on a fresh one.

        Native code cannot be interrupted safely, so the worker keeps running:
        its late result is ignored, the next request loads the inpainter again
        on a new thread, and the old one is released when it returns.
        """
        thread = self.inpaint_thread
        if thread.pipeline_stop_event is not None:
            # Online inpainters stop at their next check; native ones simply finish later.
            thread.pipeline_stop_event.set()
        self._disconnect_inpaint_thread(thread)
        thread.finished.connect(self._on_abandoned_inpaint_thread_finished)
        self._abandoned_inpaint_threads.append(thread)
        ABANDONED_GPU_WORK.set()
        self.inpaint_thread = InpaintThread()
        self._connect_inpaint_thread(self.inpaint_thread)
        self.imgtrans_thread.inpaint_thread = self.inpaint_thread
        if thread.isFinished():
            # It returned while the timeout was being reported: its finished
            # signal went to the slots just disconnected and will not come again.
            self._release_abandoned_inpaint_thread(thread)

    def _on_abandoned_inpaint_thread_finished(self) -> None:
        self._release_abandoned_inpaint_thread(self.sender())

    def _release_abandoned_inpaint_thread(self, thread: InpaintThread) -> None:
        if thread not in self._abandoned_inpaint_threads:
            return
        self._abandoned_inpaint_threads.remove(thread)
        if not self._abandoned_inpaint_threads:
            ABANDONED_GPU_WORK.clear()
        LOGGER.info('A timed-out draw inpaint worker returned; its model is released.')
        module, thread.module = thread.module, None
        thread._discard_module_instance(module, empty_cache=False)
        thread.deleteLater()
        # Its model, here or dropped by the worker itself, is still in the CUDA
        # cache. Handing the cache back waits for every job on the device, so do
        # it here only when nothing else uses the GPU; otherwise the next unload does.
        self._cache_release_due = True
        if (not ABANDONED_GPU_WORK.is_set()
                and not self.imgtrans_thread.isRunning() and not self._module_preparation_running()):
            self._cache_release_due = False
            soft_empty_cache()

    def _fail_pending_canvas_inpaint(self, request: dict, reason: Optional[str] = None) -> None:
        # A preparation failure from a previous page must never pop this page's first stroke.
        if self._canvas_inpaint_queue and self._canvas_inpaint_queue[0] is request:
            self._canvas_inpaint_queue.popleft()
            LOGGER.debug('Draw inpaint queued request discarded: %s; inpainter=%r, rectangle=%s',
                         reason or 'preparation failed or cancelled', request['inpainter'], request.get('inpaint_rect'))
            self._notify_canvas_inpaint_failed(request, reason)
        if self._canvas_inpaint_queue:
            # Let the previous dialog close and yield between consecutive rejected strokes.
            QTimer.singleShot(0, self._continue_canvas_inpaint)
        else:
            self._unload_if_deferred()

    def on_canvas_inpaint_failed(self, img_key: Optional[str]) -> None:
        request = self._canvas_inpaint_request
        if request is not None and request.get('img_key') == img_key:
            self._canvas_inpaint_request = None
            self._notify_canvas_inpaint_failed(request)
    
    def moduleParams(self, module_key: str, module_name: str) -> dict:
        params = cfg_module.get_params(module_key).get(module_name)
        if params and module_name == 'LLMTranslator':
            # Keep legacy throttles on disk, with no inactive controls in the editor.
            hidden = {'delay', 'max requests per minute'}
            proxy = params.get('proxy')
            if not (proxy.get('value') if isinstance(proxy, dict) else proxy):
                hidden.add('proxy')
            return {k: v for k, v in params.items() if k not in hidden}
        return params

    def moduleRuntimeActionsEnabled(
        self,
        module_key: str,
        module_name: str,
    ) -> bool:
        active_module = self._active_module(module_key)
        return active_module is not None and active_module.name == module_name

    def _active_module(self, module_key: str):
        return {
            'translator': self.translator,
            'inpainter': self.inpainter,
            'textdetector': self.textdetector,
            'ocr': self.ocr,
        }[module_key]

    def onModuleParamEdited(
        self,
        module_key: str,
        module_name: str,
        param_key: str,
        param_content: dict,
    ) -> None:
        active_module = self._active_module(module_key)
        if active_module is not None and active_module.name == module_name:
            self.updateModuleSetupParam(active_module, param_key, param_content)
            cfg_module.get_params(module_key)[module_name] = active_module.params
            return
        self.updateStoredModuleSetupParam(module_key, module_name, param_key, param_content)

    def updateStoredModuleSetupParam(self, module_key: str, module_name: str, param_key: str, param_content: dict):
        if param_content.get('flush', False):
            return

        module_params = cfg_module.get_params(module_key).get(module_name)
        if module_params is None or param_key not in module_params:
            return

        param_value = param_content['content']
        if param_content.get('select_path', False):
            dialog = QFileDialog()
            f = module_params[param_key].get('path_filter', None)
            param_value = dialog.getOpenFileUrl(self.parent(), filter=f)[0].toLocalFile()
            if not osp.exists(param_value):
                return
            param_widget: ParamComboBox = param_content['widget']
            param_widget.setCurrentText(param_value)

        self.updateParamDictValue(module_params, param_key, param_value)

    def updateParamDictValue(self, params: dict, param_key: str, param_value, convert_dtype=True):
        p = params[param_key]
        if isinstance(p, dict):
            if convert_dtype:
                try:
                    val_type = p.get('data_type', type(p['value']))
                    param_value = val_type(param_value)
                except ValueError:
                    dtype = type(p['value'])
                    LOGGER.warning(f'Invalid param value {param_value} for defined dtype: {dtype}')
                    return
            p['value'] = param_value
        else:
            if convert_dtype:
                try:
                    param_value = type(p)(param_value)
                except ValueError:
                    LOGGER.warning(f'Invalid param value {param_value} for defined dtype: {type(p)}, revert to original value {p}')
                    return
            params[param_key] = param_value

    def updateModuleSetupParam(self, 
                               module: Union[InpainterBase, BaseTranslator],
                               param_key: str, param_content: dict):
            
        if param_content.get('flush', False):
            param_widget: ParamComboBox = param_content['widget']
            param_widget.blockSignals(True)
            current_item = param_widget.currentText()
            param_widget.clear()
            param_widget.addItems(module.flush(param_key))
            param_widget.setCurrentText(current_item)
            param_widget.blockSignals(False)
        elif param_content.get('select_path', False):
            dialog = QFileDialog()
            f = module.params[param_key].get('path_filter', None)
            p = dialog.getOpenFileUrl(self.parent(), filter=f)[0].toLocalFile()
            if osp.exists(p):
                param_widget: ParamComboBox = param_content['widget']
                param_widget.setCurrentText(p)
        else:
            module.updateParam(param_key, param_content['content'])

    def handle_page_changed(self) -> None:
        self._helper_page_revision += 1
        if self._canvas_inpaint_queue:
            LOGGER.info('Page changed; discarding %d queued drawing strokes.', len(self._canvas_inpaint_queue))
        if self._canvas_inpaint_request is not None:
            LOGGER.info('Draw inpaint cancellation requested: page changed.')
        self._canvas_inpaint_queue.clear()
        self._canvas_inpaint_request = None
        if not self.imgtrans_thread.isRunning():
            # Killing a QThread inside native model inference can abort the
            # process. Let it finish, discard its result, then run the next page.
            if self.inpaint_thread.pipeline_stop_event is not None:
                self.inpaint_thread.pipeline_stop_event.set()
