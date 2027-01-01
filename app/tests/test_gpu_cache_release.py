"""Releasing the CUDA cache must not wait on a drawing inpaint the editor gave up on."""
import unittest
from unittest import mock

from ballontranslator.modules import base


class SoftEmptyCacheTests(unittest.TestCase):

    def test_device_wait_is_skipped_while_abandoned_work_may_run(self) -> None:
        torch = mock.Mock()
        with mock.patch.object(base, '_TORCH', torch), mock.patch.object(base, 'DEFAULT_DEVICE', 'cuda'):
            base.ABANDONED_GPU_WORK.set()
            try:
                base.soft_empty_cache()
            finally:
                base.ABANDONED_GPU_WORK.clear()
            torch.cuda.synchronize.assert_not_called()
            torch.cuda.empty_cache.assert_not_called()
            torch.cuda.ipc_collect.assert_not_called()

            base.soft_empty_cache()
            torch.cuda.synchronize.assert_called_once()
            torch.cuda.empty_cache.assert_called_once()
            torch.cuda.ipc_collect.assert_called_once()


if __name__ == '__main__':
    unittest.main()
