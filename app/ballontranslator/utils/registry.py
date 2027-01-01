# Copyright (c) OpenMMLab. All rights reserved.
# Apache-2.0. Adapted for BallonsTranslator and Crimson Comics. See THIRD_PARTY.md.
# modified from https://github.com/open-mmlab/mmcv/blob/master/mmcv/utils/registry.py

import importlib
import inspect
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from .portable_models import is_portable


class LazyModuleError(Exception):
    pass


@dataclass
class ModuleSpec:
    """Static module metadata used by the UI before importing heavy modules.

    Example:
        >>> class DemoModule:
        ...     pass
        >>> spec = ModuleSpec(
        ...     key='demo',
        ...     import_path='unused',
        ...     class_name='DemoModule',
        ...     params={'device': {'value': 'cpu'}},
        ...     resolved_class=DemoModule,
        ... )
        >>> spec.resolve() is DemoModule
        True
        >>> copied = spec.params_copy()
        >>> copied == spec.params
        True
        >>> copied is spec.params
        False
    """

    key: str
    import_path: str
    class_name: str
    module_type: str = ''
    params: Dict = None
    download_file_list: List = None
    download_file_on_load: bool = False
    dependencies: List[str] = field(default_factory=list)
    supported_src_list: List[str] = None
    supported_tgt_list: List[str] = None
    available: bool = True
    availability_error: str = ''
    resolved_class: type = None
    metadata_warnings: List[str] = field(default_factory=list)

    def resolve(self):
        # Import the concrete module only after the user selects it.
        if self.resolved_class is not None:
            return self.resolved_class
        if not self.available:
            raise LazyModuleError(self.availability_error or f'{self.key} is not available on this platform.')
        try:
            module = importlib.import_module(self.import_path)
            self.resolved_class = getattr(module, self.class_name)
            setattr(self.resolved_class, '_module_spec', self)
            return self.resolved_class
        except ModuleNotFoundError as e:
            missing = e.name or str(e)
            raise LazyModuleError(
                f'Module "{self.key}" requires Python package "{missing}". '
                f'Install the dependency before selecting this module.'
            ) from e
        except Exception as e:
            raise LazyModuleError(f'Failed to import module "{self.key}" from {self.import_path}: {e}') from e

    def params_copy(self):
        return deepcopy(self.params)

    @property
    def name(self):
        return self.key


class Registry:
    """Map exact configuration keys to lazy specs or imported classes.

    >>> models = Registry('models')
    >>> @models.register_module('example.v1')
    ... class Example:
    ...     pass
    >>> models.get('example.v1') is Example
    True
    >>> models.get('missing.v1') is None
    True
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self.portable_keys: tuple[str, ...] = ()
        self._module_dict: dict[str, ModuleSpec | type] = {}

    def __len__(self):
        return len(self.module_dict)

    def __contains__(self, key):
        return self.get(key) is not None

    def __repr__(self):
        format_str = self.__class__.__name__ + \
                     f'(name={self._name}, ' \
                     f'items={self._module_dict})'
        return format_str

    @property
    def name(self) -> str:
        return self._name

    @property
    def module_dict(self) -> dict:
        # Keep all upstream registrations intact. Importing LaMa, for example,
        # also registers other inpainters from the same Python file.
        if self.portable_keys and is_portable():
            return {k: self._module_dict[k] for k in self.portable_keys if k in self._module_dict}
        return self._module_dict

    def get(self, key: str) -> ModuleSpec | type | None:
        if self.portable_keys and is_portable() and key not in self.portable_keys:
            return None
        return self._module_dict.get(key)

    def _register_module(self, module_class, module_name=None, force=False):
        if not inspect.isclass(module_class):
            raise TypeError('module must be a class, '
                            f'but got {type(module_class)}')

        if module_name is None:
            module_name = module_class.__name__
        if isinstance(module_name, str):
            module_name = [module_name]
            
        for name in module_name:
            existing = self._module_dict.get(name)
            if isinstance(existing, ModuleSpec):
                # A lazy spec can be replaced by the real class after import.
                existing.resolved_class = module_class
                setattr(module_class, '_module_spec', existing)
                self._module_dict[name] = module_class
                continue
            if not force and name in self._module_dict:
                raise KeyError(f'{name} is already registered '
                               f'in {self.name}')
            self._module_dict[name] = module_class

    def register_lazy_module(self, spec: ModuleSpec, force=False):
        if not isinstance(spec, ModuleSpec):
            raise TypeError(f'spec must be a ModuleSpec, but got {type(spec)}')
        existing = self._module_dict.get(spec.key)
        if not force and existing is not None:
            if isinstance(existing, ModuleSpec) and existing.import_path == spec.import_path and existing.class_name == spec.class_name:
                return spec
            if inspect.isclass(existing) and existing.__name__ == spec.class_name:
                spec.resolved_class = existing
                setattr(existing, '_module_spec', spec)
                return spec
            raise KeyError(f'{spec.key} is already registered in {self.name}')
        self._module_dict[spec.key] = spec
        return spec

    def resolve_module(self, key):
        module = self.get(key)
        if module is None and self.portable_keys and is_portable():
            raise LazyModuleError(f'便携版不支持模块 {key}，请使用随包的本机模块。')
        if isinstance(module, ModuleSpec):
            # Keep the resolved class cached so later access is normal registry use.
            resolved = module.resolve()
            self._module_dict[key] = resolved
            return resolved
        return module

    def get_spec(self, key):
        module = self.get(key)
        if isinstance(module, ModuleSpec):
            return module
        if inspect.isclass(module):
            spec = getattr(module, '_module_spec', None)
            if isinstance(spec, ModuleSpec):
                spec.resolved_class = module
                return spec
            return ModuleSpec(
                key=key,
                import_path=module.__module__,
                class_name=module.__name__,
                params=deepcopy(getattr(module, 'params', None)),
                download_file_list=deepcopy(getattr(module, 'download_file_list', None)),
                download_file_on_load=getattr(module, 'download_file_on_load', False),
                dependencies=deepcopy(getattr(module, 'dependencies', [])),
                metadata_warnings=[],
                resolved_class=module,
            )
        return None

    def register_module(
        self, name: str | type | None = None, force: bool = False, module: type | None = None,
    ) -> type | Callable[[type], type]:
        """Register directly or return a decorator, retaining bare class registration.

        >>> models = Registry('models')
        >>> class Example:
        ...     pass
        >>> models.register_module(module=Example) is models['Example']
        True
        """
        if not isinstance(force, bool):
            raise TypeError(f'force must be a boolean, but got {type(force)}')
        if isinstance(name, type):
            warnings.warn(
                'The old API of register_module(module, force=False) '
                'is deprecated and will be removed, please use the new API '
                'register_module(name=None, force=False, module=None) instead.',
                DeprecationWarning, stacklevel=2)
            module, name = name, None
        if name is not None and not isinstance(name, str):
            raise TypeError(f'name must be None or a string, but got {type(name)}')

        def register(cls: type) -> type:
            self._register_module(cls, module_name=name, force=force)
            return cls

        return register if module is None else register(module)

    def __getitem__(self, key: str):
        return self.get(key)
