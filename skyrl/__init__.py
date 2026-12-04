__version__ = "0.6.0.dev0"

# Cleanly fix any container _NoopPatchFinder stub modules whose __getattr__ intercepts
# dunder attributes like __file__ (returning a callable instead of raising AttributeError),
# which breaks Python 3.14 inspect.getmodule() during torch.library.custom_op registration.
import sys as _sys


def _sanitize_noop_modules() -> None:
    for _m in list(_sys.modules.values()):
        if _m is None:
            continue
        _f = getattr(_m, "__file__", None)
        if _f is not None and not isinstance(_f, str):
            try:
                _m.__dict__["__file__"] = None
            except Exception:
                pass
    for _finder in list(_sys.meta_path):
        if type(_finder).__name__ == "_NoopPatchFinder" and not getattr(_finder, "_dunder_patched", False):
            _orig_exec = getattr(_finder, "exec_module", None)
            if callable(_orig_exec):
                def _wrapped_exec(module, _orig=_orig_exec):
                    _orig(module)
                    _ga = module.__dict__.get("__getattr__")
                    if callable(_ga):
                        def _safe_ga(name, _inner=_ga):
                            if name.startswith("__") and name.endswith("__"):
                                raise AttributeError(name)
                            return _inner(name)
                        module.__dict__["__getattr__"] = _safe_ga
                    module.__dict__["__file__"] = None
                _finder.exec_module = _wrapped_exec
                _finder._dunder_patched = True


_sanitize_noop_modules()


try:
    from transformers.dynamic_module_utils import init_hf_modules as _init_hf_modules
    _init_hf_modules()
except Exception:
    pass
