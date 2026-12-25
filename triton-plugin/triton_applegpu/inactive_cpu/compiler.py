"""Defines the compiler of the inactive "cpu" backend (see __init__.py)."""

from triton.backends.compiler import BaseBackend


class InactiveBackend(BaseBackend):
    """Supports no target, since Triton asks every backend's compiler when it
    picks the backend for a launch. Its other methods raise, because Triton
    never compiles with a backend that supports no target."""

    @staticmethod
    def supports_target(target):
        return False

    def hash(self):
        raise NotImplementedError("the inactive cpu backend compiles nothing")

    def parse_options(self, options):
        raise NotImplementedError("the inactive cpu backend compiles nothing")

    def add_stages(self, stages, options, language):
        raise NotImplementedError("the inactive cpu backend compiles nothing")

    def load_dialects(self, context):
        raise NotImplementedError("the inactive cpu backend compiles nothing")

    def get_module_map(self):
        raise NotImplementedError("the inactive cpu backend compiles nothing")
