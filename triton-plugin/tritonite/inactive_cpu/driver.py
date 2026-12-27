"""Defines the driver of the inactive "cpu" backend (see __init__.py)."""

from triton.backends.driver import DriverBase


class InactiveDriver(DriverBase):
    """Is never active, so Triton never launches through it. Its other methods
    raise, because Triton calls them only on the active driver."""

    @classmethod
    def is_active(cls):
        return False

    def map_python_to_cpp_type(self, ty):
        raise NotImplementedError("the inactive cpu backend launches nothing")

    def get_current_target(self):
        raise NotImplementedError("the inactive cpu backend launches nothing")

    def get_active_torch_device(self):
        raise NotImplementedError("the inactive cpu backend launches nothing")

    def get_benchmarker(self):
        raise NotImplementedError("the inactive cpu backend launches nothing")
