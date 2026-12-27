from . import moe_epilogue as _impl
from .moe_epilogue import *

build_w4b_stage = _impl.build_moe_epilogue_stage
compile_w4b_standalone = _impl.compile_moe_epilogue_standalone
__getattr__ = _impl.__getattribute__
