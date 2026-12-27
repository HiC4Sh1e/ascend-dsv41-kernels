from . import attention_epilogue as _impl
from .attention_epilogue import *

build_w4a_stage = _impl.build_attention_epilogue_stage
w4a_tensor_specs = _impl.attention_epilogue_tensor_specs
__getattr__ = _impl.__getattribute__
