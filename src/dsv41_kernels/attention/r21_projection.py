from . import qkv_swa_mla as _impl
from .qkv_swa_mla import *

build_r21_projection_stage = _impl.build_qkv_swa_mla_stage
r21_projection_tensor_specs = _impl.qkv_swa_mla_tensor_specs
__getattr__ = _impl.__getattribute__
