// SPDX-License-Identifier: Apache-2.0
#include <acl/acl_rt.h>

asm(".pushsection .rodata\n"
    ".balign 64\n"
    "resident_start:\n"
    ".incbin \"build/resident_verify.o\"\n"
    "resident_end:\n"
    ".popsection\n");
extern "C" const unsigned char resident_start[], resident_end[];

struct ResidentKernel {
    aclrtBinHandle binary;
    aclrtFuncHandle function;
};

extern "C" int dsv41_resident_load(ResidentKernel* kernel) {
    auto rc = aclrtBinaryLoadFromData(resident_start, resident_end - resident_start, nullptr, &kernel->binary);
    if (rc != ACL_SUCCESS) return rc;
    rc = aclrtBinaryGetFunction(kernel->binary, "resident_layers_16x_m6_head_kernel", &kernel->function);
    if (rc != ACL_SUCCESS) aclrtBinaryUnLoad(kernel->binary);
    return rc;
}

extern "C" int dsv41_resident_verify(ResidentKernel* kernel, aclrtStream stream, void* packet, size_t bytes) {
    if (bytes != 552) return ACL_ERROR_INVALID_PARAM;
    return aclrtLaunchKernelWithHostArgs(kernel->function, 32, stream, nullptr, packet, bytes, nullptr, 0);
}

extern "C" int dsv41_resident_unload(ResidentKernel* kernel) {
    return aclrtBinaryUnLoad(kernel->binary);
}
