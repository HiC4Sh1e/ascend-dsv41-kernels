// SPDX-License-Identifier: Apache-2.0
#include <acl/acl.h>
#include <cstddef>

#define DSV41_EMBED_BIN(name, path)            \
    ".balign 64\n"                            \
    ".hidden " #name "_start\n"               \
    ".globl " #name "_start\n"                \
    #name "_start:\n"                         \
    ".incbin \"" path "\"\n"                \
    #name "_end:\n"                           \
    ".balign 8\n"                             \
    ".hidden " #name "_size\n"                \
    ".globl " #name "_size\n"                 \
    #name "_size: .quad " #name "_end - " #name "_start\n"

asm(".pushsection .rodata\n"
    DSV41_EMBED_BIN(verify_w4a4_m6, "build/resident_verify_w4a4_m6.o")
    DSV41_EMBED_BIN(verify_w4a4_m8, "build/resident_verify_w4a4_m8.o")
    DSV41_EMBED_BIN(verify_w4a8_m6, "build/resident_verify_w4a8_m6.o")
    DSV41_EMBED_BIN(verify_w4a8_m8, "build/resident_verify_w4a8_m8.o")
    DSV41_EMBED_BIN(prefill_w4a8,   "build/prefill_w4a8.o")
    ".popsection\n");

extern "C" __attribute__((visibility("hidden"))) const unsigned char
    verify_w4a4_m6_start[], verify_w4a4_m8_start[],
    verify_w4a8_m6_start[], verify_w4a8_m8_start[],
    prefill_w4a8_start[];
extern "C" __attribute__((visibility("hidden"))) const size_t
    verify_w4a4_m6_size, verify_w4a4_m8_size,
    verify_w4a8_m6_size, verify_w4a8_m8_size,
    prefill_w4a8_size;

struct ResidentKernel {
    aclrtBinHandle binary;
    aclrtFuncHandle function;
};

static int load_embedded(ResidentKernel* kernel, const unsigned char* data, size_t size, const char* fn) {
    aclError rc = aclrtBinaryLoadFromData(data, size, nullptr, &kernel->binary);
    if (rc != ACL_SUCCESS) return rc;
    rc = aclrtBinaryGetFunction(kernel->binary, fn, &kernel->function);
    if (rc != ACL_SUCCESS) aclrtBinaryUnLoad(kernel->binary);
    return rc;
}

extern "C" int dsv41_resident_load_mode(ResidentKernel* kernel, int m, int w4a8) {
    if (m == 6) {
        return w4a8
            ? load_embedded(kernel, verify_w4a8_m6_start, verify_w4a8_m6_size, "resident_layers_16x_m6_head_kernel")
            : load_embedded(kernel, verify_w4a4_m6_start, verify_w4a4_m6_size, "resident_layers_16x_m6_head_kernel");
    }
    if (m == 8) {
        return w4a8
            ? load_embedded(kernel, verify_w4a8_m8_start, verify_w4a8_m8_size, "resident_layers_16x_m8_head_kernel")
            : load_embedded(kernel, verify_w4a4_m8_start, verify_w4a4_m8_size, "resident_layers_16x_m8_head_kernel");
    }
    return ACL_ERROR_INVALID_PARAM;
}

extern "C" int dsv41_resident_load_m(ResidentKernel* kernel, int m) {
    return dsv41_resident_load_mode(kernel, m, 0);
}

extern "C" int dsv41_resident_load(ResidentKernel* kernel) {
    return dsv41_resident_load_mode(kernel, 6, 0);
}

extern "C" int dsv41_w4a8_load(ResidentKernel* kernel, int prefill) {
    return prefill
        ? load_embedded(kernel, prefill_w4a8_start, prefill_w4a8_size, "prefill_w4a8")
        : dsv41_resident_load_mode(kernel, 6, 1);
}

extern "C" int dsv41_w4a8_prefill(ResidentKernel* kernel, aclrtStream stream, void* packet, size_t bytes) {
    if (bytes != 88) return ACL_ERROR_INVALID_PARAM;
    return aclrtLaunchKernelWithHostArgs(kernel->function, 32, stream, nullptr, packet, bytes, nullptr, 0);
}

extern "C" int dsv41_resident_verify(ResidentKernel* kernel, aclrtStream stream,
                                     void* packet, size_t bytes) {
    if (bytes != 552) return ACL_ERROR_INVALID_PARAM;
    return aclrtLaunchKernelWithHostArgs(
        kernel->function, 32, stream, nullptr, packet, bytes, nullptr, 0);
}

extern "C" int dsv41_resident_unload(ResidentKernel* kernel) {
    return aclrtBinaryUnLoad(kernel->binary);
}
