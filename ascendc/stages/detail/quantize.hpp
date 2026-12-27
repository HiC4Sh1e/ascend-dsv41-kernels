#pragma once

template <uint16_t kOff16, uint16_t kMin16>
__simd_callee__ __forceinline__ void bf16_b32_scales(vector_bfloat16_t rb0, vector_bfloat16_t z_bf,
                                                     vector_uint16_t v_7fff, vector_uint16_t v254_16,
                                                     vector_uint16_t idx_b32, vector_bool m16, vector_uint16_t &p16_out,
                                                     vector_float &iu0, vector_float &iu1) {
    vector_uint16_t mag, dbmax, db_ev, db_od, b32, e16, inv16, e_ev, e_od;
    asc_and(mag, reinterpret_cast<vector_uint16_t &>(rb0), v_7fff, m16);
    asc_reduce_max_datablock(dbmax, mag, m16); // dbmax[0..7] = max of 8 x 16-elem blocks
    asc_deintlv(db_ev, db_od, dbmax, dbmax);
    asc_max(b32, db_ev, db_od, m16); // b32[0..3] = 4 x 32-elem block maxima
    asc_max_scalar(e16, b32, kMin16, m16);
    asc_add_scalar(e16, e16, static_cast<uint16_t>(0u - kOff16), m16);
    e16 = asc_shiftright_scalar(e16, static_cast<uint16_t>(7u), m16);
    asc_min_scalar(e16, e16, static_cast<uint16_t>(254u), m16);
    asc_sub(inv16, v254_16, e16, m16);
    inv16 = asc_shiftleft_scalar(inv16, static_cast<uint16_t>(7u), m16);
    asc_gather(inv16, inv16, idx_b32);
    asc_intlv(reinterpret_cast<vector_bfloat16_t &>(iu0), reinterpret_cast<vector_bfloat16_t &>(iu1), z_bf,
              reinterpret_cast<vector_bfloat16_t &>(inv16));
    asc_deintlv(e_ev, e_od, e16, e16); // e_ev[0..1]={e0,e2}, e_od[0..1]={e1,e3}
    e_od = asc_shiftleft_scalar(e_od, static_cast<uint16_t>(8u), m16);
    asc_or(p16_out, e_ev, e_od, m16); // p16_out[0]=e0|(e1<<8), p16_out[1]=e2|(e3<<8)
}
