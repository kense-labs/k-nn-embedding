namespace nn_embedding;

import std;
import math;
import .internal.nn_embedding_core;

struct EmbedVec {
    ok:   bool   = false,
    rc:   i64    = 0,
    dim:  i64    = 0,
    norm: f64    = 0.0,
    vec:  f64[8] = [0.0; 8],
}

inline fn embedding_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    if rc == 1 { return "invalid vocab or embedding dimensions"; }
    return "token_id out of vocabulary bounds";
}

inline fn lookup_vector(table: const f64[:], vocab: i64, dim: i64, token_id: i64) -> EmbedVec {
    if vocab < 1 || dim < 1 || dim > 8 || table.len != vocab * dim {
        return EmbedVec { ok: false, rc: 1, .. };
    }
    if token_id < 0 || token_id >= vocab {
        return EmbedVec { ok: false, rc: 2, .. };
    }
    var out = EmbedVec { ok: true, rc: 0, dim: dim, .. };
    for d in 0..dim {
        out.vec[d] = table[token_id * dim + d];
    }
    out.norm = nn_embedding_core::vec_l2(out.vec[..], dim);
    return out;
}
