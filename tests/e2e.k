import std;
import math;
import nn_embedding from "..";

fn main() {
    let tbl = [3.0, 4.0, 0.0, 5.0, 1.0, 0.0];
    let r = nn_embedding::lookup_vector(tbl[..], 3, 2, 0);
    assert(r.ok && abs(r.vec[0] - 3.0) < 1.0e-12 && abs(r.norm - 5.0) < 1.0e-12);

    let oob = nn_embedding::lookup_vector(tbl[..], 3, 2, 3);
    assert(!oob.ok && oob.rc == 2);
    assert(nn_embedding::embedding_diagnostic(oob.rc) == "token_id out of vocabulary bounds");

    let b1 = nn_embedding::lookup_vector(tbl[..], 2, 2, 0);
    assert(!b1.ok && b1.rc == 1);
    assert(nn_embedding::embedding_diagnostic(0) == "ok");
    assert(nn_embedding::embedding_diagnostic(1) == "invalid vocab or embedding dimensions");
    print("E2E OK");
}
