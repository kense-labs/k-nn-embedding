import std;
import math;
import nn_embedding from "..";

fn law(index: i64, expected: bool, actual: bool, post: bool) {
    print(index, " ", if expected { 1 } else { 0 }, " ", if actual { 1 } else { 0 }, " ", if post { 1 } else { 0 });
}

fn main() {
    var idx: i64 = 0;
    let tbl = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
    for tid in -1..5 {
        for dim_ok in 0..2 {
            let dim: i64 = if dim_ok == 1 { 2 } else { 3 };
            let res = nn_embedding::lookup_vector(tbl[..], 3, dim, tid);
            let expected = dim_ok == 1 && tid >= 0 && tid < 3;
            let post = if expected {
                res.rc == 0 && abs(res.vec[0] - ((tid + 1) * 1.0)) < 1.0e-12 && abs(res.norm - ((tid + 1) * 1.0)) < 1.0e-12
            } else {
                res.rc > 0
            };
            law(idx, expected, res.ok, post);
            idx += 1;
        }
    }
}
