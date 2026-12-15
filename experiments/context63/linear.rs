/// Continue a projection at an absolute 256-weight block offset.
/// The caller authenticates the page and enforces contiguous block order.
/// A split row retains its exact running sum in the destination account.
#[inline(never)]
fn linear_slice(j: &mut Job, stage: u8, weights: &[u8], start: usize, count: usize, unit: usize) {
    assert!(count > 0 && ((unit == 144 && count <= 26) || (unit == 210 && count <= 18)));
    assert!(weights.len() == count * unit);
    // Down-projection pages are transposed in 256-weight blocks. The
    // schedule finishes the current column before reusing activation 6.
    if stage == 19 {
        let column = start / D;
        let row = start % D;
        assert!(column < F / 256 && count <= D - row);
        let a = &j.a[6];
        let packed = &j.packed[6];
        for (y, w) in j.y[row..row + count]
            .iter_mut()
            .zip(weights.chunks_exact(unit))
        {
            let v = if unit == 144 {
                dot4(w, a, packed)
            } else {
                dot6(w, a, packed)
            };
            *y = fa(if column == 0 { 0.0 } else { *y }, v);
        }
        return;
    }
    let width = 6;
    let start = if stage == 15 || stage == 16 {
        assert!(start <= F * width - count);
        start % (256 * width)
    } else {
        start
    };
    let out: &mut [f32] = match stage {
        3 => &mut j.q,
        4 => &mut j.kv.keys,
        5 => &mut j.kv.values,
        11 => &mut j.y,
        15 => &mut j.gate,
        16 => &mut j.up,
        _ => panic!(),
    };
    assert!(start <= out.len() * width - count);
    let mut row = start / width;
    let mut col = start % width;
    let mut sum = if col == 0 { 0.0 } else { out[row] };
    for w in weights.chunks_exact(unit) {
        let x = if unit == 144 {
            dot4(w, &j.a[col], &j.packed[col])
        } else {
            dot6(w, &j.a[col], &j.packed[col])
        };
        sum = fa(sum, x);
        col += 1;
        if col == width {
            out[row] = sum;
            row += 1;
            col = 0;
            sum = 0.0;
        }
    }
    if col != 0 {
        out[row] = sum;
    }
}
