/// Continue a projection at an absolute 256-weight block offset.
/// The caller authenticates the page and enforces contiguous block order.
/// A split row retains its exact running sum in the destination account.
#[inline(never)]
fn linear_slice(j: &mut Job, stage: u8, weights: &[u8], start: usize, count: usize, unit: usize) {
    assert!(count > 0 && ((unit == 144 && count <= 26) || (unit == 210 && count <= 18)));
    assert!(weights.len() == count * unit);
    let t = j.pos as usize;
    let out: &mut [f32] = match stage {
        3 => &mut j.q,
        4 => &mut j.keys[t],
        5 => &mut j.values[t],
        11 | 19 => &mut j.y,
        15 => &mut j.gate,
        16 => &mut j.up,
        _ => panic!(),
    };
    let width = if stage == 19 { 35 } else { 6 };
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
