//! Compare all proposal-match patterns at depths 0..=7 against a greedy oracle.
include!("accept.rs");

#[test]
fn every_mismatch_and_stop_depth() {
    let mut cases = 0;
    for heads in 1..=8 {
        for mask in 0..1 << (heads - 1) {
            for stop in [u32::MAX, 151643, 151645, 99] {
                for depth in 0..=heads {
                    let mut winners: Vec<u32> = (1..=heads as u32).collect();
                    if depth < heads && stop != u32::MAX {
                        winners[depth] = stop;
                    }
                    let draft: Vec<u32> = (0..heads-1).map(|i| {
                        if mask & (1 << i) == 0 { winners[i] } else { 400 }
                    }).collect();
                    let signed = if stop == 99 { stop } else { u32::MAX };
                    let kept = accepted(&draft, &winners, signed);
                    let mut serial = Vec::new();
                    for (i, &actual) in winners.iter().enumerate() {
                        if draft[..i] != serial[..] {
                            break;
                        }
                        serial.push(actual);
                        if matches!(actual, 151643 | 151645 | 99) {
                            break;
                        }
                    }
                    assert_eq!(&winners[..kept], serial);
                    cases += 1;
                }
            }
        }
    }
    println!("{cases} acceptance cases matched");
}

#[test]
fn stop_applies_to_computed_winner_only() {
    assert_eq!(accepted(&[151645, 3], &[7, 3, 5], u32::MAX), 1);
    assert_eq!(accepted(&[1, 3], &[1, 3, 5], 3), 2);
    assert!(is_stop(151645, u32::MAX));
    assert!(!is_stop(151642, u32::MAX));
    assert!(is_stop(3, 3));
}
