// Match the original decoder's reserved-token stop policy. A signed request
// may add one stop ID. u32::MAX disables the additional stop.
fn is_stop(id: u32, stop: u32) -> bool {
    id >= 151643 || id == stop
}

/// A mismatch still yields one valid token: the model's actual winner at the
/// last correct prefix. Nothing evaluated beyond that prefix can be accepted.
fn accepted(proposals: &[u32], winners: &[u32], stop: u32) -> usize {
    assert!(winners.len() == proposals.len() + 1);
    for (k, &candidate) in proposals.iter().enumerate() {
        if is_stop(winners[k], stop) || winners[k] != candidate {
            return k + 1;
        }
    }
    winners.len()
}
