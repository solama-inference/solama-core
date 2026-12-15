// Input IDs only. Search backward for the longest previously seen suffix.
// Ties favor the most recent occurrence. Continue by copying at its period.
export function propose(ids) {
  const budget = Math.min(2, 8 - ids.length)
  if (budget <= 0) return []
  let best = 0
  let period = 0
  for (let gap = 1; gap < ids.length; gap++) {
    let n = 0
    while (gap + n < ids.length && ids.at(-1-n) === ids.at(-1-gap-n)) n++
    if (n > best) {
      best = n
      period = gap
    }
  }
  if (!best) return []
  return Array.from({length: budget}, (_, k) => ids.at(-period + k % period))
}
