import Std

namespace Core62

abbrev Prefix := List Nat

-- Assumption: every scored lane returns the true greedy winner for its
-- causal prefix. Executable arithmetic and the ledger are outside this model.
def lanes (next : Prefix → Nat) (p : Prefix) : List Nat → List Nat
  | [] => [next p]
  | d :: ds => next p :: lanes next (p ++ [d]) ds

-- An incorrect proposal still leaves the winner at its parent valid.
def retain (stop : Nat → Bool) : List Nat → List Nat → List Nat
  | _, [] => []
  | [], t :: _ => [t]
  | d :: ds, t :: ts =>
    if stop t || d != t then [t] else t :: retain stop ds ts

def greedy (next : Prefix → Nat) (stop : Nat → Bool) (p : Prefix) :
    Nat → List Nat
  | 0 => []
  | n + 1 =>
    let t := next p
    if stop t then [t] else t :: greedy next stop (p ++ [t]) n

theorem bounded (next : Prefix → Nat) (stop : Nat → Bool) (p ds : Prefix) :
    let ys := retain stop ds (lanes next p ds)
    1 ≤ ys.length ∧ ys.length ≤ ds.length + 1 := by
  induction ds generalizing p with
  | nil => simp [retain, lanes]
  | cons d ds ih =>
    have bound := ih (p ++ [d])
    simp only [lanes, retain]
    split
    · simp
    · simp only [List.length_cons]
      omega

theorem exact (next : Prefix → Nat) (stop : Nat → Bool) (p ds : Prefix) :
    let ys := retain stop ds (lanes next p ds)
    ys = greedy next stop p ys.length := by
  induction ds generalizing p with
  | nil =>
    cases h : stop (next p) <;> simp [lanes, retain, greedy, h]
  | cons d ds ih =>
    cases h : stop (next p)
    · by_cases eq : d = next p
      · subst d
        simpa only [lanes, retain, h, bne_self_eq_false, Bool.or_false, Bool.false_eq_true,
          ↓reduceIte, List.length_cons, greedy, List.cons.injEq, true_and] using
          ih (p ++ [next p])
      · simp [lanes, retain, greedy, h, eq]
    · simp [lanes, retain, greedy, h]

#print axioms bounded
#print axioms exact

end Core62
