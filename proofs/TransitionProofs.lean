import Mathlib

/-!
Machine-checked statements behind the propositions and lemmas of the paper.

* `expected_value_of_sale`: expected deadline value of selling one lot on a fixed date.
* `flat_tax_sale_date`: under a flat tax only "now" or "first long-term date" can be best, and which one.
* `split_saving_le`: the most that splitting a gain over `N` tax years can save.
* `equal_split_attains`: an equal split attains that amount.
* `separable_schedule`: when value adds up over lots, each lot can be scheduled alone.
* `half_rounding`: a lot group rounded at half its planned sales moves at most half its units either way.
* `regret_le`: choosing on estimates that are off by at most `ε` costs at most `2 ε`.
* `max_estimate_optimistic`: the best of several unbiased estimates is biased upward on average.
* `zero_excess_iff_partition`: the reduction from PARTITION behind the hardness result.
* `stepTax_increment_mono`: a further gain costs at least as much tax the more gain the year already has.
* `relaxed_value_concave`: the relaxed value of a schedule is concave.
* `rounding_tax_error`: rounding changes total tax by at most `2 r ∑ |γ g| (1 - q g (m g))`.
* `lot_rounding_tax_error`: the same bound lot by lot. Shares are shares of each
  lot, so it does not require that a group's value share equals its gain share.
* `total_tax_change_le`, `lot_rounding_tax_error_tight`: a bound half as large, which is the form used in the paper.
* `allocation_optimal`, `stepTax_support`: how to divide a gain among years with different schedules.
* `search_steps_le`, `single_moves_can_stall`: local search stops, but not always at the best schedule.
* `estimate_error_prob`: sampling error over all schedules, by Chebyshev and a union bound.
* `rescaled_mean`, `balanced_linear_exact`: balanced paths estimate linear payoffs without error.
-/

open MeasureTheory ProbabilityTheory Finset

namespace Transition

/-! ### Proposition 1: one lot under a flat tax -/

/-- Expected deadline value when the lot (value `V`, basis `B`) is sold at rate `r` once its expected gross return
is `R`, and the proceeds earn the destination's remaining expected return `RT / R`. -/
noncomputable def saleValue (r V B R RT : ℝ) : ℝ := ((1 - r) * V * R + r * B) * (RT / R)

/-- From random returns to expectations. `X` is the legacy return up to the sale and `D` the destination return
after it. After-tax proceeds are `V X - r (V X - B)`. -/
theorem expected_value_of_sale {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {X D : Ω → ℝ} (hX : Integrable X μ) (hD : Integrable D μ) (hXD : IndepFun X D μ)
    {r V B R RT : ℝ} (hEX : ∫ ω, X ω ∂μ = R) (hED : ∫ ω, D ω ∂μ = RT / R) :
    ∫ ω, (V * X ω - r * (V * X ω - B)) * D ω ∂μ = saleValue r V B R RT := by
  have hmul : Integrable (fun ω => X ω * D ω) μ := hXD.integrable_mul hX hD
  have hE : ∫ ω, X ω * D ω ∂μ = R * (RT / R) := by
    have h := hXD.integral_fun_mul_eq_mul_integral hX.aestronglyMeasurable hD.aestronglyMeasurable
    rwa [hEX, hED] at h
  have hsplit : (fun ω => (V * X ω - r * (V * X ω - B)) * D ω)
      = fun ω => ((1 - r) * V) * (X ω * D ω) + (r * B) * D ω := by
    funext ω; ring
  rw [hsplit, integral_add (hmul.const_mul _) (hD.const_mul _), integral_const_mul, integral_const_mul, hE, hED]
  unfold saleValue; ring

lemma saleValue_eq {r V B R RT : ℝ} (hR : 0 < R) :
    saleValue r V B R RT = (1 - r) * V * RT + r * B * RT / R := by
  unfold saleValue; field_simp

/-- At a constant rate, waiting never raises expected deadline value. -/
theorem saleValue_antitone {r V B R R' RT : ℝ} (hr : 0 ≤ r) (hB : 0 ≤ B) (hRT : 0 ≤ RT)
    (hR : 0 < R) (hRR' : R ≤ R') : saleValue r V B R' RT ≤ saleValue r V B R RT := by
  rw [saleValue_eq hR, saleValue_eq (hR.trans_le hRR')]
  have : r * B * RT / R' ≤ r * B * RT / R :=
    div_le_div_of_nonneg_left (by positivity) hR hRR'
  linarith

/-- Waiting for the long-term rate beats selling now exactly under the paper's condition. -/
theorem wait_iff {s l V B Re RT : ℝ} (hRT : 0 < RT) (hRe : 0 < Re) :
    saleValue s V B 1 RT ≤ saleValue l V B Re RT ↔ B * (s - l / Re) ≤ (s - l) * V := by
  rw [saleValue_eq one_pos, saleValue_eq hRe]
  have key : ((1 - l) * V * RT + l * B * RT / Re) - ((1 - s) * V * RT + s * B * RT / 1)
      = RT * ((s - l) * V - B * (s - l / Re)) := by field_simp; ring
  constructor
  · intro h
    have : 0 ≤ RT * ((s - l) * V - B * (s - l / Re)) := by rw [← key]; linarith
    have := nonneg_of_mul_nonneg_right this hRT
    linarith
  · intro h
    have : 0 ≤ RT * ((s - l) * V - B * (s - l / Re)) := mul_nonneg hRT.le (by linarith)
    rw [← key] at this
    linarith

/-- **Proposition 1.** Dates `0, 1, 2, ...` have expected gross returns `R k`, with `R 0 = 1` and `R` nondecreasing.
The rate is `s` before the first long-term date `e` and `l` from then on. No date beats the better of today and `e`;
today is as good as any date when the lot is already long-term; otherwise `e` is best if and only if
`B (s - l / R e) ≤ (s - l) V`. -/
theorem flat_tax_sale_date {R : ℕ → ℝ} (hR0 : R 0 = 1) (hmono : Monotone R) {s l V B RT : ℝ} (hl : 0 ≤ l)
    (hls : l < s) (hB : 0 ≤ B) (hRT : 0 < RT) (e : ℕ) :
    let W : ℕ → ℝ := fun k => saleValue (if k < e then s else l) V B (R k) RT
    (∀ k, W k ≤ max (W 0) (W e)) ∧ (e = 0 → ∀ k, W k ≤ W 0) ∧
      (0 < e → ((∀ k, W k ≤ W e) ↔ B * (s - l / R e) ≤ (s - l) * V)) := by
  intro W
  have hpos : ∀ k, 0 < R k := fun k => by
    have := hmono (Nat.zero_le k); rw [hR0] at this; linarith
  have hlate : ∀ k, e ≤ k → W k ≤ W e := fun k hk => by
    simp only [W, ite_eq_right (not_lt.mpr hk), lt_irrefl, ite_false]
    exact saleValue_antitone hl hB hRT.le (hpos e) (hmono hk)
  have hearly : ∀ k, k < e → W k ≤ W 0 := fun k hk => by
    simp only [W, ite_eq_left hk, ite_eq_left (Nat.zero_lt_of_lt hk)]
    exact saleValue_antitone (hl.trans hls.le) hB hRT.le (hpos 0) (hmono (Nat.zero_le k))
  have hall : ∀ k, W k ≤ max (W 0) (W e) := fun k => by
    rcases lt_or_ge k e with h | h
    · exact (hearly k h).trans (le_max_left _ _)
    · exact (hlate k h).trans (le_max_right _ _)
  refine ⟨hall, fun he k => ?_, fun he => ?_⟩
  · subst he; exact hlate k (Nat.zero_le k)
  · have h0 : W 0 ≤ W e ↔ B * (s - l / R e) ≤ (s - l) * V := by
      simp only [W, ite_eq_left he, lt_irrefl, ite_false, hR0]
      exact wait_iff hRT (hpos e)
    rw [← h0]
    exact ⟨fun h => h 0, fun h k => (hall k).trans (max_le h le_rfl)⟩

/-! ### Proposition 2: splitting a gain over tax years -/

/-- Tax on a gain `x`: base rate `t`, with the rate rising by `d j` once the gain exceeds `M j`. -/
def stepTax {J : Type*} (S : Finset J) (t : ℝ) (d M : J → ℝ) (x : ℝ) : ℝ :=
  t * x + ∑ j ∈ S, d j * max (x - M j) 0

/-- The bound for one step. -/
lemma excess_split {N : ℕ} (hN : 0 < N) {M G : ℝ} (hM : 0 ≤ M) (x : Fin N → ℝ) (hx : ∑ k, x k = G) :
    max (G - M) 0 - ∑ k, max (x k - M) 0 ≤ min (max (G - M) 0) ((N - 1) * M) := by
  have h1 : 0 ≤ ∑ k, max (x k - M) 0 := Finset.sum_nonneg fun k _ => le_max_right _ _
  have h2 : G - N * M ≤ ∑ k, max (x k - M) 0 := by
    calc G - N * M = ∑ k, (x k - M) := by simp [Finset.sum_sub_distrib, hx]
      _ ≤ _ := Finset.sum_le_sum fun k _ => le_max_left _ _
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have h3 : 0 ≤ ((N : ℝ) - 1) * M := mul_nonneg (by linarith) hM
  refine le_min (by linarith) ?_
  rcases le_total (G - M) 0 with h | h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left h]; nlinarith

/-- **Proposition 2, bound.** Splitting a gain `G` over `N` years saves at most
`∑ j, d j * min (max (G - M j) 0) ((N - 1) M j)`. -/
theorem split_saving_le {J : Type*} (S : Finset J) (t : ℝ) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j)
    (hM : ∀ j ∈ S, 0 ≤ M j) {N : ℕ} (hN : 0 < N) {G : ℝ} (x : Fin N → ℝ) (hx : ∑ k, x k = G) :
    stepTax S t d M G - ∑ k, stepTax S t d M (x k)
      ≤ ∑ j ∈ S, d j * min (max (G - M j) 0) ((N - 1) * M j) := by
  have hsum : ∑ k, stepTax S t d M (x k) = t * G + ∑ j ∈ S, d j * ∑ k, max (x k - M j) 0 := by
    simp only [stepTax, Finset.sum_add_distrib, ← Finset.mul_sum, hx]
    rw [Finset.sum_comm]; simp only [Finset.mul_sum]
  rw [hsum, stepTax]
  have : (t * G + ∑ j ∈ S, d j * max (G - M j) 0) - (t * G + ∑ j ∈ S, d j * ∑ k, max (x k - M j) 0)
      = ∑ j ∈ S, d j * (max (G - M j) 0 - ∑ k, max (x k - M j) 0) := by
    simp only [mul_sub, Finset.sum_sub_distrib]; ring
  rw [this]
  exact Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (excess_split hN (hM j hj) x hx) (hd j hj)

/-- **Proposition 2, attainment.** An equal split saves exactly that amount. -/
theorem equal_split_attains {J : Type*} (S : Finset J) (t : ℝ) (d M : J → ℝ) (hM : ∀ j ∈ S, 0 ≤ M j)
    {N : ℕ} (hN : 0 < N) (G : ℝ) :
    stepTax S t d M G - ∑ _k : Fin N, stepTax S t d M (G / N)
      = ∑ j ∈ S, d j * min (max (G - M j) 0) ((N - 1) * M j) := by
  have hN0 : (0 : ℝ) < N := by exact_mod_cast hN
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have one : ∀ j ∈ S, max (G - M j) 0 - N * max (G / N - M j) 0 = min (max (G - M j) 0) ((N - 1) * M j) := by
    intro j hj
    have h : (N : ℝ) * max (G / N - M j) 0 = max (G - N * M j) 0 := by
      rw [mul_max_of_nonneg _ _ hN0.le, mul_zero, mul_sub, mul_div_cancel₀ _ hN0.ne']
    have h3 : 0 ≤ ((N : ℝ) - 1) * M j := mul_nonneg (by linarith) (hM j hj)
    rw [h]
    rcases le_total (G - N * M j) 0 with a | a
    · rw [max_eq_right a, sub_zero, min_eq_left]
      exact max_le (by linarith) h3
    · have b : 0 ≤ G - M j := by nlinarith
      rw [max_eq_left a, max_eq_left b, min_eq_right (by nlinarith)]; ring
  have hsum : ∑ _k : Fin N, stepTax S t d M (G / N) = t * G + ∑ j ∈ S, d j * (N * max (G / N - M j) 0) := by
    simp only [stepTax, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_add, Finset.mul_sum]
    congr 1
    · field_simp
    · exact Finset.sum_congr rfl fun j _ => by ring
  have hone : ∑ j ∈ S, d j * min (max (G - M j) 0) ((N - 1) * M j)
      = ∑ j ∈ S, d j * (max (G - M j) 0 - N * max (G / N - M j) 0) :=
    Finset.sum_congr rfl fun j hj => by rw [one j hj]
  rw [hsum, stepTax, hone]
  simp only [mul_sub, Finset.sum_sub_distrib]; ring

/-! ### Lemmas about schedules, rounding and noisy choice -/

/-- If total value is a sum of one term per lot, giving every lot its own best date is best overall. -/
theorem separable_schedule {L K : Type*} [Fintype L] (u : L → K → ℝ) (best : L → K)
    (hbest : ∀ i k, u i k ≤ u i (best i)) (x : L → K) : ∑ i, u i (x i) ≤ ∑ i, u i (best i) :=
  Finset.sum_le_sum fun i _ => hbest i (x i)

/-- A plan sells fractions `q 0, q 1, ...` of a group. Let `m` be the first date by which at least half has been
sold. The plan sells less than half before `m` and at most half after it. -/
theorem half_rounding {n : ℕ} {q : ℕ → ℝ} (htot : ∑ k ∈ range n, q k = 1) {m : ℕ} (hm : m < n)
    (hreach : 1 / 2 ≤ ∑ k ∈ range (m + 1), q k) (hfirst : ∀ j < m, ∑ k ∈ range (j + 1), q k < 1 / 2) :
    ∑ k ∈ range m, q k < 1 / 2 ∧ ∑ k ∈ Ico (m + 1) n, q k ≤ 1 / 2 := by
  constructor
  · rcases Nat.eq_zero_or_pos m with h | h
    · subst h; norm_num
    · have := hfirst (m - 1) (by omega)
      rwa [Nat.sub_add_cancel h] at this
  · have := Finset.sum_range_add_sum_Ico q (show m + 1 ≤ n by omega)
    linarith

/-- Choosing the schedule with the highest estimate, when every estimate is within `ε` of the truth, gives up at most
`2 ε` against the truly best schedule. -/
theorem regret_le {J : Type*} {W est : J → ℝ} {ε : ℝ} (herr : ∀ j, |est j - W j| ≤ ε) {chosen best : J}
    (hchosen : ∀ j, est j ≤ est chosen) : W best - W chosen ≤ 2 * ε := by
  have h1 := abs_le.mp (herr best)
  have h2 := abs_le.mp (herr chosen)
  have h3 := hchosen best
  linarith [h1.1, h2.2]

/-- The highest of several unbiased estimates is, on average, at least the highest true value. -/
theorem max_estimate_optimistic {Ω J : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (S : Finset J) (hS : S.Nonempty) {est : J → Ω → ℝ} {W : J → ℝ} (hint : ∀ j ∈ S, Integrable (est j) μ)
    (hmean : ∀ j ∈ S, ∫ ω, est j ω ∂μ = W j) (hsup : Integrable (fun ω => S.sup' hS fun j => est j ω) μ) :
    S.sup' hS W ≤ ∫ ω, S.sup' hS (fun j => est j ω) ∂μ := by
  refine Finset.sup'_le hS W fun j hj => ?_
  rw [← hmean j hj]
  exact integral_mono (hint j hj) hsup fun ω => Finset.le_sup' (fun j => est j ω) hj

/-! ### Complexity and structure of the scheduling problem -/

/-- Gains `g i` with total `2 M` are split into years `A` and `S \ A`. No gain is taxed above the room `M` in either
year exactly when `A` solves the PARTITION problem. -/
theorem zero_excess_iff_partition {I : Type*} [DecidableEq I] (S A : Finset I) (hA : A ⊆ S) (g : I → ℝ) {M : ℝ}
    (htot : ∑ i ∈ S, g i = 2 * M) :
    max (∑ i ∈ A, g i - M) 0 + max (∑ i ∈ S \ A, g i - M) 0 = 0 ↔ ∑ i ∈ A, g i = M := by
  have h : ∑ i ∈ S \ A, g i + ∑ i ∈ A, g i = 2 * M := by rw [Finset.sum_sdiff hA, htot]
  constructor
  · intro h0
    have h1 := le_max_left (∑ i ∈ A, g i - M) 0
    have h2 := le_max_left (∑ i ∈ S \ A, g i - M) 0
    have h3 := le_max_right (∑ i ∈ A, g i - M) 0
    have h4 := le_max_right (∑ i ∈ S \ A, g i - M) 0
    linarith
  · intro h0
    have h1 : ∑ i ∈ S \ A, g i = M := by linarith
    simp [h0, h1]

/-- Increasing marginal tax. -/
theorem stepTax_increment_mono {J : Type*} (S : Finset J) (t : ℝ) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) {x y a : ℝ}
    (hxy : x ≤ y) (ha : 0 ≤ a) :
    stepTax S t d M (x + a) - stepTax S t d M x ≤ stepTax S t d M (y + a) - stepTax S t d M y := by
  have one : ∀ m : ℝ, max (x + a - m) 0 - max (x - m) 0 ≤ max (y + a - m) 0 - max (y - m) 0 := by
    intro m
    rcases le_total (x - m) 0 with h1 | h1 <;> rcases le_total (y - m) 0 with h2 | h2 <;>
      rcases le_total (x + a - m) 0 with h3 | h3 <;> rcases le_total (y + a - m) 0 with h4 | h4 <;>
      simp only [max_eq_left, max_eq_right, h1, h2, h3, h4] <;> linarith
  have e : ∀ u : ℝ, stepTax S t d M (u + a) - stepTax S t d M u
      = t * a + ∑ j ∈ S, d j * (max (u + a - M j) 0 - max (u - M j) 0) := by
    intro u; simp only [stepTax, mul_sub, Finset.sum_sub_distrib]; ring
  rw [e, e]
  have := Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (one (M j)) (hd j hj)
  linarith

/-- Value of a relaxed schedule: for each date, proceeds less a convex tax of the gain, carried to the deadline. -/
theorem relaxed_value_concave {E K : Type*} [AddCommGroup E] [Module ℝ E] (D : Finset K) (c : K → ℝ)
    (hc : ∀ k ∈ D, 0 ≤ c k) (proceeds gain : K → E →ₗ[ℝ] ℝ) (T : K → ℝ → ℝ) (hT : ∀ k ∈ D, ConvexOn ℝ Set.univ (T k)) :
    ConcaveOn ℝ Set.univ fun z => ∑ k ∈ D, c k * (proceeds k z - T k (gain k z)) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k hk => ?_
  have h := (hT k hk).2 (Set.mem_univ (gain k x)) (Set.mem_univ (gain k y)) ha hb hab
  simp only [smul_eq_mul] at h
  have h' := mul_le_mul_of_nonneg_left h (hc k hk)
  simp only [map_add, map_smul, smul_eq_mul]
  linarith

lemma stepTax_lipschitz {J : Type*} (S : Finset J) {t : ℝ} (ht : 0 ≤ t) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) (x y : ℝ) :
    |stepTax S t d M x - stepTax S t d M y| ≤ (t + ∑ j ∈ S, d j) * |x - y| := by
  have e : stepTax S t d M x - stepTax S t d M y
      = t * (x - y) + ∑ j ∈ S, d j * (max (x - M j) 0 - max (y - M j) 0) := by
    simp only [stepTax, mul_sub, Finset.sum_sub_distrib]; ring
  rw [e, add_mul, Finset.sum_mul]
  refine (abs_add_le _ _).trans (add_le_add (by rw [abs_mul, abs_of_nonneg ht]) ?_)
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j hj => ?_)
  rw [abs_mul, abs_of_nonneg (hd j hj)]
  refine mul_le_mul_of_nonneg_left ?_ (hd j hj)
  have := abs_max_sub_max_le_abs (x - M j) (y - M j) 0
  simpa using this

/-- Total displacement when a group planned as `q` is sold entirely on date `m`. -/
lemma rounding_displacement {K : Type*} [Fintype K] [DecidableEq K] {q : K → ℝ} (h0 : ∀ k, 0 ≤ q k) (h1 : ∑ k, q k = 1)
    (m : K) : ∑ k, |(if k = m then (1 : ℝ) else 0) - q k| = 2 * (1 - q m) := by
  have hm : q m ≤ 1 := by rw [← h1]; exact Finset.single_le_sum (fun k _ => h0 k) (Finset.mem_univ m)
  have hrest : ∑ k ∈ univ.erase m, q k = 1 - q m := by
    rw [← h1, ← Finset.add_sum_erase univ q (Finset.mem_univ m)]; ring
  rw [← Finset.add_sum_erase univ _ (Finset.mem_univ m), ite_eq_left rfl, abs_of_nonneg (by linarith)]
  have : ∑ k ∈ univ.erase m, |(if k = m then (1 : ℝ) else 0) - q k| = ∑ k ∈ univ.erase m, q k :=
    Finset.sum_congr rfl fun k hk => by rw [ite_eq_right (Finset.ne_of_mem_erase hk), zero_sub, abs_neg, abs_of_nonneg (h0 k)]
  rw [this, hrest]; ring

/-- Rounding a plan `q g k` to one date `m g` per group changes total tax over all dates by at most
`2 r ∑ g, |γ g| (1 - q g (m g))`, where `r` is the highest rate and `γ g` the gain of group `g`. -/
theorem rounding_tax_error {J Gr K : Type*} [Fintype Gr] [Fintype K] [DecidableEq K] (S : Finset J) {t : ℝ} (ht : 0 ≤ t)
    (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) (γ : Gr → ℝ) {q : Gr → K → ℝ} (h0 : ∀ g k, 0 ≤ q g k)
    (h1 : ∀ g, ∑ k, q g k = 1) (m : Gr → K) :
    |∑ k, stepTax S t d M (∑ g, γ g * if k = m g then 1 else 0) - ∑ k, stepTax S t d M (∑ g, γ g * q g k)|
      ≤ 2 * (t + ∑ j ∈ S, d j) * ∑ g, |γ g| * (1 - q g (m g)) := by
  have hr : 0 ≤ t + ∑ j ∈ S, d j := add_nonneg ht (Finset.sum_nonneg hd)
  rw [← Finset.sum_sub_distrib]
  calc |∑ k, (stepTax S t d M (∑ g, γ g * if k = m g then 1 else 0) - stepTax S t d M (∑ g, γ g * q g k))|
      ≤ ∑ k, (t + ∑ j ∈ S, d j) * ∑ g, |γ g| * |(if k = m g then (1 : ℝ) else 0) - q g k| := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
        refine (stepTax_lipschitz S ht d M hd _ _).trans (mul_le_mul_of_nonneg_left ?_ hr)
        rw [← Finset.sum_sub_distrib]
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun g _ => ?_)
        rw [← mul_sub, abs_mul]
    _ = 2 * (t + ∑ j ∈ S, d j) * ∑ g, |γ g| * (1 - q g (m g)) := by
        rw [← Finset.mul_sum, Finset.sum_comm]
        have : ∀ g, ∑ k, |γ g| * |(if k = m g then (1 : ℝ) else 0) - q g k| = 2 * (|γ g| * (1 - q g (m g))) := by
          intro g; rw [← Finset.mul_sum, rounding_displacement (h0 g) (h1 g)]; ring
        rw [Finset.sum_congr rfl fun g _ => this g, ← Finset.mul_sum]; ring

/-- Rounding by groups, bounded lot by lot. Lot `i` has gain `γ i`, belongs to group `grp i`, is planned as `q i k`, and
is sold on its group's date `m (grp i)`. -/
theorem lot_rounding_tax_error {J Lot Gr K : Type*} [Fintype Lot] [Fintype K] [DecidableEq K] (S : Finset J) {t : ℝ}
    (ht : 0 ≤ t) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) (γ : Lot → ℝ) {q : Lot → K → ℝ} (h0 : ∀ i k, 0 ≤ q i k)
    (h1 : ∀ i, ∑ k, q i k = 1) (grp : Lot → Gr) (m : Gr → K) :
    |∑ k, stepTax S t d M (∑ i, γ i * if k = m (grp i) then 1 else 0) - ∑ k, stepTax S t d M (∑ i, γ i * q i k)|
      ≤ 2 * (t + ∑ j ∈ S, d j) * ∑ i, |γ i| * (1 - q i (m (grp i))) :=
  rounding_tax_error S ht d M hd γ h0 h1 fun i => m (grp i)

/-! ### A bound half as large

Rounding moves gain between years without changing its total. Because tax is nondecreasing, years that lose gain cannot
raise it, so only the gain that years receive counts. -/

lemma stepTax_increase_le {J : Type*} (S : Finset J) {t : ℝ} (ht : 0 ≤ t) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) (x y : ℝ) :
    stepTax S t d M y - stepTax S t d M x ≤ (t + ∑ j ∈ S, d j) * max (y - x) 0 := by
  have hr : 0 ≤ t + ∑ j ∈ S, d j := add_nonneg ht (Finset.sum_nonneg hd)
  rcases le_total x y with h | h
  · rw [max_eq_left (sub_nonneg.mpr h)]
    calc _ ≤ |stepTax S t d M y - stepTax S t d M x| := le_abs_self _
      _ ≤ (t + ∑ j ∈ S, d j) * |y - x| := stepTax_lipschitz S ht d M hd y x
      _ = _ := by rw [abs_of_nonneg (sub_nonneg.mpr h)]
  · rw [max_eq_right (sub_nonpos.mpr h), mul_zero, sub_nonpos]
    unfold stepTax
    have hs : ∑ j ∈ S, d j * max (y - M j) 0 ≤ ∑ j ∈ S, d j * max (x - M j) 0 :=
      Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (max_le_max (by linarith) le_rfl) (hd j hj)
    have := mul_le_mul_of_nonneg_left h ht
    linarith

/-- If yearly gains change from `x` to `y` with the same total, total tax changes by at most half the rate times the sum
of absolute changes. -/
theorem total_tax_change_le {J K : Type*} [Fintype K] (S : Finset J) {t : ℝ} (ht : 0 ≤ t) (d M : J → ℝ)
    (hd : ∀ j ∈ S, 0 ≤ d j) (x y : K → ℝ) (htot : ∑ k, x k = ∑ k, y k) :
    |∑ k, stepTax S t d M (y k) - ∑ k, stepTax S t d M (x k)| ≤ (t + ∑ j ∈ S, d j) * ((∑ k, |y k - x k|) / 2) := by
  have half : ∀ u v : K → ℝ, ∑ k, u k = ∑ k, v k → ∑ k, max (v k - u k) 0 = (∑ k, |v k - u k|) / 2 := by
    intro u v h
    have hk : ∀ k, max (v k - u k) 0 = (|v k - u k| + (v k - u k)) / 2 := by
      intro k
      rcases le_total 0 (v k - u k) with h' | h'
      · rw [max_eq_left h', abs_of_nonneg h']; ring
      · rw [max_eq_right h', abs_of_nonpos h']; ring
    rw [Finset.sum_congr rfl fun k _ => hk k, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, h]
    ring
  have one : ∀ u v : K → ℝ, ∑ k, u k = ∑ k, v k →
      ∑ k, stepTax S t d M (v k) - ∑ k, stepTax S t d M (u k) ≤ (t + ∑ j ∈ S, d j) * ((∑ k, |v k - u k|) / 2) := by
    intro u v h
    rw [← half u v h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun k _ => stepTax_increase_le S ht d M hd (u k) (v k)
  rw [abs_le]
  constructor
  · have h := one y x htot.symm
    have e : ∑ k, |x k - y k| = ∑ k, |y k - x k| := Finset.sum_congr rfl fun k _ => abs_sub_comm _ _
    rw [e] at h; linarith
  · exact one x y htot

/-- Rounding by groups, bounded lot by lot, without the factor 2. This is the form used in the paper. -/
theorem lot_rounding_tax_error_tight {J Lot Gr K : Type*} [Fintype Lot] [Fintype K] [DecidableEq K] (S : Finset J) {t : ℝ}
    (ht : 0 ≤ t) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) (γ : Lot → ℝ) {q : Lot → K → ℝ} (h0 : ∀ i k, 0 ≤ q i k)
    (h1 : ∀ i, ∑ k, q i k = 1) (grp : Lot → Gr) (m : Gr → K) :
    |∑ k, stepTax S t d M (∑ i, γ i * if k = m (grp i) then 1 else 0) - ∑ k, stepTax S t d M (∑ i, γ i * q i k)|
      ≤ (t + ∑ j ∈ S, d j) * ∑ i, |γ i| * (1 - q i (m (grp i))) := by
  have hr : 0 ≤ t + ∑ j ∈ S, d j := add_nonneg ht (Finset.sum_nonneg hd)
  have htot : ∑ k, ∑ i, γ i * q i k = ∑ k, ∑ i, γ i * (if k = m (grp i) then (1:ℝ) else 0) := by
    rw [Finset.sum_comm, Finset.sum_comm (f := fun k i => γ i * (if k = m (grp i) then (1:ℝ) else 0))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum, ← Finset.mul_sum, h1 i]; simp
  refine (total_tax_change_le S ht d M hd _ _ htot).trans (mul_le_mul_of_nonneg_left ?_ hr)
  have hk : ∑ k, |∑ i, γ i * (if k = m (grp i) then (1:ℝ) else 0) - ∑ i, γ i * q i k|
      ≤ ∑ k, ∑ i, |γ i| * |(if k = m (grp i) then (1:ℝ) else 0) - q i k| := by
    refine Finset.sum_le_sum fun k _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [← mul_sub, abs_mul]
  have hs : ∑ k, ∑ i, |γ i| * |(if k = m (grp i) then (1:ℝ) else 0) - q i k|
      = 2 * ∑ i, |γ i| * (1 - q i (m (grp i))) := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum, rounding_displacement (h0 i) (h1 i) (m (grp i))]; ring
  linarith

/-! ### Years with different schedules -/

/-- A division `x` of a gain is optimal if some rate `r` supports every year's tax at `x k`: moving gain into a year costs
at least `r` a dollar and moving it out saves at most `r`. -/
theorem allocation_optimal {K : Type*} (D : Finset K) (T : K → ℝ → ℝ) (x y : K → ℝ) (r : ℝ)
    (hsupp : ∀ k ∈ D, T k (x k) + r * (y k - x k) ≤ T k (y k)) (htot : ∑ k ∈ D, y k = ∑ k ∈ D, x k) :
    ∑ k ∈ D, T k (x k) ≤ ∑ k ∈ D, T k (y k) := by
  have h := Finset.sum_le_sum hsupp
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, htot] at h
  linarith

/-- For a step schedule, filling every step with a rate below `r` and none above it gives such a support. `lo` and `hi`
are the marginal rates just below and just above `x`. -/
theorem stepTax_support {J : Type*} (S : Finset J) (t : ℝ) (d M : J → ℝ) (hd : ∀ j ∈ S, 0 ≤ d j) {x r : ℝ}
    (hlo : t + ∑ j ∈ S, (if M j < x then d j else 0) ≤ r) (hhi : r ≤ t + ∑ j ∈ S, (if M j ≤ x then d j else 0))
    (y : ℝ) : stepTax S t d M x + r * (y - x) ≤ stepTax S t d M y := by
  rcases le_total x y with h | h
  · have hstep : ∀ j ∈ S, d j * max (x - M j) 0 + (if M j ≤ x then d j else 0) * (y - x) ≤ d j * max (y - M j) 0 := by
      intro j hj
      split_ifs with hm
      · rw [max_eq_left (by linarith : 0 ≤ x - M j), max_eq_left (by linarith : 0 ≤ y - M j)]; nlinarith [hd j hj]
      · rw [max_eq_right (by linarith [not_le.mp hm] : x - M j ≤ 0)]
        nlinarith [hd j hj, mul_nonneg (hd j hj) (le_max_right (y - M j) 0)]
    have hs := Finset.sum_le_sum hstep
    rw [Finset.sum_add_distrib, ← Finset.sum_mul] at hs
    have := mul_le_mul_of_nonneg_right hhi (sub_nonneg.mpr h)
    simp only [stepTax]; nlinarith
  · have hstep : ∀ j ∈ S, d j * max (x - M j) 0 + (if M j < x then d j else 0) * (y - x) ≤ d j * max (y - M j) 0 := by
      intro j hj
      split_ifs with hm
      · rw [max_eq_left (by linarith : 0 ≤ x - M j)]
        nlinarith [hd j hj, mul_le_mul_of_nonneg_left (le_max_left (y - M j) 0) (hd j hj)]
      · rw [max_eq_right (by linarith [not_lt.mp hm] : x - M j ≤ 0)]
        nlinarith [hd j hj, mul_nonneg (hd j hj) (le_max_right (y - M j) 0)]
    have hs := Finset.sum_le_sum hstep
    rw [Finset.sum_add_distrib, ← Finset.sum_mul] at hs
    have := mul_le_mul_of_nonpos_right hlo (sub_nonpos.mpr h)
    simp only [stepTax]; nlinarith

/-! ### Local search -/

/-- If every accepted move raises the score by more than `tol`, the number of moves is at most `(best - start) / tol`. -/
theorem search_steps_le {score : ℕ → ℝ} {tol best : ℝ} (htol : 0 < tol) {n : ℕ}
    (hstep : ∀ i < n, score i + tol < score (i + 1)) (hbest : ∀ i ≤ n, score i ≤ best) :
    (n : ℝ) ≤ (best - score 0) / tol := by
  have h : ∀ i ≤ n, score 0 + i * tol ≤ score i := by
    intro i
    induction i with
    | zero => intro _; simp
    | succ i ih =>
      intro hi
      have a := ih (by omega)
      have b := hstep i (by omega)
      push_cast; linarith
  rw [le_div_iff₀ htol]
  linarith [h n le_rfl, hbest n le_rfl]

/-- Gain above a room of 6 in two years, for lots with gains 3, 3, 2, 2, 2. -/
def excess (x : Fin 5 → Bool) : ℕ :=
  let g : Fin 5 → ℕ := ![3, 3, 2, 2, 2]
  (∑ i, if x i then g i else 0) - 6 + ((∑ i, if x i then 0 else g i) - 6)

/-- A schedule can be worse than the best although no single move improves it. -/
theorem single_moves_can_stall : ∃ x : Fin 5 → Bool,
    (∀ i, excess x ≤ excess (Function.update x i (!x i))) ∧ ∃ y, excess y < excess x := by
  refine ⟨![true, false, true, true, false], ?_, ![true, true, false, false, false], ?_⟩ <;> decide

/-! ### Sampling -/

/-- The chance that any schedule's estimate is off by `ε` or more. With sample means over `n` independent paths the
variance of each estimate is its path variance divided by `n`. -/
theorem estimate_error_prob {Ω J : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] (S : Finset J)
    {est : J → Ω → ℝ} (h2 : ∀ j ∈ S, MemLp (est j) 2 μ) {ε : ℝ} (hε : 0 < ε) :
    μ (⋃ j ∈ S, {ω | ε ≤ |est j ω - ∫ x, est j x ∂μ|}) ≤ ∑ j ∈ S, ENNReal.ofReal (variance (est j) μ / ε ^ 2) :=
  (measure_biUnion_finset_le S _).trans (Finset.sum_le_sum fun j hj => meas_ge_le_variance_div_sq (h2 j hj) hε)

/-- Rescaling sampled growth factors makes their mean equal the target. -/
theorem rescaled_mean {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (target : ℝ) (hx : ∑ i, x i ≠ 0) :
    (∑ i, x i * (target / ((∑ i, x i) / n))) / n = target := by
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [← Finset.sum_mul]; field_simp

/-- If a payoff is linear in growth factors plus a remainder, balanced paths leave only the remainder's error. -/
theorem balanced_linear_exact {n : ℕ} {A : Type*} [Fintype A] (x : Fin n → A → ℝ) (target coef : A → ℝ)
    (rem : Fin n → ℝ) (hmean : ∀ a, (∑ i, x i a) / n = target a) :
    (∑ i, (∑ a, coef a * x i a + rem i)) / n = ∑ a, coef a * target a + (∑ i, rem i) / n := by
  rw [Finset.sum_add_distrib, add_div, Finset.sum_comm, Finset.sum_div]
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← hmean a, ← Finset.mul_sum, mul_div_assoc]

end Transition

#print axioms Transition.expected_value_of_sale
#print axioms Transition.flat_tax_sale_date
#print axioms Transition.split_saving_le
#print axioms Transition.equal_split_attains
#print axioms Transition.separable_schedule
#print axioms Transition.half_rounding
#print axioms Transition.regret_le
#print axioms Transition.max_estimate_optimistic
#print axioms Transition.zero_excess_iff_partition
#print axioms Transition.stepTax_increment_mono
#print axioms Transition.relaxed_value_concave
#print axioms Transition.rounding_tax_error
#print axioms Transition.search_steps_le
#print axioms Transition.single_moves_can_stall
#print axioms Transition.estimate_error_prob
#print axioms Transition.rescaled_mean
#print axioms Transition.balanced_linear_exact
#print axioms Transition.lot_rounding_tax_error
#print axioms Transition.allocation_optimal
#print axioms Transition.stepTax_support
#print axioms Transition.total_tax_change_le
#print axioms Transition.lot_rounding_tax_error_tight
