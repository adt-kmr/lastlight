# What the swap identifies

Notation. `X` is a cloud field on a ring of `n = 36` azimuths around a station. `T` is the azimuth index of the sun. `X^T` is the field rotated so the sun sits at index 0. `O` is the orbit of `X`, meaning the field with its orientation forgotten. A predictor is *equivariant* if it can be written `f(X, T) = g(X^T)`.

These results are elementary. They are here to state exactly what each measurement does and does not show, and we claim no technical novelty for the proofs.

## 1. Matched tests cannot see the shortcut

**Proposition 1.** Let the sun azimuths seen in training and in the matched test lie in a set `A`, and those of the swapped test in a disjoint set `B`. For any measurable `f` and any measurable `h`, the predictor that equals `f` when `T` is in `A` and `h` when `T` is in `B` has the same training and matched-test risk as `f`, and the same swapped risk as `h`.

*Proof.* The two predictors agree on all inputs with positive probability in training and matched test, and `T` is an input. ∎

So no amount of held-out sunsets constrains what a flexible north-up model does at sunrise. Its behaviour there comes from inductive bias alone.

## 2. When an equivariant model transfers

**Proposition 2.** Suppose `p(y | X, T) = p(y | X^T)` for both events, and the distribution of `X^T` at the swapped event has density at most `C` relative to the matched event. For a proper loss, let `r(g; v)` be the excess conditional risk of `g` at the canonical field `v`. Then `excess_swap(g) <= C * excess_match(g)`.

*Proof.* `r` is non-negative and, under the assumption, is the same function for both events. Integrate it against the swapped density and bound the ratio by `C`. ∎

`C` is where weather re-enters. Fronts approach from the west, so the sunward side is upstream at sunset and downstream at sunrise. Turning the field to face the sun removes the azimuth shift but not this one. Equivariance is therefore not a guarantee, and the swap test measures what is left.

## 3. Difference-in-differences for direction

Let `D_e` be the skill of a fixed **equivariant** model at the true sun azimuth minus its skill at the opposite azimuth, for event `e`. Write `D_set = a_set + b_set` and `D_rise = a_rise - b_rise`, where `a` is the part tied to the sun and `b` the part tied to the west.

**Proposition 3.** `(D_set + D_rise)/2 = (a_set + a_rise)/2 + (b_set - b_rise)/2`. If the west effect is equally large at both events, this equals the mean sun effect. Under equal sun effects, `(D_set - D_rise)/2` is the mean west effect.

*Proof.* Substitute. ∎

A sunset-only placebo test reports `a_set + b_set` and cannot separate the terms. The assumption is falsifiable in part: labels that depend only on the west should give zero. `synthetic.py` checks this. It could still fail if weather is more west-loaded at one time of day.

**The probe must be equivariant.** For such a model, turning the weather and turning the assumed sun are the same operation, so the west moves relative to the read-out at sunrise. A north-up model breaks this. Turning the weather under it also moves the west, and a west-only label then produces a positive "sun" estimate. In the control it did (+0.096). Use a sun-frame probe to audit *labels*, and the swap itself to audit *models*.

## 4. What the placebo-contrastive term estimates

For a model `q` define `J(q) = E[ log q(y | O, T) - log (1/n) sum_k q(y | O, k) ]`.

**Proposition 4.** If `T` is uniform given `O`, then `J(q) = I(Y; T | O) - E KL( p(T | Y, O) || s(T | Y, O) )`, where `s(k | y, o) = q(y | o, k) / sum_j q(y | o, j)`. Hence `J(q) <= I(Y; T | O)`, with equality at `q = p`.

*Proof.* The integrand is `log n + log s(T | Y, O)`. Its expectation is `log n - H(T | Y, O) - E KL(p || s)`. Uniformity gives `H(T | O) = log n`, and `H(T | O) - H(T | Y, O) = I(Y; T | O)`. ∎

This is the information that direction adds once the clouds are known up to rotation. Real weather is not isotropic, so `T` is not uniform given `O`. In general the value above gains `log n - H(T | O)`, so `J` is then a training signal and a descriptive score, **not** a certified lower bound. We use the swap, not `J`, for claims about direction.
