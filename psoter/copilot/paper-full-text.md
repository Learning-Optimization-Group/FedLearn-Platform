# Full Text of main.pdf (27 Pages, Clean Reading Order)


---

## Page 1

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean

Anonymous Author(s)

Abstract

Federated learning systems must account for both malicious client
updates and leakage from released models. In seven open-source
frameworks we inspected, we found no documented client-level
central differential privacy (DP) guarantee for robust aggregation. For coordinate-wise trimming with client updates clipped to
ℓ2 radius 𝐶, we prove that the replace-one sensitivity is exactly
2𝐶/(𝑁−2𝑘) given public cohort size 𝑁and 𝑘trims per tail.
A fixed-public-denominator trimmed sum also has a dimensionindependent add/remove bound that permits Poisson client sampling. Our platform supports private trimming at full participation,
and a separate research harness evaluates the sampled mechanism.
Full-participation stress tests at target 𝜖= 1 show no resolved
accuracy gain against five standard attacks up to 640 clients. Gains
under adaptive attacks depend on the threat model, privacy budget, and cohort size. At target 𝜖= 1, a preregistered study on
balanced Kermany chest radiographs finds gains of +2.19 and
+1.94 percentage points at sampling rates 0.25 and 0.50 under an
attacker that uses coalition-owned data and prior releases. The privacy analysis covers the noised model transcript of the specified
mechanism and the empirical findings are limited to the evaluated
settings.

1
Introduction

Deploying federated learning in adversarial environments requires
defending against model poisoning while preserving client differential privacy (DP) [39]. Central DP bounds information leakage
by clipping individual updates to ℓ2 radius 𝐶, aggregating them,
and adding Gaussian noise calibrated to the aggregate’s global ℓ2
sensitivity [17, 20, 41]. Byzantine-robust aggregation replaces the
sample mean with an outlier-resistant rule, such as the coordinatewise trimmed mean or Krum, to prevent malicious updates from
steering the model [13, 46, 55]. However, central DP and robust aggregation compose safely only when noise is calibrated to the true
ℓ2 sensitivity of the server’s robust aggregation rule. Sizing noise
from nominal FedAvg sensitivity under a robust defense undernoises releases, invalidating privacy guarantees.
Existing open-source federated learning frameworks restrict
privacy accountants to mean-based aggregation or leave sensitivity calibration to the user. For example, when FedML’s coordinatewise trimmed-mean defense is composed with its central DP
(Section 6) with Gaussian calibration input 𝜖= 0.5, evaluating
Gaussian RDP at nominal sensitivity 2𝐶/𝑁yields an upper bound
of nominal 𝜖= 0.3651 (or 𝜖= 0.5007 under classic conversion),

This work is licensed under the Creative Commons Attribution 4.0 International License. To view a copy of this license
visit https://creativecommons.org/licenses/by/4.0/ or send a
letter to Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.
Proceedings on Privacy Enhancing Technologies YYYY(X), 1–27
© YYYY Copyright held by the owner/author(s).
https://doi.org/XXXXXXX.XXXXXXX

whereas under the defense’s actual sensitivity the upper bound
is 𝜖= 0.6437 (or 𝜖= 0.8419 under classic conversion). These
figures represent theoretical conversion upper bounds, not exact
true values or outputs emitted by a deployment.
We make three contributions.

• Sensitivity atlas. We show that the known replace-one
upper bound of 2𝐶/(𝑁−2𝑘) is attained and prove a
dimension-independent
bound
for
fixed-denominator
trimming under add/remove adjacency (Section 3). We
also establish exact replace-one sensitivities for coordinate medians under joint ℓ2 clipping.
• Implementation and framework audit. A sensitivity registry sizes noise, a witness checker tests claimed
bounds, and a release ledger withholds un-noised telemetry. We audit seven frameworks and reconstruct the
FedML calibration under pinned assumptions (Sections 4
and 6).
• Empirical trade-offs. We report 43,200 runs across C1–
C19 (39,360 runs), C21 (2,560), and C22 (1,280). The fullparticipation studies include stress tests at calibrated noise.
C22 evaluates the sampled mechanism with a causal attacker (Section 5.8).

The platform admits coordinate-wise trimming under replaceone adjacency at full participation with a public cohort size. The
Poisson theorem and C22 evaluation concern a fixed-denominator
mechanism in a separate harness. Appendix B reports sampled DP-
FedAvg scaling, and Appendix C reports an empirical audit of sampled DP-FedAvg.

2
Model

We assume a trusted server executing secure client-level central
differential privacy against an eavesdropping observer. A trusted
coordinator collects updates from 𝑁clients, clips each update to
ℓ2 norm 𝐶, computes an aggregate, adds calibrated Gaussian noise,
and releases the privatized update. The observer inspects every
released model across all communication rounds. Up to 𝑛byz <
𝑁/2 clients may be Byzantine and submit arbitrary malicious updates [21].
Crucially, our formal DP bounds apply to the aggregation function over individual clipped uploads. In attacks such as IPM, ALIE,
Min-Max, and Fang, Byzantine updates are calculated using the
current round’s honest updates, meaning that Byzantine uploads
depend on honest clients’ data before aggregation. In this setting,
bounding upload sensitivity does not yield an end-to-end privacy
guarantee for a client’s private data if Byzantine clients act as an
un-noised leakage channel. We therefore label these empirical accuracy simulations as stress tests at calibrated noise, rather than
certified end-to-end privacy guarantees.
Because every client update (honest or Byzantine) is clipped
to ℓ2 norm 𝐶before aggregation, attacks are norm-bounded by


---

## Page 2

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

construction. This server-side clipping already blunts poisoning
even without differential privacy noise, though registered evaluations with loose clipping (Study C6, 𝐶∈{0.4, 2, 8}) show that
clipping is only part of the explanation: at benchmark strengths,
attacks remain mild for the un-noised mean even when 𝐶= 8 approaches honest norms (non-private robust benefit is unresolved
at 𝐶= 2, +0.40 points, and 𝐶= 8, +0.79 points), and trimming continues to cost under differential privacy (𝐷= −1.05 points under
IPM; 𝐷= −3.89 points under Fang; Appendix E.1). Server clipping blunts the tested large-norm attacks (Study C15): in an unclipped, non-private baseline, standard large-norm attacks drive
the unclipped mean to chance while trimming maintains accuracy,
but under clipping 𝐶= 0.4 and DP 𝜖= 1 the attacks move the
non-private mean by < 1 point and trimming provides no advantage (Appendix E.10). Our empirical study measures whether robust aggregation provides marginal benefit within that structural
constraint.

Definition 2.1 (Replace-one adjacency). Cohorts 𝒟, 𝒟′ with
|𝒟| = |𝒟′| = 𝑁are neighbours if they differ in the update of a
single client.

Definition 2.2 (Add/remove adjacency). Cohorts 𝒟, 𝒟′ are neighbours if one cohort equals the other plus one client update. Under
Poisson sampling with rate 𝑞, each client in a population 𝑁pop participates independently with probability 𝑞.

3
The sensitivity atlas

Calibrating the Gaussian mechanism requires bounding the global
ℓ2 sensitivity of the aggregation rule. For an aggregate 𝑓, the global
ℓ2 sensitivity is defined as

Δ2(𝑓) = sup
𝒟∼𝒟′ ‖𝑓(𝒟) −𝑓(𝒟′)‖2

over all neighbouring cohorts 𝒟∼𝒟′, where all client updates
satisfy ‖𝑥𝑖‖2 ≤𝐶.

3.1
Clipping around the current model is the
clipped mean

Centered clipping around the current global model reduces mathematically to the clipped mean. The platform measures each update
as a delta from the current global model and clips it there. One iteration of centered clipping with radius 𝜏around that point returns
𝑐+ 1

𝑁∑𝑖clip(𝑥𝑖−𝑐, 𝜏) with 𝑐= 0 in delta coordinates, which after
the 𝐶-clip is the mean clipped at min(𝐶, 𝜏). Its sensitivity is therefore the mean’s at clip min(𝐶, 𝜏): 2 min(𝐶, 𝜏)/𝑁under replace-one
and min(𝐶, 𝜏)/𝑁pub under add/remove with a fixed denominator.
This holds under both adjacencies and represents the mean under
another name, not a robust estimator. Centered clipping as proposed by Karimireddy et al. [32] clips around a momentum or previous aggregate; its sensitivity under DP is not established here.
Furthermore, carrying an un-noised centre across rounds causes
sensitivity to accumulate across the horizon. Over 𝑇= 25 rounds
with cohort 𝑁= 20 and radius 𝜏= 0.5, an adversarial trajectory
achieves a measured sensitivity ratio of 25.00× against the perround nominal bound with unclipped client updates (the setting
of the optimiser the counterexample targets). With updates preclipped to the norm bound, the measured ratio peaks at 3.00× and

Moving centre (unbounded)
Moving centre (pre-clipped)
Fixed centre (measured)
Per-round bound (0.05)

1.2

Anchor gap ‖ct −c0t‖2

1.0

0.8

0.6

0.4

0.2

0.0

0
5
10
15
20
25
Round t

Figure 1: Measured anchor gap by round versus the nominal
per-round bound over 25 rounds with cohort 𝑁= 20 and
radius 𝜏= 0.5. The unclipped moving-centre series accumulates drift linearly across rounds to 25.00× against the perround bound, whereas the pre-clipped series peaks at 3.00×
and cannot grow without bound.

cannot grow without bound, because the centre then stays within
the clipping ball; the per-round bound is still breached, so the rule
is refused (Table 1, Figure 1).

3.2
The trimmed mean

The coordinate-wise trimmed mean admits a bounded replaceone sensitivity scaled by the number of retained clients. The
coordinate-wise trimmed mean sorts each coordinate’s 𝑁values,
drops 𝑘from each end and averages the remaining 𝑁−2𝑘entries. The implementation computes 𝑘= ⌊𝛽𝑁⌋in floating point,
and the noise sizing uses the same computation, so the bound
below holds with 𝑘as computed. In one dimension, Bun and
Steinke [14, arXiv:1906.02830, Proposition 40] established the
dataset-dependent local sensitivity of the scalar trimmed mean; its
supremum over [−𝐶, 𝐶]𝑛is the global sensitivity 2𝐶/(𝑛−2𝑘). In
concurrent work, Xiang et al. [53] also derived the upper bound
2𝐶/(𝑁−2𝑘) for ℓ2-clipped vectors in ℝ𝑑. Our theoretical contribution is Theorem 3.2, which establishes that this bound is attained
(Proposition A.3). Furthermore, we show that the coordinate median’s sensitivity is exactly 2𝐶or 𝐶independent of dimension 𝑑
(Proposition A.4; [53] report 2𝐶√𝑑in a setting where Byzantine
inputs need not be clipped), and demonstrate that the replace-one
argument does not carry over to add/remove adjacency: the naive
fixed-denominator bound is breached.

Lemma 3.1. Let 𝑢, 𝑢′ ∈ℝ𝑁differ only in entry 𝑚. For any set 𝐼of
ranks, |∑𝑖∈𝐼𝑢(𝑖) −∑𝑖∈𝐼𝑢′
(𝑖)| ≤|𝑢𝑚−𝑢′𝑚|.

PRoof sKetch. Assume 𝑢′𝑚= 𝑢𝑚+ 𝛿with 𝛿≥0. Each order
statistic is non-decreasing in each input, so every 𝑢′
(𝑖) −𝑢(𝑖) ≥0,
and these differences sum to 𝛿because the order statistics sum to
the inputs. Any subset of ranks therefore moves by between 0 and
𝛿. Swap roles if 𝛿< 0.
□


---

## Page 3

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

TheoRem 3.2 (Replace-one sensitivity of the tRimmed
mean). Under replace-one adjacency with fixed 𝑁and integer trim
count 𝑘= int(𝛽𝑁) < 𝑁/2 (equal to ⌊𝛽𝑁⌋in exact arithmetic; see
Appendix A.6),

Δ2(Trim𝛽) ≤
2𝐶
𝑁−2𝑘,

and the bound is attained (Proposition A.3).

PRoof sKetch. Because 𝑁is fixed, the retained window is the
fixed rank set {𝑘+ 1, … , 𝑁−𝑘}. By Lemma 3.1, on each coordinate
𝑗the window sum moves by at most |𝑥𝑚𝑗−𝑥′
𝑚𝑗|. Summing squares
over 𝑗gives ‖𝑓(𝒟)−𝑓(𝒟′)‖2 ≤‖𝑥𝑚−𝑥′𝑚‖2/(𝑁−2𝑘) ≤2𝐶/(𝑁−2𝑘).
For tightness, place 𝑘clients at −𝐶𝑒1, 𝑁−2𝑘−1 at 0 and 𝑘+ 1
at +𝐶𝑒1, and move one client from +𝐶𝑒1 to −𝐶𝑒1: the window sum
moves from +𝐶to −𝐶.
□

The derivation is given in Appendix A, and tightness is established in Proposition A.3. An independent proof check and
numerical check across 81,648 configurations recorded in results/atlas/trimmed_mean_bound_check.json evaluated the
bound with maximum ratio 1.0000, with the tightness witness
matching the bound in all 27,216 witness evaluations.

TheoRem 3.3 (Add/Remove sensitivity with a fixed denominatoR). Fix a public trim count 𝑘≥1 and a public denominator
𝐷= 𝑁pub −2𝑘> 0. Let 𝑆(𝒟) be the coordinate-wise sum after
trimming 𝑘values per tail, with 𝑆(𝒟) = 0 when |𝒟| ≤2𝑘. For
𝒟′ = 𝒟∪{𝑥} and 𝑛= |𝒟| ≥2𝑘,

‖𝑆(𝒟′) −𝑆(𝒟)

𝐷
‖
2
≤𝐶

𝐷√2 −
1
𝑛−𝑘+ 1.

The difference is zero for 𝑛< 2𝑘. The finite-𝑛bound is attained when
𝑑≥2𝑛, and √2𝐶/𝐷bounds sensitivity uniformly over cohort sizes.

The proof in Appendix A.7 bounds the displacement using the
joint norm budgets of the old and new clients. The naive bound
𝐶/𝐷fails because the insertion can bring a different client’s boundary value into the sum on each coordinate. Recorded witnesses attain 1.3413 and 1.1180 times 𝐶/𝐷.

Amplification under Poisson sampling. At each round, independently sample clients at a public rate 𝑞and release the fixeddenominator trimmed sum plus Gaussian noise with coordinate
standard deviation 𝑧√2𝐶/𝐷. The zero-sum convention applies on
small cohorts and the mechanism still adds the same noise. Conditional on prior releases, assume that a change to one honest client
can change only its own clipped upload. The sampled Gaussian
mechanism theorem then bounds each round’s RDP, and adaptive
composition accounts for the model transcript [41, 42]. Only the
noised outputs and their post-processing enter the public transcript. The server keeps sample membership, realised cohort sizes,
and data-dependent failure signals internal. The sampled research
harness implements this model release. The platform still refuses
this robust rule under add/remove adjacency.

Remark 1 (Fixed-size subsampling). Sampling a public fixed
number of clients without replacement preserves the replaceone sensitivity in Theorem 3.2. Amplification under substitution
adjacency uses a separate accountant [9, 52], which we leave
unevaluated.

)

2.0

Mean: 2C/N (analytic)

Trimmed: 2C/(N −2k) (analytic, β = 0.2)

ℓ2 sensitivity (C = 1)

Median: 2C (odd/lower)

1.5

Median: C (even interp.)

1.0

0.5

0.0

20
40
60
80
100
Cohort size N

Figure 2: Analytic ℓ2 sensitivity curves versus cohort size 𝑁
for mean (2𝐶/𝑁), coordinate-wise trimmed mean (2𝐶/(𝑁−
2𝑘), 𝛽= 0.2), and coordinate median (2𝐶for odd/lower, 𝐶for
even interpolated) at clipping threshold 𝐶= 1. Curves are
analytic evaluations from the formulas, labelled as such.

3.3
Median and Krum

Median- and selection-based aggregation rules incur sensitivity
that does not shrink with 𝑁, preventing practical DP utility. The
coordinate median has Δ2 = 2𝐶for odd 𝑁and the lower median,
and 𝐶for the interpolated median on even 𝑁(Proposition A.4, Appendix A.5); Krum incurs Δ2 = 2𝐶(sketch + witness; brute force
on the platform implementation attains 2𝐶). Specifically, for odd
𝑁= 2𝑚+1, placing 𝑚+1 clients at −𝐶and 𝑚at +𝐶on one coordinate yields median −𝐶. Replacing one client at −𝐶with +𝐶leaves
𝑚clients at −𝐶and 𝑚+1 at +𝐶, which moves the median from −𝐶
to +𝐶and establishes Δ2 = 2𝐶. For an even cohort size 𝑁= 2𝑚
under the lower median convention, placing 𝑚clients at −𝐶and
𝑚at +𝐶similarly shows that replacing one −𝐶by +𝐶switches
the lower median from −𝐶to +𝐶(Δ2 = 2𝐶). For the interpolated
median (𝑢(𝑚)+𝑢(𝑚+1))/2 on even 𝑁= 2𝑚, the same configuration
shifts the output from 0 to +𝐶, attaining Δ2 = 𝐶. The sensitivity
lower bound bounded away from 𝑂(1/𝑁) is a known property of
median rules [45], and Proposition A.4 establishes the exact bound
for each convention. For Krum, the output is one client’s clipped
update, so Δ2 ≤2𝐶trivially; two balanced clusters at ±𝐶𝑒1 can be
arranged such that replacing a single client switches the selected
update, inducing a shift of 2𝐶(sketch), so Δ2 = 2𝐶. Because the
sensitivity of these rules does not decrease with cohort size 𝑁, calibrating Gaussian noise requires scale 𝜎proportional to 𝐶, destroying utility at any useful 𝜖.

Other rules. The atlas leaves the global sensitivities of Multi-
Krum, Bulyan, centered clipping with multiple inner iterations,
and adaptive clipping driven by an un-noised quantile unresolved.
Bulyan’s coordinate-wise selection can combine components from
different clients, so Krum’s argument that its output lies in the
clipping ball does not apply.


---

## Page 4

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

Table 1: Atlas rows with a derivation or a record. “Sketch” marks an argument that is not a complete proof.

Rule
Adjacency
Δ2
Support
Central DP

Mean (FedAvg)
replace-one
2𝐶/𝑁
derivation
admitted
Mean, fixed denominator
add/remove
𝐶/𝑁pub
derivation
admitted
Clipping around current model
(one iteration)
both
2 min(𝐶, 𝜏)/𝑁
(replaceone);
min(𝐶, 𝜏)/𝑁pub
(add/remove)

Trimmed mean
replace-one
2𝐶/(𝑁−2𝑘)
Theorem 3.2; check
admitted (𝑞= 1, public 𝑁)
Trimmed sum, fixed denominator
add/remove
≤√2𝐶/(𝑁pub −2𝑘)
Theorem 3.3
refused by platform
Clipping around an un-noised
centre carried across rounds
replace-one
accumulates across rounds;
per-round bound breached
record (witness)
refused

Coordinate median
replace-one
2𝐶(odd 𝑁); 𝐶(even, interpolated)
Proposition A.4
refused

Krum
replace-one
2𝐶
sketch + witness
refused

4
Claim checker and release ledger
4.1
Registry

The platform gates differential privacy behind a mandatory sensitivity registry. When the noise multiplier 𝑧> 0, the strategy looks
up a registered sensitivity claim for its (rule, adjacency) pair and
sizes Gaussian noise as 𝜎= 𝑧⋅Δ2 from that claim. Any pair without
a registered claim is refused at construction.

4.2
Witness search

The claim checker searches for neighbouring client cohorts whose
outputs violate a claimed sensitivity bound. The checker is a
regression and falsification aid, not a proof tool: discovering an
empirical witness falsifies an unsound sensitivity claim, but failing
to find a witness cannot prove a bound. It combines structured
constructions (opposed vectors, saturated coordinates, trimmingboundary and median-split configurations, plus mixed-owner
search for add/remove) with randomized search. Because several
structured constructions were implemented after identifying counterexamples, they serve as regression tests rather than automated
discovery; we therefore report structured and random detections
separately.
Structured search finds all 5 of 5 planted defects, and the
checker’s guided randomized mode also reports 5 of 5 detections
(Table 2, Figure 3). However, that randomized count does not
reflect a generic search because it relies on defect-specific assumptions: multi-round unrolling for the un-noised centre carried
across rounds, out-of-clip inputs for the quantile, and a fixed
differing client for the weighted mean. Removing those assumptions eliminates those detections. We also evaluate an independent defect-agnostic generic search. Evaluated across 3 seeds (42,
101, and 2026) using 5 fixed distributional families per target, the
generic search detects 3 of 5 planted defects with 0 false alarms out
of 4 sound paths. The generic search misses the un-noised centre
carried across rounds (an inter-round drift defect not observable
in a single round) and the un-noised quantile (which requires
coordinated order-statistic alignment across clients). Sound paths
in the planted suite raised 0 false alarms out of 4. Table 2 identifies

derivation (Sec. 3)
admitted (as the mean)

Nominal claim (1.0 × )

Reported weight mean

Structured mode

Random mode

Cohort noise sizing

Un-noised quantile

Un-noised anchor

Nominal trim sens.

0
5
10
15
20
Breach factor (× claimed sensitivity)

Figure 3: Breach factor per defect in the planted-defect suite
across 5 defects under structured versus random witness
modes. The random mode reuses the harness’s per-defect
setup and is not a generic search.

the target evaluated for each defect: one defect (realised_cohort_noise_sizing) targets a test re-implementation, while the
other four drive shipped functions directly.

4.3
Release ledger

The release ledger enforces differential privacy accounting by withholding un-noised telemetry and failure metadata. Under differential privacy with the release ledger enabled in strict mode, the
strategy withholds every un-noised intermediate statistic: clip rate,
mean shrinkage, pre-noise norms, and per-stage execution timings.
Under add/remove adjacency, the reporting count |𝑆𝑡| depends on
client sampling, so the release ledger also withholds the aggregated count, dropped client lists, and filtered client lists. On execution failure paths under differential privacy (such as invalid updates, mismatched cohorts, empty cohorts without a fixed denominator, or failed precondition checks), the strategy withholds these
fields and emits an error message containing no client count. If


---

## Page 5

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

Table 2: Planted-defect suite. Each cell gives the largest breach factor found and the kind of witness that found it; “structured”
means a construction written for the case, and the random mode reuses the harness’s per-defect setup, so it is not a generic
search. Records: planted_defect_suite_structured.json and planted_defect_suite_random.json.

Case
Target
Structured on
Random mode

realised-cohort noise sizing
reimplementation
2.50× (structured)
2.37× (random)
reported-weight mean
composed_strategy.reduce_deltas
6.90× (structured)
6.55× (random)
trimmed mean nominal sensitivity
robust_aggregation.trimmed_mean
1.67× (structured)
1.11× (random)

un-noised
anchor
across
rounds
ad_fedadam.ad_fedadam_step
10.00× (structured)
1.78× (random)

un-noised adaptive quantile
robust_aggregation.adaptive_centered_c
lip
20.40× (structured)
3.85× (random)

sound centered clip replaceone (sound)
robust_aggregation.centered_clip
not found
not found

sound
fixed-denominator
mean add-remove (sound)
ComposedStrategy._pipeline
not found
not found

sound
mean
replace-one
(sound)
composed_strategy.reduce_deltas
not found
not found

sound
trimmed
mean
replace-one (sound)
robust_aggregation.trimmed_mean
not found
not found

differential privacy is enabled but the calibrated noise scale is nonpositive, the round is refused rather than released without noise.
Strict mode returns the noised update and suppresses the listed diagnostics. Its privacy scope also depends on which round outcomes
the enclosing application publishes. However, simulation experiments ran with the ledger relaxed (strict_dp_ledger=False) to
collect evaluation telemetry; the platform’s strict path (strict_dp_ledger=True) is distinct and enforces complete withholding
of un-noised intermediate statistics. An empirical canary audit on
synthetic data evaluating leakage bounds for sampled DP-FedAvg
only is reported in Appendix C.

5
Empirical Evaluation: When Is Robust
Aggregation Worth Its Privacy Price?

Does Byzantine-robust aggregation improve test accuracy under
poisoning at noise levels calibrated for the replace-one mechanism? We evaluate this question across nineteen historical studies (C1–C19, 39,360 total runs across the historical project), all
pre-registered except the initial sign-flip study (committed after runs) and the CIFAR-10 replication (run from a design note),
both subsequently confirmed under pre-registered forty-seed repeats (Study C10). These comprise three initial suites (3,360 runs),
the price-map study (Section 5.5), the evasion-attack study (Section 5.6), and fourteen limits and robustness studies (Section 5.7,
Appendix E). Crucially, in attacks where malicious updates depend on current honest updates, bounding upload sensitivity does
not yield end-to-end DP from raw client data; our simulations
are stress tests at calibrated noise, executed with strict_dp_ledger=False (distinct from the platform’s strict path; synthetic
canary in Appendix C covers sampled DP-FedAvg only).

)

5.1
Method: Protocol Design and
Pre-Registration

The evaluation comprises three factorial suites (3,360 total runs
across 10 configurations and 20 disjoint seeds per Kermany suite,
alongside 1 configuration across 20 disjoint seeds for the CIFAR-10
replication): primary IPM, sign-flip replication, and CIFAR-10 replication. The protocol measures the effect of trimming at noise levels
calibrated for the single-upload replace-one guarantee. In the evaluation, target 𝜖and DP arm labels refer to those calibrations.
Four aggregation arms evaluate conditions 𝑄𝑖𝑗, where index 𝑖∈
{0, 1} indicates DP noise off (𝑖= 0, 𝑧= 0) or on (𝑖= 1, calibrated
𝑧), and 𝑗∈{0, 1} indicates the aggregator (clipped mean for 𝑗=
0, coordinate-wise trimmed mean for 𝑗= 1): 𝑄00 (clipped mean,
𝑧= 0); 𝑄10 (clipped mean with calibrated Gaussian noise); 𝑄01
(trimmed mean, 𝛽= 0.2, 𝑧= 0); and 𝑄11 (trimmed mean, 𝛽= 0.2,
with noise sized to 2𝐶/(𝑁−2𝑘)). Each arm is evaluated clean (𝑄cln
𝑖𝑗)
and under attack (𝑄att
𝑖𝑗).
Primary Comparison and Decision Rule: The primary comparison evaluates 𝑄att
11 −𝑄att
10 under IPM (𝑁= 80, target 𝜖=
1, 𝛿= 10−5, 𝑞= 1, replace-one adjacency, IID partition, 20%
Byzantine attackers with 𝑛byz = 16, IPM scale 4, server clipping
𝐶= 0.4). Training uses 𝛽= 0.2, 8 rounds, 5 local epochs, and
learning rate 0.5 on balanced Kermany chest X-ray representations
across 20 repetitions on disjoint seeds (base seed 5,000). Noise multiplier 𝑧is calibrated via RDP [41] with classic conversion 𝜖=
min𝛼[RDP(𝛼)+ln(1/𝛿)/(𝛼−1)]. A claim of robust benefit is admitted if and only if the two-sided 95% Student-𝑡confidence interval
excludes zero. Multiplicity adjustments via Holm-Bonferroni and
Bonferroni were applied post hoc across the family of 3 secondary
contrasts (𝛼adj = 0.0167, 𝑡crit = 2.625).

Accounting slack. For the full-participation eight-round setting
with 𝛿= 10−5 and target 𝜖= 1, classic RDP calibration uses
𝑧= 13.8636. The analytic Gaussian composition bound uses 𝑧=


---

## Page 6

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

10.5518 for the same target, or bounds 𝜖by 0.7415 at the recorded
𝑧[17]. A matched recalibration scales the noise for both rules by
the same factor and preserves their noise ratio. The historical utility experiments used the recorded classic-RDP noise scales, so their
rankings under tighter calibration remain unmeasured.

5.2
Results: Primary Comparison under IPM

Server clipping 𝐶= 0.4 sits far below honest update norms (8.0
to 10.1), clipping updates by 20 to 25× and blunting vector scaling.
Server clipping blunts the tested large-norm attacks (Study C15,
Appendix E.10). As registered, the primary comparison 𝑄att
11 −𝑄att
10
under IPM yields a mean difference of −0.73 percentage points
(SD 2.20, 95% CI [−1.76, +0.30]), which contains zero and yields
the registered outcome unresolved (MDE 1.45 at 80% power). Although the endpoint is round 8, the contrast is negative in 7 earlier
rounds (round 7: -1.25 points, CI [-1.91, -0.59], while clean mean
rises from 70.15 to 71.99 points).
Table 3 reports all confirmatory secondary contrasts. Every finding survives adjustment across family size |ℱ|
=
3
(𝑡crit = 2.625). Non-private robust benefit 𝑄att
01 −𝑄att
00 is positive (+1.34 points, CI [+0.46, +2.21], Holm 𝑝= 0.0014). Attacked
interaction is negative (−2.06 points, CI [−3.53, −0.60], Holm
𝑝= 0.0015), and clean interaction is negative (−6.08 points, CI
[−9.61, −2.55], Holm 𝑝= 0.0007). Three core mechanisms explain these results: (i) Trimming dampens attack damage but
pays upfront: Trimming reduces IPM degradation from +9.47
to +3.79 points (59.9% reduction), but its 1.67× higher sensitivity
(2𝐶/(𝑁−2𝑘) = 0.0167 vs 2𝐶/𝑁= 0.0100) requires a 1.67× larger
noise scale 𝜎, starting 6.4 points lower clean. (ii) Defenses compound negatively: Combining DP noise with trimming causes
an excess drop relative to additive baselines (clean interaction
−6.08 points, CI [−8.89, −3.26]; attacked interaction −2.06 points,
CI [−3.23, −0.89]). (iii) Server clipping limits damage without
noise: In noise-free training (𝑧= 0), IPM degrades clipped mean
by +0.43 points (CI [−0.46, +1.32], unresolved), while trimmed
mean scores higher under attack than clean (81.03 vs 79.80 points,
degradation −1.23 points, verdict negative). Trimming achieves a
+1.34 point advantage without noise (𝑄att
01 −𝑄att
00 , CI [+0.64, +2.03]).
The mechanism behind the observed increases in accuracy under
attack remains unresolved. Communication bandwidth is identical
across arms (5.44 MB per run at 𝑁= 80, transferring 4, 250 bytes
per client round), and execution time ranges from 0.66 to 0.67 seconds per run.

5.3
Results: Replication under Sign-Flip

The sign-flip replication evaluated updates multiplied by 𝜆SF =
−4.0 prior to clipping 𝐶= 0.4. Sign-flip attackers submit angularly dispersed vectors originating from local shards. As registered
(𝑁= 80, 𝜖= 1, 20 seeds, base seed 8,000), the contrast 𝑄att
11 −𝑄att
10
yields −0.94 percentage points (SD 2.56, 95% CI [−2.14, +0.26],
verdict unresolved, MDE 1.69). However, a registered forty-seed
repeat with fresh seeds (Study C10, Appendix E.5) resolves a cost
(𝐷= −1.67 points, CI [-2.44, -0.90]), indicating that the twentyseed unresolved verdict reflected statistical power. Under DP,
trimming dampens sign-flip degradation from +10.09 to +5.03
points (50% reduction), but begins 6.0 points lower clean (𝑄cln
11 vs

𝑄cln
10 ) due to 1.67× sensitivity inflation (clean interaction −5.66
points, CI [−7.56, −3.77]). Without noise, attacks induce negligible degradation (−0.05 and −0.29 points), and non-private benefit
is unresolved (−0.10 points, adjusted CI [−1.01, +0.82], Holm
𝑝= 0.7862).

5.4
Replication on CIFAR-10

On CIFAR-10 (50,000 train and 10,000 test images, 10 classes, linear head 5,130 parameters, 5× higher dimensionality, learning
rate 0.05), the primary contrast 𝑄att
11 −𝑄att
10 under 20% IPM attack
(𝑁= 80, 𝜖= 1, 20 seeds) yields -1.40 percentage points (SD 0.28,
95% CI [-1.53, -1.27], verdict negative). Trimming achieves a nonprivate benefit without noise (𝑄att
01 −𝑄att
00 = +2.42 points, CI [+2.29,
+2.55], verdict positive) and reduces attack degradation under DP
from 6.6 to 0.8 points (88% reduction). However, trimmed mean
begins 7.2 points lower clean (𝑄cln
11 vs 𝑄cln
10 ), and spherical Gaussian
noise norms scale with √𝑑, amplifying sensitivity penalties. Both
private models operate in a low-utility regime close to chance
(1/10 or 10%, reaching 16.27 and 14.87 points under attack). A
forty-seed repeat (Study C10) confirmed this cost (𝐷= −1.49
points, CI [-1.59, -1.39]). What transfers across domains is the
privacy penalty (2𝐶/(𝑁−2𝑘) and noise scale 𝜎depend only on
𝑁, 𝑘, 𝐶, 𝜖, 𝛿), whereas accuracy levels and damage sizes depend on
dataset signal-to-noise ratio.

5.5
Price Map Across Cohort Sizes and Privacy
Budgets

Under replace-one sensitivity 2𝐶/(𝑁−2𝑘), noise falls with cohort
size 𝑁and privacy budget 𝜖. Degradation of the private clipped
mean is +8.12 points (CI [+6.27, +9.97]) at 𝑁= 80, 𝜖= 1 vs +4.69
points (CI [+3.17, +6.21]) at 𝑁= 320, 𝜖= 1 and +0.84 points (CI
[+0.26, +1.42]) at 𝑁= 80, 𝜖= 8. Because splitting 2,682 images
confounds 𝑁with per-client volume (33–34, 16–17, 8–9 images),
Study C9 resolves this by holding volume fixed. The fourth registered study evaluated 𝜖∈{1, 2, 4, 8} × 𝑁∈{80, 160, 320} (40
seeds each, 3,840 runs, 0 failures). Primary hypothesis 𝐻1 models
𝐷= 𝑄att
11 −𝑄att
10 via OLS: 𝐷= 𝑏0+𝑏1 log2(𝜖)+𝑏2 log2(𝑁/80)+error
with HC3 errors. Both slopes hold: 𝐷rises by +0.87 points per doubling of 𝜖(CI [+0.62, +1.11], Holm CI [+0.59, +1.14], Holm 𝑝=
2.16 × 10−11) and by +0.47 points per doubling of 𝑁(CI [+0.16,
+0.79], Holm CI [+0.16, +0.79], Holm 𝑝= 0.0035; under clustered
errors, 𝑝= 0.0285, on configuration means 𝑝= 0.0625).
Across 12 configurations, trimming pays after Holm adjustment
at four configurations with 𝜖∈{4, 8}: 𝑁= 160 (+0.82 points, CI
[+0.23, +1.42] and +1.13 points, CI [+0.52, +1.73]) and 𝑁= 320
(+1.26 points, CI [+0.70, +1.81] and +1.50 points, CI [+0.79, +2.20]).
Trimming costs at 𝜖= 1 for 𝑁∈{80, 160} (-1.02 points, CI [-1.68,
-0.36] and -2.35 points, CI [-3.81, -0.89]) and at 𝜖= 2 for 𝑁= 80 (-
1.66 points, CI [-2.82, -0.51]); the other 5 are unresolved (Figure 4a).
In the fixed-volume design (Study C9, Appendix E.4), trimming
pays at 𝑁= 320 for 𝜖≥4 after Holm (𝐷= +1.36 points at 𝜖= 4,
CI [+0.67, +2.04]; 𝐷= +1.50 points at 𝜖= 8, CI [+0.83, +2.18]),
but is unresolved at 𝑁= 160 (𝐷= +0.91 at 𝜖= 4, CI [+0.04,
+1.79]; 𝐷= +0.60 at 𝜖= 8, CI [-0.26, +1.47]; slope 𝑏2 = +0.96
points, Holm 𝑝= 1.99 × 10−8; at 𝜖= 1, 𝐷= −1.10, −3.28, −0.30).
A registered noise-matched test at 𝑁= 320, 𝜖= 0.5 (Study C12,


---

## Page 7

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

Table 3: Confirmatory Paired Contrasts on Balanced Kermany (𝑁= 80, 𝜖= 1.0, 𝛿= 10−5, 𝑞= 1, 20 seeds). Evaluated at 8 rounds,
5 local epochs, clipping bound 𝐶= 0.4, trimmed-mean 𝛽= 0.2, and IPM scale 4 at 20% attackers. Values are percentage points
of test accuracy with two-sided 95% Student-𝑡confidence intervals and family-wise multiplicity adjustments. The primary
comparison 𝑄att
11 −𝑄att
10 under attack is a single pre-registered hypothesis test (𝑚= 1). For confirmatory secondary contrasts
(𝑚= 3, Bonferroni 𝛼= 0.0167, 𝑡crit = 2.625), all conclusions survive adjustment.

Contrast / Metric
Mean
Std Dev
95% CI
Adj. 95% CI
Holm / Nom. 𝑝
Verdict

Pre-registered Primary Comparison (single pre-registered test):
𝑄att
11 −𝑄att
10 (robust benefit, DP on)
-0.73
2.20
[-1.76, +0.30]
—∗
0.1560 (nom.)
unresolved

Confirmatory Secondary Contrasts (𝑚= 3, Bonferroni 𝑡crit = 2.625):
𝑄att
01 −𝑄att
00 (robust benefit, DP of)
+1.34
1.48
[+0.64, +2.03]
[+0.46, +2.21]
0.0014
positive
Attacked interaction (𝑄att
11 −𝑄att
10 −𝑄att
01 + 𝑄att
00 )
-2.06
2.49
[-3.23, -0.89]
[-3.53, -0.60]
0.0015
negative
Clean interaction (𝑄cln
11 −𝑄cln
10 −𝑄cln
01 + 𝑄cln
00 )
-6.08
6.02
[-8.89, -3.26]
[-9.61, -2.55]
0.0007
negative

Per-Cell Attack Degradation (𝑄cln
𝑖𝑗
−𝑄att
𝑖𝑗, full family 𝑚= 7, 𝑡crit = 3.014):
Degradation 𝑄00 (𝑄cln
00 −𝑄att
00 , clipped mean)
+0.43
1.90
[-0.46, +1.32]
[-0.85, +1.71]
0.3271
unresolved
Degradation 𝑄10 (𝑄cln
10 −𝑄att
10 , clipped mean + noise)
+9.47
7.14
[+6.13, +12.81]
[+4.66, +14.28]
7.28 × 10−5
positive
Degradation 𝑄01 (𝑄cln
01 −𝑄att
01 , trimmed mean)
-1.23
1.70
[-2.02, -0.43]
[-2.37, -0.08]
0.0088
negative
Degradation 𝑄11 (𝑄cln
11 −𝑄att
11 , trimmed mean + noise)
+3.79
4.15
[+1.85, +5.74]
[+0.99, +6.59]
0.0032
positive

∗The primary comparison is a single pre-registered hypothesis test (𝑚= 1); its 𝑝-value is nominal. Secondary contrasts are adjusted for family size 𝑚= 3 (𝑡crit = 2.625).
Degradation metrics are adjusted across the full family of 𝑚= 7 secondary metrics (𝑡crit = 3.014). All conclusions survive multiplicity adjustment.

Attack damage avoided (accuracy points)

(a) Factorial difference D (accuracy points)

-1.29

-0.17

+1.26

+1.50

Mean D (accuracy points)

[-2.67,
+0.09]

[-1.42,
+1.09]

[+0.70,

[+0.79,

+1.81]

+2.20]

Cohort size N

-2.35

+0.06

+0.82

+1.13

[-3.81,

[-0.86,
+0.98]

[+0.23,

[+0.52,

-0.89]

+1.42]

+1.73]

−1

-1.02

-1.66

+0.15

+0.04

[-1.68,

[-2.82,

[-0.43,
+0.72]

[-0.49,
+0.58]

-0.36]

-0.51]

−2

−2

1
2
4
8
Differential privacy budget ε

𝐷= −2.69 points, CI [-3.72, -1.65]) supports noise level, not cohort
size, as the explanation for the dip at 𝑁= 160, 𝜖= 1 (7 vs 4 failures,
𝑝= 0.25). At 𝑁= 320, 𝜖= 4, the attack raised the trimmed mean’s
accuracy (-1.12 points, CI [-1.62, -0.61]). Figure 4b illustrates the
mechanism: clean noise cost shrinks as 𝜖and 𝑁grow, allowing
modest damage avoided to outweigh it.

)

(b) Clean cost vs. attack damage avoided

Trimming pays (D > 0)

Break-even
ε = 1

ε = 2
ε = 4

ε = 8
N = 80

N = 160

N = 320

Trimming costs (D < 0)

−2
0
2
4
6
Clean cost of trimming, Q10 −Q11 (accuracy points)

5.6
Results: Robustness Against Evasion
Attacks

We evaluated three canonical evasion attacks at 𝑁= 80, 𝜖= 1
(3 configurations, 40 seeds each, 960 runs, 0 failures): primary
ALIE [11] (𝑧ALIE = 0.4888, NeurIPS 𝑧ALIE = 0.2777), secondary
Min-Max [48], and secondary Fang’s attack [22] (𝑏= 2). Under
ALIE, paired difference is 𝐷= −4.88 percentage points (CI [-5.93,
-3.83], verdict trimming costs). Across secondaries, 𝐷= −6.45
points for Min-Max (CI [-7.92, -4.97], Holm verdict trimming

Figure 4: Price map for coordinate-wise trimmed mean with Gaussian noise calibrated for replace-one adjacency across cohort
sizes 𝑁∈{80, 160, 320} and privacy budgets 𝜖∈{1, 2, 4, 8} (12 configurations, 40 seeds each, 3,840 total runs). (a) Factorial paired
difference 𝐷= 𝑄att
11 −𝑄att
10 (percentage points, final round) under 20% IPM attack, with configuration means and 95% confidence
intervals; bold borders denote Holm-adjusted significance (4 pays, 3 costs, 5 unresolved). (b) Mechanism breakdown: clean cost
of trimming (𝑄cln
10 −𝑄cln
11 ) versus attack damage avoided with calibrated Gaussian noise ((𝑄cln
10 −𝑄att
10 ) −(𝑄cln
11 −𝑄att
11 )) with 95%
confidence intervals; dashed diagonal marks break-even (𝐷= 0). Clean noise cost shrinks as 𝑁and 𝜖grow; attack damage
avoided is resolved in some configurations and unresolved in others.


---

## Page 8

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

costs) and 𝐷= −4.40 points for Fang (CI [-5.21, -3.60], Holm
verdict trimming costs). Attack damage avoided under DP is indistinguishable from zero (ALIE -0.28 points, CI [-0.83, +0.26];
Min-Max -0.40 points, CI [-1.47, +0.67]; Fang +0.51 points, CI
[-0.70, +1.73]). Clipped mean degradation is -0.86 points for ALIE,
+1.26 for Min-Max, and +4.67 for Fang; private trimmed mean
moves similarly (-0.58, +1.66, +4.16 points). Non-private benefits
without noise are unresolved for ALIE (+0.10 points, CI [-0.46,
+0.66]) and Fang (-0.10 points, CI [-0.61, +0.41]), and negative for
Min-Max (-0.48 points, CI [-0.88, -0.09]).

5.7
Robustness of Findings Across Limits
Studies

Fourteen further registered studies (Studies C6–C19, nineteen studies and 39,360 runs in total across historical project) systematically
tested clipping thresholds, attacker ratios, client data heterogeneity, per-client volume, repeat sample sizes, training horizons, noise
matching, per-rule hyperparameter tuning, extended tuning grids,
unclipped baseline attacks, adaptive clip-respecting attacks, and
cohort scaling up to 𝑁= 640. Across all 48 historical settings in
the limits panel at 𝜖= 1 under full participation, trimming resolves
as a cost in 33, remains unresolved in 13, and pays in 2 under studylocal adjustments (Appendix E). Across all 55 registered historical
tests at 𝜖= 1, joint Holm adjustment yields 2 pays, 33 costs, and
20 unresolved at full participation. In a sensitivity analysis pooling repeat tests into 47 comparison units, Holm adjustment yields
3 pay, 30 cost, and 14 unresolved.
Against standard attacks up to 𝑁= 640 (Study C19), no configuration shows a clear gain. Against an adaptive clip-respecting
attack (Studies C16–C18), trimming resolves small gains at 160 and
320 clients (+2.93 and +2.38 points) between heavily damaged models and costs at 640 (-1.26 points, trend slope 𝑏1 = −2.10 points,
CI [-3.05, -1.14], 𝑝= 2.41 × 10−5), while paying at 𝑁= 80 under 𝜖= 4 (𝐷= +6.21 points, Study C17). In unclipped baselines
(Study C15), trimming provides decisive benefit (𝐵𝑈= +22.53,
+24.57, +24.34 points), but under clip 𝐶= 0.4 and DP 𝜖= 1,
trimming resolves as a cost (𝐷= −1.55, −1.55, −2.40 points). Under separately tuned hyperparameters on held-out validation data
(Study C13), trimming costs at 𝑁= 80 (𝐷tuned = −2.04 points,
CI [-2.92, -1.17]) and 𝑁= 160 (𝐷tuned = −1.84 points, CI [-2.54,
-1.13]) at 𝜖= 1, while paying at 𝑁= 320, 𝜖= 4 (𝐷tuned = +0.71
points, CI [+0.22, +1.20]); an extended grid (Study C14) confirmed
this cost (𝐷tuned = −2.37 points, CI [-3.05, -1.68]). Against a trimaware attack (Study C21), trimming resolves as a cost across all
three evaluated configurations (𝐷= −1.71 at 𝑁= 80, 𝜖= 4;
𝐷= −7.82 at 𝑁= 320, 𝜖= 1; 𝐷= −6.51 at 𝑁= 80, 𝜖= 1;
non-private difference Δ𝑄att
01 = +4.60).

5.8
Poisson Participation (Study C22)

On balanced Kermany, C22 used a public reference population size
of 320 clients, 𝑞∈{0.25, 0.50}, fixed 𝑘= ⌊𝛽𝑞𝑁⌋with 𝛽= 0.20, and
target (𝜖, 𝛿) = (1, 10−5). The fixed 20% malicious coalition used
its own data and prior noised releases. Each rate used 80 matched
seeds across the clean and attacked factorial cells (1,280 runs total). Both mechanisms used sampled Gaussian RDP. The mean used

Clean
Attacked

Test accuracy (%)

Q00
Q10
Q01
Q11
(a) IPM

Q00
Q10
Q01
Q11
(b) Sign-Flip

Figure 5: Per-cell test accuracy (clean versus attacked) for
the 80-client cohort at target 𝜖= 1.0 with 95% confidence
intervals across 20 seeds. Cells correspond to the factorial
combinations of differential privacy and trimmed-mean aggregation.

sensitivity 𝐶/(𝑞𝑁) and trimming used √2𝐶/(𝑞𝑁−2𝑘) from Theorem 3.3. Accounting covers the noised model transcript under fixed
client shards and public parameters. The adjacency concerns the inclusion of one honest contribution in training. Diagnostics remain
internal.
Under attack, trimming changes final accuracy by +2.19 percentage points at 𝑞= 0.25 (nominal 95% CI [+0.91, +3.47], Holm
𝑝= 0.00102) and +1.94 at 𝑞= 0.50 (CI [+1.02, +2.86], Holm 𝑝
= 0.00015). Both gains resolve within the two-test C22 family. A
comparison with C18 is descriptive because the attacker, seeds, adjacency, and sensitivity calibration differ.

5.9
Methodological Disclosures

The repository has been maintained under version control since
before data collection began. For the primary IPM suite, the protocol was signed off in a dated note at 19:02 EDT on 2026-10-05, and
records report the run window as 19:03–19:18 EDT. The note and
records first entered version control after data collection, so the
dated note establishes the reported ordering. A bit-for-bit check using the simulation engine matched all 160 evaluated runs of the primary configuration with zero mismatches (0 discrepant runs, commit a pinned platform revision). Follow-up studies demonstrated
that trimming resolves as a cost across looser clipping up to 𝐶= 8
(Study C6, 𝐷= −1.05 under IPM, −3.89 under Fang) and across
attacker counts of 8 (< 𝑘) and 24 (> 𝑘) against fixed 𝑘= 16
(Study C7, 𝐷= −4.00 and −1.71 under IPM; −3.66 and −1.63 under sign-flip). Linear probe ceiling is 81.0%. In the current-updatedependent attacks, one honest client’s data can change multiple uploads. These are utility stress tests at calibrated noise. The simulator
disables strict release-ledger enforcement to collect telemetry. The
synthetic canary audit (Appendix C) covers sampled DP-FedAvg
only.


---

## Page 9

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

6
State of practice

We inspected each framework at a pinned commit to examine accounted differential privacy and robust aggregation support. File
and line references correspond to that commit:

• Flower [12] (5e30af45): with an accountant attached, fr
amework/py/flwr/serverapp/strategy/dp_fixed_cl
ipping.py requires no-amplification sampling (line 104),
an un-overridden FedAvg (lines 109–114), and a message count equal to the configured sample size (line 144).
Flower’s unaccounted DP wrappers (dp_fixed_clipping
with no accountant, and dp_adaptive_clipping) accept
arbitrary strategies, including robust aggregators, with
noise sized from nominal clipping and client counts.
• TFF [50] (206711d4): tensorflow_federated/python/
aggregators/differential_privacy.py lets the user
supply the inner aggregation (line 120) and documents
that preserving sensitivity is the user’s responsibility
(line 125).
• FedML [28] (03e11dfe): robust defenses execute via defend_before_aggregation in on_before_aggregation
(lines 66–73) and defend_on_aggregation in aggregate()
(python/fedml/core/alg_frame/server_agg
regator.py, lines 75–88). Gaussian noise is added afterwards (lines 96–100), sized from a static parameter
args.sensitivity (python/fedml/core/dp/frames/cd
p.py, line 11; python/fedml/core/dp/mechanisms/ga
ussian.py, lines 17–21) regardless of the defense that
ran or what fraction is trimmed. In python/fedml/c
ore/security/common/utils.py, the defense invoked
by CoordinateWiseTrimmedMeanDefense sorts client
model updates by compute_a_score(local_sample_num) (lines 213–227), which returns the client-reported
sample count (lines 230–232), trimming whole clients
rather than sorting per coordinate; the defense’s own
source explicitly marks coordinate-wise scoring as a
TODO comment (line 231). FedML’s own accountant
cannot be instantiated from its GlobalDP frame (due to
mismatched constructor parameters), is fed unnormalised
𝜎rather than 𝜎/Δ, and its returned 𝜖is discarded. FedML
never claimed that its central DP accountant composes
with robust defenses; rather, evaluating this composition
illustrates why platform-level sensitivity gating is necessary when composing independent features. Our claim
checker evaluated FedML’s defense code (not a deployment) under two distinct configurations recorded in results/practice/fedml_composition_check.json.
In
the witness search configuration (𝑁= 20 clients, dimension 𝑑= 10, clipping bound 𝐶= 2.0, trimming fraction
𝛽= 0.2, trimming 𝑘= 4 clients and retaining 12), sizing
noise from nominal sensitivity 2𝐶/𝑁= 0.20 exhibits a
measured sensitivity breach factor of 1.6667× against the
reference sensitivity 2𝐶/(𝑁−2𝑘) = 0.33. The witness
assumes equal, public sample counts across clients. In the
accountant evaluation configuration (𝑁= 20, clipping
bound 𝐶= 1.0, trimming fraction 𝛽= 0.2, Gaussian
calibration input 𝜖= 0.5, 𝛿= 1 × 10−4), FedML sizes

)

Gaussian noise to 𝜎= 0.87 assuming nominal sensitivity
2𝐶/𝑁= 0.10. For one round (𝑇= 1, full participation),
Gaussian RDP computation (using FedML’s compute_rdp with our normalisation) at the multiplier implied
by an assumed args.sensitivity = 2𝐶/𝑁gives nominal
𝜖= 0.3651 under pinned tighter conversion, or nominal
𝜖= 0.5007 under classic conversion. However, because
the defense discards 𝑘= 4 clients from each end (retaining
12 clients), evaluating at the defense’s actual sensitivity
(2𝐶/(𝑁−2𝑘) = 0.17) drops the effective noise multiplier
from 8.69 to 5.21. Under this effective noise scale, the
single-round upper bound is 𝜖= 0.6437 under pinned
tighter conversion (an understatement factor of 1.7629×),
or 𝜖
= 0.8419 under classic conversion. These values
are upper bounds reconstructed from the pinned accountant and the stated calibration inputs. Disclosure of these
observations to the FedML maintainers is planned.
• FLSim [40] (7311f2db): flsim/reducers/dp_round_re
ducer.py sizes noise from the clipping value and total
weight (lines 99–115); the repository contains no robust
rule.
• pfl-research [25] (6eb1fde2), NVFlare [47] (5e4426ef)1,
FATE [38] (5a06d9e4): no robust aggregation rule is
provided in the aggregation packages (pfl/algorithm/,
nvflare/app_common/aggregators/,
python/fate/ml
/aggregator/).
We found no documented (𝜖, 𝛿) guarantee for robust composition in any inspected framework; current practice provides no
accounted path for robust aggregation.

7
Limitations

Our theoretical guarantees and empirical findings are bounded by
several explicit limitations. First, the shipped strategy admits robust aggregation under replace-one adjacency at full participation.
Theorem 3.3 and Study C22 cover the sampled model transcript of a
separate fixed-denominator mechanism. A production path would
also need to account for data-dependent dropouts and failures. Median and Krum retain worst-case sensitivity of order 𝐶.
Second, our empirical evaluations are confined to linear heads
on frozen ResNet-18 representations of two datasets: binary Kermany chest X-rays (2,682 train and 468 test examples across 2
classes, 1,026 head parameters, linear probe ceiling 81.0%) and
multi-class CIFAR-10 (50,000 train and 10,000 test examples across
10 classes, 5,130 head parameters). On CIFAR-10 at 𝜖= 1, both
private models operate in a low-utility regime close to chance
(1/10). Planned evaluations on FEMNIST (Studies C20F and C23)
were paused after smoke baseline checks failed the preregistered
clean-accuracy smoke gate, leaving no conclusion on FEMNIST.
Third, when an attack uses current honest updates, changing
an honest client’s data can alter multiple uploads. We interpret
those experiments as utility stress tests at calibrated noise. C22
fixes the coalition and restricts it to its own data and prior noisy
releases. The historical harness collects internal telemetry, and the

1NVFlare’s examples ship a median aggregator outside the aggregators package, at examples/advanced/cifar10/pt/cifar10-sim/cifar10_custom_aggr/cu
stom_aggregators.py (class MedianAggregator), which is not part of the inspected
package.


---

## Page 10

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

empirical canary audit covers sampled DP-FedAvg (Appendix C).
A synthetic strategy-level test checks calibration and the ledger for
full-participation trimming. An audit through the full deployment
interface remains open.
Fourth, the server clipping bound 𝐶= 0.4 sits far below median
honest update norms (8.0 to 10.1), clipping updates by 20 to 25×;
this norm bounding blunts poisoning by construction even without noise, but forces substantial gradient shrinkage.
Fifth, while clipping bound 𝐶and client learning rate were
tuned separately for each private rule on held-out validation data
(Study C13, Appendix E.8), several limitations attend hyperparameter selection: all validation-selected configurations under attack
resided at the edge of the tuning grid (𝐶= 0.8, 𝜂= 0.125), an
extended grid (Study C14, Appendix E.9) found both rules again
choosing the anchor with trimming still costing (𝐷= −2.37
points, CI [-3.05, -1.68]), and accounting for private model selection remains open. Furthermore, at 𝑁
= 320, 𝜖= 4, the
validation-selected point performed worse on test than the default
setting (-2.37 and -2.65 points on 𝑄10 and 𝑄11); the general cause
of signed accuracy reversals remains unknown, with observed
validation-to-test drop under shift being a possible cause.
C22 tests a single dataset and attacker at two sampling rates.
Comparisons with full participation also change adjacency and
sensitivity, so they do not isolate the effect of sampling on accuracy. The full-participation utility results use classic RDP calibration. Tighter calibration, server momentum, smaller trim fractions,
and fixed-size sampling are distinct follow-ups. Secure aggregation
of coordinate-wise order statistics requires more than an ordinary
secure sum.
The claim checker’s witness search is a regression and falsification aid, not a formal proof tool. Local DP, smooth sensitivity, and
relaxations of client trust remain outside our scope.

8
Related Work

Differential privacy (DP) in federated learning bounds information
leakage from client updates via clipping and calibrated noise [1, 20,
39]. Privacy across rounds is accounted via Rényi DP or Gaussian DP [17, 41]. Subsampled Gaussian mechanisms rely on privacy amplification by subsampling [10], where subsampling without replacement under substitution adjacency enables analytical
accounting [9, 52]. Adaptive quantile clipping estimates thresholds
privately [6], and empirical privacy auditing evaluates guarantees
via poisoning and membership inference [5, 31].
Byzantine-robust distributed aggregation mitigates model poisoning and gradient corruption by filtering outliers [8, 13, 21]. Classical coordinate-wise and distance-based aggregation methods, including coordinate-wise trimmed mean, median, iterative coordinate filtering, and Krum, filter statistical outliers to guarantee convergence under adversarial corruption [13, 15, 49, 55]. Subsequent
formulations evaluate geometric medians [46], history-based momentum clipping [32], and mixing mechanisms accommodating
heterogeneity and client subsampling [2, 3].
Prior work investigates whether standard DP inherently mitigates poisoning without robust aggregation [43], or composes
worker-side local DP with robust aggregators [4, 27, 56]. Under
local DP, honest workers perturb updates before aggregation,

and robust aggregators filter corrupted inputs alongside local
perturbation noise [4, 27, 56]. Defenses also evaluate client momentum [26], noise-leveraged robust filtering [54], and cryptographic schemes [23, 44]. Under central DP, the server adds noise
to the output of the robust aggregation rule itself, requiring a
bounded global ℓ2 sensitivity. Natural future comparators include
ByzULDP momentum, smaller trim fractions 𝛽, and fixed-size
sampling without replacement.
A distinct line of work studies centralized estimators that are
simultaneously private and robust to constant-fraction corruption
in single releases. PRIME estimates sample means efficiently [36],
and high-dimensional propose-test-release (PTR) bounds private
error via resilience [37]. Black-box reductions convert robust
estimators into private ones with optimal trade-offs [7, 30], and
high-probability private mechanisms are automatically robust [24].
Wang et al. [51] derive RDP bounds for PTR and privatize trimmedmean SGD via a trimmed sum of gradient norms. These approaches
rely on distributional assumptions or testing steps, whereas multiround federated learning requires deterministic worst-case sensitivity composing under standard central DP accountants.
Calibrating central DP to robust statistics connects to local and
smooth sensitivity [18, 19, 45]. Smooth sensitivity and PTR calibrate noise to sample-dependent bounds [18, 45, 51]. In iterative FL,
however, composition requires accountants like Rényi or Gaussian DP [17, 41]; sample-dependent calibration consumes budget
for tests and complicates multi-round accounting. For a scalar
trimmed mean on [𝑎, 𝑏], Bun and Steinke [14, arXiv:1906.02830,
Proposition 40] establish local sensitivity whose supremum gives
global sensitivity (𝑏−𝑎)/(𝑛−2𝑚). In concurrent work, Xiang et
al. [53] derive the upper bound 2𝐶/(𝑁−2𝑘) for coordinate-wise
trimmed mean updates clipped to ℓ2 radius 𝐶. Our distinct contributions show this bound is attained (Proposition A.3) and prove
the coordinate median incurs exact replace-one sensitivity of 2𝐶
(odd 𝑁or lower median) or 𝐶(even 𝑁, interpolated) independent
of dimension 𝑑, where Xiang et al. [53] report 2𝐶√𝑑without
Byzantine clipping; we also bound the effect of multi-coordinate
rank shifts under add/remove adjacency for a fixed-denominator
trimmed sum (Theorem 3.3).

9
Conclusion

Coordinate-wise trimming supports central DP with exact replaceone sensitivity at full participation. A fixed trim count and public
denominator extend sensitivity accounting to Poisson sampling
under add/remove adjacency. Under the tested historical conditions, stronger clipping can blunt standard attacks before trimming, and the higher sensitivity of trimming imposes a clean
accuracy cost. Under a different, causal attack, the sampled study
shows positive net gains at both tested rates. The empirical tradeoff depends on the attack, budget, and cohort. Integrating the
sampled mechanism with a production release interface and testing matched tighter calibration remain open.

Ethical Considerations

This research evaluates client-level differential privacy and
Byzantine-robust aggregation algorithms using publicly available benchmark datasets: de-identified pediatric chest radiographs


---

## Page 11

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

released by Kermany et al. [33, 34] under a Creative Commons
Attribution (CC BY) licence, used strictly as frozen ResNet-18 [29]
embeddings pretrained on ImageNet [16] with no re-identification
attempted, and CIFAR-10 [35]. The work involves no humansubjects research and uses only public, de-identified data, so no
institutional review board (IRB) review was sought. The study
involves no personally identifiable information (PII) and no user
surveillance data.
Regarding vulnerability disclosure, our illustrative audit evaluated FedML’s defense code at pinned commit 03e11dfe under an
assumed args.sensitivity. We observed three implementation
limitations: (i) FedML sizes Gaussian noise from a static configuration parameter regardless of the defense executed; (ii) its Coordina
teWiseTrimmedMeanDefense trims whole clients by reported sample count rather than sorting coordinate-wise; and (iii) its central
DP accountant cannot be instantiated from its GlobalDP frame, is
passed unnormalised 𝜎rather than 𝜎/Δ, and its returned 𝜖is discarded. Disclosure of these observations to the FedML maintainers
is planned prior to publication of the final camera-ready paper.

Open Science

To facilitate reproducibility and independent evaluation, the experimental harnesses, execution scripts, analysis pipelines, and LaTeX
macro and figure generators will accompany result records in an
open-source repository upon publication. For C22, we report aggregate results and retain the internal simulator diagnostics. For
double-blind peer review, an anonymized research artifact containing scripts, benchmark summaries, and compilation manifests will
be provided via an anonymized repository link in accordance with
the venue’s open science and artifact evaluation policies.

AI Use

[Author to complete: describe any use of AI tools as required
by the venue.]

References

[1] Martin Abadi, Andy Chu, Ian Goodfellow, H Brendan McMahan, Ilya Mironov,
Kunal Talwar, and Li Zhang. 2016. Deep learning with differential privacy. In
ACM SIGSAC Conference on Computer and Communications Security (CCS). 308–
318. doi:10.1145/2976749.2978318
[2] Youssef Allouah, Sadegh Farhadkhani, Rachid Guerraoui, Nirupam Gupta,
Rafael Pinot, Geovani Rizk, and Sasha Voitovych. 2024. Byzantine-robust federated learning: Impact of client subsampling and local updates. In International
Conference on Machine Learning (ICML), Vol. 235. 1078–1114. arXiv:2402.12780
[3] Youssef Allouah, Sadegh Farhadkhani, Rachid Guerraoui, Nirupam Gupta,
Rafael Pinot, and John Stephan. 2023. Fixing by mixing: A recipe for optimal
Byzantine ML under heterogeneity. In International Conference on Artificial Intelligence and Statistics (AISTATS), Vol. 206. 1232–1300. arXiv:2302.01772
[4] Youssef Allouah, Rachid Guerraoui, Nirupam Gupta, Rafael Pinot, and John
Stephan. 2023.
On the Privacy-Robustness-Utility Trilemma in Distributed
Learning. In International Conference on Machine Learning (ICML), Vol. 202. 569–
626. arXiv:2302.04787
[5] Galen Andrew, Peter Kairouz, Sewoong Oh, Alina Oprea, H. Brendan McMahan, and Vinith M. Suriyakumar. 2024. One-shot empirical privacy estimation
for federated learning. In International Conference on Learning Representations
(ICLR). arXiv:2302.03098
[6] Galen Andrew, Om Thakkar, H Brendan McMahan, and Swaroop Ramaswamy.
2021.
Differentially private learning with adaptive clipping. In Advances
in Neural Information Processing Systems (NeurIPS), Vol. 34. 17455–17466.
arXiv:1905.03871
[7] Hilal Asi, Jonathan Ullman, and Lydia Zakynthinou. 2023. From Robustness
to Privacy and Back. In International Conference on Machine Learning (ICML),
Vol. 202. 1121–1146. arXiv:2302.01855

)

[8] Eugene Bagdasaryan, Andreas Veit, Yiqing Hua, Deborah Estrin, and Vitaly
Shmatikov. 2020. How To Backdoor Federated Learning. In International Conference on Artificial Intelligence and Statistics (AISTATS), Vol. 108. 2938–2948.
arXiv:1807.00459
[9] Borja Balle, Gilles Barthe, and Marco Gaboardi. 2018. Privacy Amplification by
Subsampling: Tight Analyses via Couplings and Divergences. In Advances in
Neural Information Processing Systems (NeurIPS), Vol. 31. arXiv:1807.01647
[10] Borja Balle, Gilles Barthe, and Marco Gaboardi. 2020. Privacy Profiles and Amplification by Subsampling. Journal of Privacy and Confidentiality 10, 1 (2020).
doi:10.29012/jpc.726
[11] Gilad Baruch, Moran Baruch, and Yoav Goldberg. 2019. A Little Is Enough: Circumventing Defenses For Distributed Learning. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 32. arXiv:1902.06156
[12] Daniel J. Beutel, Taner Topal, Akhil Mathur, Xinchi Qiu, Javier Fernandez-
Marques, Yan Gao, Lorenzo Sani, Kwing Hei Li, Titouan Parcollet, Pedro
Porto Buarque de Gusmão, and Nicholas D. Lane. 2020.
Flower: A Friendly
Federated Learning Research Framework.
arXiv preprint arXiv:2007.14390.
arXiv:2007.14390
[13] Peva Blanchard, El Mahdi El Mhamdi, Rachid Guerraoui, and Julien Stainer.
2017.
Machine learning with adversaries: Byzantine tolerant gradient descent. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 30.
arXiv:1703.02757
[14] Mark Bun and Thomas Steinke. 2019. Average-Case Averages: Private Algorithms for Smooth Sensitivity and Mean Estimation. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 32. arXiv:1906.02830
[15] Yudong Chen, Lili Su, and Jiaming Xu. 2017. Distributed Statistical Machine
Learning in Adversarial Settings: Byzantine Gradient Descent. Proceedings of
the ACM on Measurement and Analysis of Computing Systems 1, 2, Article 33
(2017), 25 pages. doi:10.1145/3154503
[16] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. 2009. ImageNet: A Large-Scale Hierarchical Image Database. In IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 248–255. doi:10.1109/CVPR.2009.
5206848
[17] Jinshuo Dong, Aaron Roth, and Weijie J Su. 2022.
Gaussian differential privacy. Journal of the Royal Statistical Society Series B: Statistical Methodology 84,
1 (2022), 3–37. doi:10.1111/rssb.12454
[18] Cynthia Dwork and Jing Lei. 2009. Differential privacy and robust statistics. In
ACM Symposium on Theory of Computing (STOC). 371–380. doi:10.1145/1536414.
1536466
[19] Cynthia Dwork, Frank McSherry, Kobbi Nissim, and Adam Smith. 2006. Calibrating Noise to Sensitivity in Private Data Analysis. In Theory of Cryptography
Conference (TCC). 265–284. doi:10.1007/11681878_14
[20] Cynthia Dwork and Aaron Roth. 2014. The algorithmic foundations of differential privacy. Foundations and Trends® in Theoretical Computer Science 9, 3–4
(2014), 211–487. doi:10.1561/0400000042
[21] El-Mahdi El-Mhamdi, Rachid Guerraoui, and Sébastien Rouault. 2018. The hidden vulnerability of distributed learning in Byzantium. In International Conference on Machine Learning (ICML), Vol. 80. 3521–3530. arXiv:1802.07927
[22] Minghong Fang, Xiaoyu Cao, Jinyuan Jia, and Neil Gong. 2020. Local Model
Poisoning Attacks to Byzantine-Robust Federated Learning. In 29th USENIX Security Symposium (USENIX Security 20). 1605–1622. arXiv:1911.11815
[23] Xinwen Gao, Shaojing Fu, Lin Liu, and Yuchuan Luo. 2024. BVDFed: Byzantineresilient and verifiable aggregation for differentially private federated learning.
Frontiers of Computer Science 18, 5 (2024), 185810. doi:10.1007/s11704-023-3142-
5
[24] Kristian Georgiev and Samuel B. Hopkins. 2022.
Privacy Induces Robustness: Information-Computation Gaps and Sparse Mean Estimation. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35. 6829–6842.
arXiv:2211.00724 doi:10.52202/068431-0495
[25] Filip Granqvist, Congzheng Song, Áine Cahill, Rogier van Dalen, Martin Pelikan,
Yi Sheng Chan, Xiaojun Feng, Natarajan Krishnaswami, Vojta Jina, and Mona
Chitnis. 2024. pfl-research: simulation framework for accelerating research
in Private Federated Learning. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 37. 43403–43434.
arXiv:2404.06430 doi:10.52202/079017-
1375
[26] Xiaolan Gu, Ming Li, and Li Xiong. 2025. DP-BREM: Differentially-Private and
Byzantine-Robust Federated Learning with Client Momentum. In 34th USENIX
Security Symposium (USENIX Security 25). 3065–3082. arXiv:2306.12608
[27] Rachid Guerraoui, Nirupam Gupta, Rafael Pinot, Sébastien Rouault, and John
Stephan. 2021. Differential Privacy and Byzantine Resilience in SGD: Do They
Add Up?. In ACM Symposium on Principles of Distributed Computing (PODC).
391–401. arXiv:2102.08166 doi:10.1145/3465084.3467919
[28] Chaoyang He, Songze Li, Jinhyun So, Xiao Zeng, Mi Zhang, Hongyi Wang,
Xiaoyang Wang, Praneeth Vepakomma, Abhishek Singh, Hang Qiu, Xinghua
Zhu, Jianzong Wang, Li Shen, Peilin Zhao, Yan Kang, Yang Liu, Ramesh Raskar,
Qiang Yang, Murali Annavaram, and Salman Avestimehr. 2020. FedML: A Research Library and Benchmark for Federated Machine Learning. arXiv preprint


---

## Page 12

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

arXiv:2007.13518. arXiv:2007.13518
[29] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep Residual
Learning for Image Recognition. In IEEE Conference on Computer Vision and
Pattern Recognition (CVPR). 770–778. doi:10.1109/CVPR.2016.90
[30] Samuel B. Hopkins, Gautam Kamath, Mahbod Majid, and Shyam Narayanan.
2023. Robustness Implies Privacy in Statistical Estimation. In ACM Symposium
on Theory of Computing (STOC). 497–506. arXiv:2212.05015 doi:10.1145/3564246.
3585115
[31] Matthew Jagielski, Jonathan Ullman, and Alina Oprea. 2020.
Auditing Differentially Private Machine Learning: How Private is Private SGD?. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 33. 22205–22216.
arXiv:2006.07709
[32] Sai Praneeth Karimireddy, Lie He, and Martin Jaggi. 2021. Learning from history for Byzantine robust optimization. In International Conference on Machine
Learning (ICML), Vol. 139. 5311–5319. arXiv:2012.10333
[33] Daniel Kermany. 2018.
Labeled Optical Coherence Tomography (OCT) and
Chest X-Ray Images for Classification. Mendeley Data, v2. doi:10.17632/rscb
jbr9sj.2 CC BY 4.0.
[34] Daniel S. Kermany, Michael Goldbaum, Wenjia Cai, Carolina C. S. Valentim,
Huiying Liang, Sally L. Baxter, Alex McKeown, Ge Yang, Xiaokang Wu, Fangbing Yan, Justin Dong, Made K. Prasadha, Jacqueline Pei, Magdalene Y. L. Ting,
Jie Zhu, Christina Li, Sierra Hewett, Jason Dong, Ian Ziyar, Alexander Shi,
Runze Zhang, Lianghong Zheng, Rui Hou, William Shi, Xin Fu, Yaou Duan, Viet
A. N. Huu, Cindy Wen, Edward D. Zhang, Charlotte L. Zhang, Oulan Li, Xiaobo
Wang, Michael A. Singer, Xiaodong Sun, Jie Xu, Ali Tafreshi, M. Anthony Lewis,
Huimin Xia, and Kang Zhang. 2018. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell 172, 5 (2018), 1122–1131.e9.
doi:10.1016/j.cell.2018.02.010
[35] Alex Krizhevsky. 2009. Learning Multiple Layers of Features from Tiny Images.
Technical Report. University of Toronto.
[36] Xiyang Liu, Weihao Kong, Sham Kakade, and Sewoong Oh. 2021. Robust and
Differentially Private Mean Estimation. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 34. 3887–3901. arXiv:2102.09159
[37] Xiyang Liu, Weihao Kong, and Sewoong Oh. 2022. Differential Privacy and
Robust Statistics in High Dimensions. In Conference on Learning Theory (COLT),
Vol. 178. 1167–1246. arXiv:2111.06578
[38] Yang Liu, Tao Fan, Tianjian Chen, Qian Xu, and Qiang Yang. 2021. FATE: An Industrial Grade Platform for Collaborative Learning With Data Protection. Journal of Machine Learning Research 22, 226 (2021), 1–6.
http://jmlr.org/papers/
v22/20-815.html
[39] Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson, and Blaise
Agüera y Arcas. 2017.
Communication-efficient learning of deep networks
from decentralized data. In Artificial Intelligence and Statistics (AISTATS), Vol. 54.
1273–1282. arXiv:1602.05629
[40] Meta AI. 2022. FLSim: An Extensible and Reusable Simulation Framework for
Federated Learning. https://github.com/facebookresearch/FLSim.
[41] Ilya Mironov. 2017. Rényi differential privacy. In IEEE Computer Security Foundations Symposium (CSF). 263–275. doi:10.1109/CSF.2017.11
[42] Ilya Mironov, Kunal Talwar, and Li Zhang. 2019. Rényi Differential Privacy
of the Sampled Gaussian Mechanism. arXiv preprint arXiv:1908.10530 (2019).
doi:10.48550/arXiv.1908.10530
[43] Mohammad Naseri, Jamie Hayes, and Emiliano De Cristofaro. 2022. Local and
central differential privacy for robustness and privacy in federated learning. In
Network and Distributed System Security Symposium (NDSS). doi:10.14722/ndss
.2022.23054
[44] Chenfei Nie, Qiang Li, Yuxin Yang, Yuede Ji, and Binghui Wang. 2024. Efficient
Byzantine-Robust and Provably Privacy-Preserving Federated Learning. arXiv
preprint arXiv:2407.19703. arXiv:2407.19703
[45] Kobbi Nissim, Sofya Raskhodnikova, and Adam Smith. 2007. Smooth sensitivity
and sampling in private data analysis. In ACM Symposium on Theory of Computing (STOC). 75–84. doi:10.1145/1250790.1250803
[46] Krishna Pillutla, Sham M Kakade, and Zaid Harchaoui. 2022. Robust aggregation
for federated learning. IEEE Transactions on Signal Processing 70 (2022), 1142–
1154. doi:10.1109/TSP.2022.3153135
[47] Holger R. Roth, Yan Cheng, Yuhong Wen, Isaac Yang, Ziyue Xu, Yuan-Ting
Hsieh, Kristopher Kersten, Ahmed Harouni, Can Zhao, Kevin Lu, Zhihong
Zhang, Wenqi Li, Andriy Myronenko, Dong Yang, Sean Yang, Nicola Rieke,
Abood Quraini, Chester Chen, Daguang Xu, Nic Ma, Prerna Dogra, Mona Flores,
and Andrew Feng. 2022. NVIDIA FLARE: Federated Learning from Simulation
to Real-World. arXiv preprint arXiv:2210.13291. arXiv:2210.13291
[48] Virat Shejwalkar and Amir Houmansadr. 2021. Manipulating the Byzantine:
Optimizing Model Poisoning Attacks and Defenses for Federated Learning. In
Network and Distributed System Security Symposium (NDSS). doi:10.14722/ndss
.2021.24498
[49] Lili Su and Nitin H. Vaidya. 2016.
Fault-Tolerant Multi-Agent Optimization:
Optimal Iterative Distributed Algorithms. In ACM Symposium on Principles of
Distributed Computing (PODC). 425–434. doi:10.1145/2933057.2933105

[50] TensorFlow Federated Authors. 2019. TensorFlow Federated: Machine Learning
on Decentralized Data. https://github.com/tensorflow/federated.
[51] Jiachen T. Wang, Saeed Mahloujifar, Shouda Wang, Ruoxi Jia, and Prateek Mittal. 2022. Renyi Differential Privacy of Propose-Test-Release and Applications
to Private and Robust Machine Learning. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35. arXiv:2209.07716
[52] Yu-Xiang Wang, Borja Balle, and Shiva Prasad Kasiviswanathan. 2019.
Subsampled Rényi Differential Privacy and Analytical Moments Accountant. In International Conference on Artificial Intelligence and Statistics (AISTATS), Vol. 89.
1226–1235. arXiv:1808.00087
[53] Ming Xiang, Stratis Ioannidis, Edmund Yeh, Carlee Joe-Wong, and Lili Su.
2026. Optimal Byzantine-resilient Federated Learning with User-level Differential Privacy.
arXiv preprint arXiv:2611.10898 (to appear at NeurIPS 2026).
arXiv:2611.10898
[54] Zihang Xiang, Tianhao Wang, Wanyu Lin, and Di Wang. 2023. Practical Differentially Private and Byzantine-resilient Federated Learning. Proceedings of
the ACM on Management of Data 1, 2, Article 119 (2023), 26 pages. doi:10.1145/
3589264
[55] Dong Yin, Yudong Chen, Kannan Ramchandran, and Peter Bartlett. 2018.
Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.
In International Conference on Machine Learning (ICML), Vol. 80. 5650–5659.
arXiv:1803.01498
[56] Heng Zhu and Qing Ling. 2022. Bridging Differential Privacy and Byzantine-
Robustness via Model Aggregation. In International Joint Conference on Artificial
Intelligence (IJCAI). 2427–2433. arXiv:2205.00107 doi:10.24963/ijcai.2022/337

A
Derivations of trimmed mean and
coordinate median replace-one sensitivity

This section provides the derivations of the ℓ2 global sensitivity
bounds for the coordinate-wise trimmed mean and coordinatewise median under replace-one client adjacency, matching Theorem 3.2 and Section 3 in the main text.

A.1
Setting and Notation

Let 𝒟= {x1, … , x𝑁} ⊂ℝ𝑑be a cohort of 𝑁client model update
vectors, where each update is ℓ2-clipped to a maximum radius 𝐶:

‖x𝑖‖2 ≤𝐶,
∀𝑖∈{1, … , 𝑁}.

Given a trimming fraction 𝛽∈[0, 0.5), the number of trimmed
extreme updates on each tail is the integer trim count instantiated
by the platform implementation:

𝑘= int(trim_ratio × 𝑁),

which satisfies 0 ≤𝑘< 𝑁/2. In real arithmetic, 𝑘= ⌊𝛽𝑁⌋. The
retained cohort cardinality is therefore strictly positive:

𝑁−2𝑘> 0.

For each coordinate 𝑗∈{1, … , 𝑑}, let 𝑥(1),𝑗≤𝑥(2),𝑗≤… ≤𝑥(𝑁),𝑗denote the order statistics of the scalar entries {𝑥𝑖,𝑗}𝑁
𝑖=1 across the 𝑁
participating clients. The coordinate-wise trimmed mean 𝑓(𝒟) ∈
ℝ𝑑is defined component-wise by averaging over the retained window:

𝑁−𝑘
∑
𝑖=𝑘+1
𝑥(𝑖),𝑗.

[𝑓(𝒟)]𝑗=
1
𝑁−2𝑘

Under replace-one client adjacency, two cohorts 𝒟∼𝒟′ have
identical public cardinality 𝑁and differ in the update of at most
one client 𝑚∈{1, … , 𝑁}:

𝒟= {x1, … , x𝑚, … , x𝑁},
𝒟′ = {x1, … , x′𝑚, … , x𝑁},

with clipping constraints ‖x𝑚‖2 ≤𝐶and ‖x′𝑚‖2 ≤𝐶.


---

## Page 13

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

A.2
Rank-Sum Monotonicity under
Single-Element Perturbation

The sensitivity bounds rest on a one-dimensional monotonicity
lemma for the order statistics of a vector undergoing a singleelement perturbation.

Lemma A.1 (RanK-Sum Monotonicity undeR Single-Element PeRtuRbation). Let u, u′ ∈ℝ𝑁differ in at most one entry
𝑚∈{1, … , 𝑁}, such that 𝑢′𝑚= 𝑢𝑚+ 𝛿. Let 𝑢(1) ≤… ≤𝑢(𝑁) and
𝑢′
(1) ≤… ≤𝑢′
(𝑁) denote their respective order statistics. If 𝛿≥0,
then:

(1) Pointwise monotonicity: For every rank 𝑖∈{1, … , 𝑁},

𝛿𝑖∶= 𝑢′
(𝑖) −𝑢(𝑖) ≥0.

(2) Conservation of total displacement:

𝑁
∑
𝑖=1
𝛿𝑖=
𝑁
∑
𝑖=1
(𝑢′
(𝑖) −𝑢(𝑖)) = 𝛿.

(3) Subset rank displacement: For any index subset of ranks
𝐼⊆{1, … , 𝑁},

0 ≤∑
𝑖∈𝐼
(𝑢′
(𝑖) −𝑢(𝑖)) ≤𝛿.

More generally, for any displacement 𝛿∈ℝof arbitrary sign:

|∑
𝑖∈𝐼
𝑢(𝑖) −∑
𝑖∈𝐼
𝑢′
(𝑖)| ≤|𝑢𝑚−𝑢′𝑚|.

PRoof. We establish each property in sequence:

(1) Pointwise monotonicity: Each order statistic 𝑢(𝑖) admits
the variational min-max characterization

𝑢(𝑖) =
min
𝑆⊆{1,…,𝑁}
|𝑆|=𝑖

max
𝑗∈𝑆𝑢𝑗.

Because each coordinate projection u
↦
𝑢𝑗is nondecreasing and both pointwise minimum and maximum
operations preserve coordinate-wise monotonicity, the
mapping u ↦𝑢(𝑖) is non-decreasing in every entry. For
𝛿≥0, the vector inequality u ≤u′ holds entrywise, with
𝑢′
𝑗= 𝑢𝑗for all 𝑗≠𝑚and 𝑢′𝑚= 𝑢𝑚+ 𝛿≥𝑢𝑚. Consequently,
𝑢(𝑖) ≤𝑢′
(𝑖) for every rank 𝑖∈{1, … , 𝑁}. Moreover, the
sorted multiset of scalar values is uniquely determined by
u and u′, so this order-statistic shift is invariant to any
tie-breaking permutation:

𝑢′
(𝑖) ≥𝑢(𝑖) ⟹𝛿𝑖= 𝑢′
(𝑖) −𝑢(𝑖) ≥0,
∀𝑖∈{1, … , 𝑁}.

(2) Conservation of total displacement: Because finite
summation over a multiset is permutation-invariant, the
sum of all order statistics of a finite vector equals the sum
of its unsorted entries:

𝑁
∑
𝑖=1
𝑢′
(𝑖) =
𝑁
∑
𝑖=1
𝑢′
𝑖= (∑
𝑖≠𝑚
𝑢𝑖) + (𝑢𝑚+ 𝛿) =
𝑁
∑
𝑖=1
𝑢𝑖+ 𝛿=
𝑁
∑
𝑖=1
𝑢(𝑖) + 𝛿.

Subtracting ∑𝑁
𝑖=1 𝑢(𝑖) from both sides yields

𝑁
∑
𝑖=1
𝛿𝑖=
𝑁
∑
𝑖=1
(𝑢′
(𝑖) −𝑢(𝑖)) = 𝛿.

)

(3) Subset rank displacement: For any subset 𝐼⊆{1, … , 𝑁},
non-negativity of rank shifts 𝛿𝑖≥0 implies that the partial
sum is bounded between zero and the total displacement:

0 ≤∑
𝑖∈𝐼
𝛿𝑖≤
𝑁
∑
𝑖=1
𝛿𝑖= 𝛿= |𝑢′𝑚−𝑢𝑚|.

(4) Arbitrary sign: If 𝛿< 0, define reversed vectors v = u′

and v′ = u. Then v′ differs from v at entry 𝑚by an increment 𝑣′𝑚−𝑣𝑚= 𝑢𝑚−𝑢′𝑚= −𝛿> 0. Applying the subset
displacement bound to v and v′ yields

0 ≤∑
𝑖∈𝐼
(𝑢(𝑖) −𝑢′
(𝑖)) ≤−𝛿= |𝑢𝑚−𝑢′𝑚|.

Combining the cases 𝛿≥0 and 𝛿< 0 completes the proof
of the absolute difference bound.

□

A.3
Global Sensitivity Bound under
Replace-One Adjacency

TheoRem A.2 (Replace-One ℓ2 Sensitivity of the TRimmed
Mean). Consider replace-one client adjacency with fixed cohort size
𝑁, trimming parameter 𝛽∈[0, 0.5), and ℓ2 clipping bound 𝐶. With
integer tail trimming count 𝑘= int(𝛽𝑁) < 𝑁/2 instantiated by
the implementation, the global ℓ2 sensitivity of the coordinate-wise
trimmed mean satisfies

Δ2(Trim𝛽) ≤
2𝐶
𝑁−2𝑘.

When int(𝛽𝑁) = ⌊𝛽𝑁⌋, this bound coincides with
2𝐶
𝑁−2⌊𝛽𝑁⌋.

PRoof. Let 𝒟∼𝒟′ be neighboring cohorts differing at client
𝑚, with clipping bounds ‖x𝑚‖2 ≤𝐶and ‖x′𝑚‖2 ≤𝐶. Because the
cohort size 𝑁is identical for both datasets under replace-one adjacency, the tail trimming count 𝑘= int(𝛽𝑁) is identical, and the
retained trimmed window corresponds to the fixed rank index set

𝐼= {𝑘+ 1, … , 𝑁−𝑘}.

For each coordinate 𝑗∈{1, … , 𝑑}, let 𝑆𝑗and 𝑆′
𝑗denote the coordinate sums over the retained trimmed window:

𝑆𝑗=
𝑁−𝑘
∑
𝑖=𝑘+1
𝑥(𝑖),𝑗,
𝑆′
𝑗=
𝑁−𝑘
∑
𝑖=𝑘+1
𝑥′
(𝑖),𝑗.

Applying Lemma A.1 along coordinate 𝑗with rank subset 𝐼= {𝑘+
1, … , 𝑁−𝑘} yields

|𝑆𝑗−𝑆′
𝑗| ≤|𝑥𝑚,𝑗−𝑥′
𝑚,𝑗|.

Squaring both sides and summing across all 𝑑coordinates gives

𝑑
∑
𝑗=1
(𝑆𝑗−𝑆′
𝑗)2 ≤
𝑑
∑
𝑗=1
(𝑥𝑚,𝑗−𝑥′
𝑚,𝑗)2 = ‖x𝑚−x′𝑚‖22.

The ℓ2 distance between the trimmed mean outputs is

𝑑
∑
𝑗=1
(𝑆𝑗−𝑆′
𝑗)2 ≤‖x𝑚−x′𝑚‖2

‖𝑓(𝒟) −𝑓(𝒟′)‖2 =
1
𝑁−2𝑘
√

𝑁−2𝑘
.


---

## Page 14

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

Applying the triangle inequality to the client vectors with clipping
bound ‖x𝑖‖2 ≤𝐶,

‖x𝑚−x′𝑚‖2 ≤‖x𝑚‖2 + ‖x′𝑚‖2 ≤𝐶+ 𝐶= 2𝐶.

Substituting this bound into the output distance inequality yields

‖𝑓(𝒟) −𝑓(𝒟′)‖2 ≤
2𝐶
𝑁−2𝑘.

Taking the supremum over all neighboring cohort pairs 𝒟∼𝒟′

establishes the claimed upper bound.
□

A.4
Tightness Witness and Arithmetic for
Trimmed Mean

PRoposition A.3 (Tightness Witness foR TRimmed Mean).
For every cohort size 𝑁, trimming parameter 𝛽∈[0, 0.5), and clipping bound 𝐶, the sensitivity bound 2𝐶/(𝑁−2𝑘) with 𝑘= int(𝛽𝑁)
is tight and attained by a one-dimensional configuration.

PRoof. Let e1 = (1, 0, … , 0)𝑇∈ℝ𝑑denote the canonical basis
vector. We construct a neighboring pair 𝒟∼𝒟′ of size 𝑁with
trimming count 𝑘= int(𝛽𝑁) < 𝑁/2.
In cohort 𝒟, assign the 𝑁client update vectors as follows:

• 𝑘clients located at −𝐶e1.
• 𝑁−2𝑘−1 clients located at 0 (evaluating to zero clients
when 𝑁= 2𝑘+ 1).
• 𝑘+ 1 clients located at +𝐶e1, including client 𝑚: x𝑚=
+𝐶e1.

Because all coordinates from the second to the 𝑑-th are identically
zero for every client, the clipping bound ‖x𝑖‖2 ≤𝐶holds for all
𝑖∈{1, … , 𝑁}.
Along coordinate 𝑗= 1, the scalar values in dataset 𝒟consist of
𝑘copies of −𝐶, 𝑁−2𝑘−1 copies of 0, and 𝑘+1 copies of +𝐶. Sorting these values yields the order statistics (where index intervals
with upper limit strictly less than lower limit are understood to be
empty, covering the boundary regimes 𝑘= 0 and 𝑁= 2𝑘+ 1):

𝑥(𝑖),1 = {
−𝐶,
1 ≤𝑖≤𝑘,
0,
𝑘+ 1 ≤𝑖≤𝑁−𝑘−1,
+𝐶,
𝑁−𝑘≤𝑖≤𝑁.
.

The coordinate-wise trimmed mean trims the lowest 𝑘entries (all
equal to −𝐶) and the highest 𝑘entries (all equal to +𝐶). The retained window of 𝑁−2𝑘elements contains 𝑁−2𝑘−1 zeros (zero
when 𝑁= 2𝑘+1) and a single +𝐶(at rank 𝑁−𝑘). The coordinatewise trimmed mean of 𝒟is therefore:

𝑓(𝒟) =
+𝐶
𝑁−2𝑘e1.

In neighboring cohort 𝒟′, client 𝑚is replaced with x′𝑚= −𝐶e1,
while all other 𝑁−1 client updates remain unchanged. Along coordinate 𝑗= 1, the values in 𝒟′ consist of 𝑘+ 1 copies of −𝐶,
𝑁−2𝑘−1 copies of 0, and 𝑘copies of +𝐶. Sorting these values
yields the order statistics (where empty intervals occur whenever
the upper limit is strictly less than the lower limit):

𝑥′
(𝑖),1 = {
−𝐶,
1 ≤𝑖≤𝑘+ 1,
0,
𝑘+ 2 ≤𝑖≤𝑁−𝑘,
+𝐶,
𝑁−𝑘+ 1 ≤𝑖≤𝑁.
.

Trimming the lowest 𝑘entries (all equal to −𝐶) and the highest
𝑘entries (all equal to +𝐶) leaves a retained window of 𝑁−2𝑘
elements containing a single −𝐶(at rank 𝑘+ 1) and 𝑁−2𝑘−1
zeros. The coordinate-wise trimmed mean of 𝒟′ is therefore:

𝑓(𝒟′) =
−𝐶
𝑁−2𝑘e1.

Evaluating the ℓ2 distance between 𝑓(𝒟) and 𝑓(𝒟′) yields:

‖𝑓(𝒟) −𝑓(𝒟′)‖2 = ‖
+𝐶
𝑁−2𝑘e1 −
−𝐶
𝑁−2𝑘e1‖
2

=
2𝐶
𝑁−2𝑘.

In the boundary case 𝑘= 0 (no trimming), this recovers the sensitivity of the arithmetic mean, 2𝐶/𝑁. In the boundary case 𝑁=
2𝑘+ 1 (maximal trimming), 𝑁−2𝑘= 1, the retained window retains a single element, and the distance is 2𝐶. Because the distance
attains the upper bound of Theorem A.2, the bound is tight for all
𝑘≥0.
□

A.5
Replace-One Sensitivity of the Coordinate
Median

Lemma A.1 also yields an exact characterization of the replace-one
ℓ2 sensitivity of the coordinate-wise median for all dimensions 𝑑≥
1.

PRoposition A.4 (Replace-one sensitivity of the cooRdinate median). Let 𝒟= {x1, … , x𝑁} ⊂ℝ𝑑be a cohort of 𝑁≥2
client vectors with clipping bound ‖x𝑖‖2 ≤𝐶for all 𝑖∈{1, … , 𝑁}.
Under replace-one adjacency in dimension 𝑑≥1, the global ℓ2 sensitivity Δ2(Med) of the coordinate median satisfies two exact bounds.

(1) For odd cohort size 𝑁= 2𝑚+ 1 (𝑚≥1), and for even cohort
size 𝑁= 2𝑚(𝑚≥1) under the lower median convention
[𝑓(𝒟)]𝑗= 𝑥(𝑚),𝑗, Δ2(Med) = 2𝐶.
(2) For even cohort size 𝑁= 2𝑚(𝑚≥1) under the interpolated median convention [𝑓(𝒟)]𝑗=
1
2(𝑥(𝑚),𝑗+ 𝑥(𝑚+1),𝑗),
Δ2(Med) = 𝐶.
In all cases, the sensitivity does not decrease with the cohort size 𝑁.

PRoof. Let 𝒟∼𝒟′ be neighboring cohorts differing at client 𝑢,
with clipping bounds ‖x𝑢‖2 ≤𝐶and ‖x′𝑢‖2 ≤𝐶. On each coordinate
𝑗∈{1, … , 𝑑}, the scalar client inputs differ only at entry 𝑢, with
coordinate displacement 𝛿𝑗= 𝑥′
𝑢,𝑗−𝑥𝑢,𝑗.
We first establish the upper bounds:

(1) Odd cohort size 𝑁= 2𝑚+ 1: Along each coordinate 𝑗,
the median is the unique central order statistic [𝑓(𝒟)]𝑗=
𝑥(𝑚+1),𝑗. Applying Lemma A.1 with the singleton rank index set 𝐼= {𝑚+ 1} yields

|[𝑓(𝒟)]𝑗−[𝑓(𝒟′)]𝑗| = |𝑥(𝑚+1),𝑗−𝑥′
(𝑚+1),𝑗| ≤|𝑥𝑢,𝑗−𝑥′
𝑢,𝑗| = |𝛿𝑗|.

Summing squared differences across all 𝑑coordinates,

‖𝑓(𝒟)−𝑓(𝒟′)‖22 =
𝑑
∑
𝑗=1
([𝑓(𝒟)]𝑗−[𝑓(𝒟′)]𝑗)2 ≤
𝑑
∑
𝑗=1
𝛿2
𝑗= ‖x𝑢−x′𝑢‖22.

By the triangle inequality on the clipped vectors, ‖x𝑢−
x′𝑢‖2 ≤‖x𝑢‖2 + ‖x′𝑢‖2 ≤2𝐶. Therefore,

‖𝑓(𝒟) −𝑓(𝒟′)‖2 ≤2𝐶,


---

## Page 15

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

which proves Δ2(Med) ≤2𝐶for odd 𝑁.
(2) Even cohort size 𝑁= 2𝑚with lower median: Along
each coordinate 𝑗, the lower median is [𝑓(𝒟)]𝑗= 𝑥(𝑚),𝑗=
𝑥(𝑁/2),𝑗. Applying Lemma A.1 with the singleton rank index set 𝐼= {𝑁/2} yields

|[𝑓(𝒟)]𝑗−[𝑓(𝒟′)]𝑗| = |𝑥(𝑁/2),𝑗−𝑥′
(𝑁/2),𝑗| ≤|𝑥𝑢,𝑗−𝑥′
𝑢,𝑗| = |𝛿𝑗|.

Summing squared differences across coordinates as above
yields

‖𝑓(𝒟) −𝑓(𝒟′)‖2 ≤‖x𝑢−x′𝑢‖2 ≤2𝐶,

establishing Δ2(Med) ≤2𝐶for even 𝑁under the lower
median convention.
(3) Even cohort size 𝑁
=
2𝑚with interpolated median: Along each coordinate 𝑗, the interpolated median is
[𝑓(𝒟)]𝑗= 1

2(𝑥(𝑁/2),𝑗+ 𝑥(𝑁/2+1),𝑗). Applying Lemma A.1
with the two-element rank index set 𝐼= {𝑁/2, 𝑁/2 + 1}
bounds the shift of the sum of the two central ranks by
|𝛿𝑗|:

|(𝑥(𝑁/2),𝑗+𝑥(𝑁/2+1),𝑗)−(𝑥′
(𝑁/2),𝑗+𝑥′
(𝑁/2+1),𝑗)| ≤|𝑥𝑢,𝑗−𝑥′
𝑢,𝑗| = |𝛿𝑗|.

Dividing by 2, the coordinate shift of the interpolated median is at most half of the rank-sum displacement:

|[𝑓(𝒟)]𝑗−[𝑓(𝒟′)]𝑗| ≤1

2|𝛿𝑗|.

Squaring both sides and summing across all 𝑑coordinates
yields

‖𝑓(𝒟) −𝑓(𝒟′)‖22 =
𝑑
∑
𝑗=1
([𝑓(𝒟)]𝑗−[𝑓(𝒟′)]𝑗)2

≤
𝑑
∑
𝑗=1
(1

𝑑
∑
𝑗=1
𝛿2
𝑗= 1

2|𝛿𝑗|)
2
= 1

4‖x𝑢−x′𝑢‖22.

Taking square roots and applying the triangle inequality:

‖𝑓(𝒟) −𝑓(𝒟′)‖2 ≤1

2‖x𝑢−x′𝑢‖2 ≤1

2(2𝐶) = 𝐶,

establishing Δ2(Med) ≤𝐶for even 𝑁under linear interpolation.
We now show that each upper bound is attained by a witness
configuration supported on the first canonical basis vector e1 ∈ℝ𝑑,
where coordinates 2, … , 𝑑vanish for all clients and ‖x𝑖‖2 = |𝑥𝑖,1| ≤
𝐶.

• Odd 𝑁= 2𝑚+ 1: In cohort 𝒟, place 𝑚+ 1 clients at −𝐶e1
(including client 𝑢) and 𝑚clients at +𝐶e1. The central rank
along coordinate 1 is 𝑥(𝑚+1),1 = −𝐶, so 𝑓(𝒟) = −𝐶e1. In
cohort 𝒟′, replace client 𝑢with x′𝑢= +𝐶e1. Then 𝒟′ contains 𝑚clients at −𝐶e1 and 𝑚+ 1 clients at +𝐶e1. The
central rank is 𝑥′
(𝑚+1),1 = +𝐶, so 𝑓(𝒟′) = +𝐶e1. The displacement is

‖𝑓(𝒟′) −𝑓(𝒟)‖2 = ‖(+𝐶e1) −(−𝐶e1)‖2 = 2𝐶.

• Even 𝑁= 2𝑚with lower median: In cohort 𝒟, place
𝑁/2 = 𝑚clients at −𝐶e1 (including client 𝑢) and 𝑁/2 = 𝑚
clients at +𝐶e1. The lower median is rank 𝑁/2: 𝑥(𝑚),1 =
−𝐶, so 𝑓(𝒟) = −𝐶e1. In cohort 𝒟′, replace client 𝑢with

)

x′𝑢= +𝐶e1, leaving 𝑚−1 clients at −𝐶e1 and 𝑚+1 clients at
+𝐶e1. The rank 𝑁/2 entry is now 𝑥′
(𝑚),1 = +𝐶, so 𝑓(𝒟′) =
+𝐶e1. The displacement is

‖𝑓(𝒟′) −𝑓(𝒟)‖2 = ‖(+𝐶e1) −(−𝐶e1)‖2 = 2𝐶.

• Even 𝑁= 2𝑚with interpolated median: In cohort 𝒟,
place 𝑁/2 + 1 = 𝑚+ 1 clients at −𝐶e1 (including client 𝑢)
and 𝑁/2 −1 = 𝑚−1 clients at +𝐶e1. Both central order
statistics equal −𝐶, so 𝑓(𝒟) = 1

2(−𝐶+ (−𝐶))e1 = −𝐶e1.
In cohort 𝒟′, replace client 𝑢with x′𝑢= +𝐶e1, leaving 𝑚
clients at −𝐶e1 and 𝑚clients at +𝐶e1. The two central order statistics are 𝑥′
(𝑚),1 = −𝐶and 𝑥′
(𝑚+1),1 = +𝐶, yielding

𝑓(𝒟′) = 1

2(−𝐶+ (+𝐶))e1 = 0. The displacement is

‖𝑓(𝒟′) −𝑓(𝒟)‖2 = ‖0 −(−𝐶e1)‖2 = 𝐶.

Because every witness satisfies the clipping bound, the upper
bounds are exact and tight.
□

None of these sensitivities decreases with cohort size 𝑁:
whether 2𝐶or 𝐶, the sensitivity is constant across all 𝑁, confirming that noise calibration for the coordinate median cannot
scale down with the client population. The platform’s robust
aggregation module executes torch.quantile at 𝑞= 0.5 (the interpolated median); its replace-one sensitivity is therefore exactly
𝐶for even cohort sizes and 2𝐶for odd ones.

A.6
Floating-Point Truncation in
Implementation

In the platform implementation (across modules robust_aggrega
tion, sensitivity, and composed_strategy), the integer trimming count on each tail is computed as:

𝑘= int(trim_ratio × 𝑁).

In idealized arithmetic, this expression corresponds to the mathematical floor 𝑘= ⌊𝛽𝑁⌋. Under binary floating-point arithmetic
(IEEE-754), however, representation error in the floating-point
product can cause 𝛽×𝑁to evaluate strictly below the mathematical
integer product. When binary representation evaluates infinitesimally below an integer, integer truncation yields 𝑘= ⌊𝛽𝑁⌋−1
rather than 𝑘= ⌊𝛽𝑁⌋.
Because the runtime aggregation function, the sensitivity calculator, and the strategy noise calibration pipeline compute 𝑘
using identical floating-point expressions over the public cohort
size 𝑁, the aggregation operator and the differential privacy noise
multiplier instantiate the identical integer 𝑘. Consequently, Theorem A.2 holds with 𝑘as computed in floating-point arithmetic by
the implementation.

A.7
Add/remove proof and tightness

Write 𝑎(𝑖)𝑗for the 𝑖th order statistic on coordinate 𝑗before insertion,
and 𝑣= 𝑆(𝒟∪{𝑥}) −𝑆(𝒟). When 𝑛< 2𝑘, both retained windows
are empty. For 𝑛≥2𝑘, the new window gains 𝑎(𝑘)𝑗if 𝑥𝑗falls below
the lower trim boundary, 𝑎(𝑛−𝑘+1)𝑗if it exceeds the upper boundary,
and 𝑥𝑗otherwise. Thus

𝑣𝑗= clamp(𝑥𝑗, 𝑎(𝑘)𝑗, 𝑎(𝑛−𝑘+1)𝑗).

This identity includes 𝑛= 2𝑘and ties.


---

## Page 16

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

If |𝑣𝑗| > |𝑥𝑗|, either the lower trim boundary is positive or the
upper trim boundary is negative. At least 𝑛−𝑘+ 1 old values then
have magnitude at least |𝑣𝑗|. Otherwise 𝑣2
𝑗≤𝑥2
𝑗and at least 𝑘old
values have magnitude at least |𝑣𝑗|, using the upper 𝑘values for
𝑣𝑗≥0 and the lower 𝑘for 𝑣𝑗< 0. Both cases imply

(𝑛−𝑘+ 1)𝑣2
𝑗≤
𝑛
∑
𝑖=1
𝑎2
(𝑖)𝑗+ (𝑛−2𝑘+ 1)𝑥2
𝑗.

Summing over coordinates and applying the joint clipping bound
gives (𝑛−𝑘+ 1)‖𝑣‖22 ≤(2𝑛−2𝑘+ 1)𝐶2, which proves Theorem 3.3.
For tightness, use 2𝑛coordinates with indices cyclic modulo 𝑛.
In coordinate 𝑗≤𝑛, set 𝑥𝑗= 𝐶/√𝑛and give 𝑘consecutive old
clients starting at 𝑗the same entry. In coordinate 𝑛+𝑗, set 𝑥𝑛+𝑗= 0
and give 𝑛−𝑘+ 1 consecutive old clients starting at 𝑗the entry

𝑛−𝑘
𝑛(𝑛−𝑘+ 1).

𝑏= 𝐶
√

Set all remaining entries to zero. Each old vector has squared norm
𝑘𝐶2/𝑛+(𝑛−𝑘+1)𝑏2 = 𝐶2 and ‖𝑥‖2 = 𝐶. The insertion contributes
𝐶/√𝑛on each of the first 𝑛coordinates and 𝑏on each of the last
𝑛. Hence ‖𝑣‖22 = 𝐶2 + 𝑛𝑏2, attaining the claimed value. In one dimension the clamp gives |𝑣1| ≤𝐶, attained when all entries equal
𝐶.
The original mixed-owner and zero-newcomer witnesses both
use 𝑁pub = 50, 𝑛= 20 and 𝑘= 5. With 𝑥= 0, the same inequality
improves to ‖𝑣‖22 ≤𝑛𝐶2/(𝑛−𝑘+ 1), which the zero-newcomer
witness attains.


---

## Page 17

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

B
Population Scaling of DP-FedAvg

Under Poisson sampling the realised cohort |𝑆𝑡| fluctuates around
𝑞𝑁pop. Dividing by |𝑆𝑡| makes every client’s contribution depend
on whether others were sampled, so sensitivity is no longer that
of a single clipped update. Under add/remove client adjacency,
the strict release ledger withholds the realised cohort size |𝑆𝑡|
(Section 4). The platform admits the fixed-denominator mean
1
𝑁pub ∑𝑖∈𝑆𝑡𝑥𝑖with 𝑁pub = 𝑞𝑁pop and sensitivity 𝐶/𝑁pub under

add/remove. Theorem 3.3 bounds fixed-denominator trimming
under add/remove. Study C22 evaluates that mechanism in a separate research harness (Section 5.8). The platform currently admits
the fixed-denominator clipped mean for this setting.
The task is a linear head (5,130 parameters, zero-initialised) on
frozen ResNet-18 features of CIFAR-10, partitioned across clients
with a Dirichlet partition (𝛼= 0.5), evaluated over 5 seeds. Hyperparameters were tuned once, on the run 𝑁= 1,000, 𝑞= 0.05,
𝑇= 50, 𝜖= 4.0, and reused for every run; the selected local learning rate (0.05) lies on the lower edge of its grid, so a better value
may lie outside it. The non-private reference is a centrally trained
head (Adam, learning rate 10−3, batch 256, 30 epochs, not tuned)
reaching 83.51% test accuracy.
At a fixed sampling rate 𝑞, the noise multiplier does not depend on population size 𝑁pop; what changes with 𝑁pop is expected cohort 𝑞𝑁pop, which divides the noise standard deviation
𝑧𝐶/(𝑞𝑁pop). At 𝑁= 1,000, 𝜖= 1, and 𝑇= 50, lowering 𝑞from
0.05 to 0.01 lowers test accuracy from 74.27% to 56.07%, a drop of
18.20 percentage points. Separately, at 𝑞= 0.01 the private model
is 22.80 percentage points below the clipped clean model (78.87%).

)


---

## Page 18

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

Table 4: DP-FedAvg under Poisson sampling: test accuracy (%, mean ± sd over 5 seeds) of a linear head on frozen ResNet-18
features of CIFAR-10, Dirichlet partition (𝛼= 0.5), 𝛿= 1 × 10−5. Hyperparameters tuned once at 𝜖= 4.0 and reused. Centrally
trained non-private head: 83.51% (Adam lr 1e-3, batch 256, 30 epochs, zero init, seed 0; not tuned).

𝑇
𝑁
𝑞(𝑞𝑁)
clipped, no noise
𝜖= 8
𝜖= 4
𝜖= 2
𝜖= 1

50
1,000
0.01 (10)
78.87 ± 0.57
72.39 ± 0.33 68.72 ± 0.68 63.62 ± 1.37 56.07 ± 2.35
50
1,000
0.05 (50)
79.91 ± 0.11
79.25 ± 0.18 78.64 ± 0.18 77.41 ± 0.17 74.27 ± 0.36
50
5,000
0.01 (50)
77.97 ± 0.17
77.44 ± 0.22 76.96 ± 0.19 76.28 ± 0.31 74.79 ± 0.48
50
5,000
0.05 (250)
78.16 ± 0.18
78.14 ± 0.15 78.10 ± 0.13 78.05 ± 0.13 77.72 ± 0.10
50
10,000 0.01 (100)
76.84 ± 0.11
76.56 ± 0.14 76.42 ± 0.12 76.15 ± 0.16 75.52 ± 0.25
50
10,000 0.05 (500)
77.04 ± 0.06
76.98 ± 0.06 76.95 ± 0.06 76.96 ± 0.09 76.82 ± 0.11

200 1,000
0.01 (10)
81.53 ± 0.15
72.61 ± 0.70 69.17 ± 0.99 65.27 ± 1.18 60.19 ± 1.66
200 1,000
0.05 (50)
81.91 ± 0.14
80.50 ± 0.16 79.06 ± 0.27 75.73 ± 0.30 68.88 ± 0.71
200 5,000
0.01 (50)
80.58 ± 0.26
79.76 ± 0.18 79.23 ± 0.32 78.47 ± 0.35 76.79 ± 0.41
200 5,000
0.05 (250)
80.77 ± 0.07
80.69 ± 0.13 80.57 ± 0.10 80.26 ± 0.12 79.33 ± 0.29
200 10,000 0.01 (100)
79.85 ± 0.15
79.45 ± 0.25 79.23 ± 0.28 78.96 ± 0.32 78.52 ± 0.41
200 10,000 0.05 (500)
79.92 ± 0.10
79.84 ± 0.18 79.78 ± 0.16 79.75 ± 0.18 79.31 ± 0.21


---

## Page 19

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

Table 5: Canary audit on synthetic data, Poisson sampling
(𝑁= 1,000, 𝑞= 0.05, 𝑇= 20; 250 canaries pooled over 5 seeds).
A defect counts as detected when the lower end of the 95%
interval exceeds the nominal 𝜖. Record: gate_g3_poisson_audit.json.

Run
𝑧
𝜖acc
̂𝜖
95% CI
Verdict

calibrated
0.640
8.00
1.69
[1.04, 2.38]
consistent
calibrated
0.880
4.00
1.27
[0.66, 1.91]
consistent
calibrated
1.223
2.00
0.96
[0.39, 1.57]
consistent
calibrated
1.754
1.00
0.72
[0.17, 1.32]
consistent

noise ÷2 (nominal 𝜖= 4)
0.440
18.1
2.40
[1.67, 3.16]
missed
noise ÷4 (nominal 𝜖= 4)
0.220
81.5
4.57
[3.60, 5.61]
missed
noise ÷8 (nominal 𝜖= 4)
0.110
413.0
7.71
[6.34, 9.29]
detected

C
Canary Audit on Synthetic Data

We run the canary audit of Andrew et al. [5] on a synthetic task:
Gaussian features with labels from a random linear map. It evaluates isotropic canaries under Poisson sampling (𝑁= 1,000, expected cohort 50, 20 rounds, 250 canaries and 1,000 unseen samples
pooled over 5 seeds). The record is gate_g3_poisson_audit.json
(recorded on a clean tree). Projecting canaries into an orthogonal
subspace did not change audit power measurably. This audit explicitly exercises the DP-FedAvg clipped mean path under Poisson
sampling, not the coordinate-wise trimmed mean. Scores are computed from the final model only.
For each calibrated 𝜖the empirical estimate is consistent with
the accounted value. This is one attack’s lower bound and does
not establish that the accounting is tight or correct. We count an
under-noising defect as detected only when the lower end of the
95% confidence interval exceeds the claimed 𝜖. By that criterion the
audit misses noise divided by two and by four, and detects noise
divided by eight (Table 5).
A separate synthetic regression test runs the shipped fullparticipation trimmed strategy for eight rounds with strict ledger
enforcement. It fixes the other 𝑁−1 clients in the witness from
Proposition A.3 and tests both choices of the client at ±𝐶𝑒1. The
test checks the predicted un-noised shift, the scale of the sampled
perturbations, and the suppression of client-derived diagnostics.
This strategy-level test checks calibration under those inputs. An
empirical privacy lower bound would require a specified estimator,
confidence procedure, and power assessment.

)


---

## Page 20

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

D
Exploratory Evidence from Existing Records

These studies were exploratory: they were not pre-registered and
are reported without inference claims. All four investigations were
conducted during platform development and exploratory scoping
to evaluate architectural boundaries and candidate defenses.

D.1
Poisoning Attack Suite across Aggregation
Rules

Configuration: No differential privacy (privacy mode none, noise
multiplier 0.0). Evaluated on balanced Kermany chest X-ray features across 80 clients (𝑞= 1, 8 rounds, server ℓ2 clip bound 𝐶=
0.4) over 10 seeds. We varied the aggregation rule across seven
candidates under five poisoning attacks (sign-flip scale 𝜆SF = −10,
IPM scale 4, ALIE 𝑧ALIE = 20, label flip, free-rider) at an attacker
fraction of 20%.

Table 6: Exploratory attack suite (accuracy %, mean ± SD
across 10 seeds; no DP).

Attack
Mean
Trimmed
Median
Centered Clip

Clean
79.7 ± 1.9
79.2 ± 2.1
76.9 ± 3.0
79.7 ± 1.9
Sign-flip
79.6 ± 3.0
80.3 ± 2.4
79.1 ± 3.7
79.6 ± 3.0
IPM
79.3 ± 1.8
80.8 ± 1.7
80.9 ± 2.3
79.3 ± 1.8
ALIE
79.8 ± 2.0
79.7 ± 2.0
79.9 ± 2.3
79.8 ± 2.0
Label flip
79.9 ± 2.1
78.9 ± 4.3
79.9 ± 3.5
79.9 ± 2.1
Free-rider
79.8 ± 2.1
80.4 ± 1.6
80.8 ± 2.3
79.8 ± 2.1

Under server ℓ2 clipping at 𝐶= 0.4, no evaluated attack degrades mean or trimmed mean by more than 0.4 points on average, supporting the observation that norm bounding without noise
blunts these heuristic poisoning vectors.

D.2
Local versus Central Differential Privacy

Configuration: Central DP versus local DP across 𝜖∈{1, 2, 4, 8,
16, 32} at 𝛿= 10−5 under replace-one client adjacency. Balanced
Kermany chest X-ray features across 80 clients (8 rounds, server
clip 𝐶= 0.4) over 10 seeds, comparing clean execution against an
IPM attack (scale 4, 20% compromised clients).

Table 7: Central vs. local DP for clipped mean (accuracy %,
mean ± SD across 10 seeds; 𝛿= 10−5).

𝜖
Central Clean
Local Clean
Central IPM
Local IPM

1
71.9 ± 5.7
53.9 ± 7.9
64.1 ± 9.2
50.0 ± 0.0
2
76.6 ± 2.7
56.9 ± 8.3
71.5 ± 6.5
50.0 ± 0.0
4
77.2 ± 2.4
63.3 ± 6.9
75.6 ± 3.1
50.0 ± 0.0
8
78.7 ± 1.6
71.4 ± 5.0
77.8 ± 1.9
47.1 ± 9.1
16
78.8 ± 1.8
76.3 ± 4.2
77.8 ± 3.8
47.0 ± 9.5
32
79.1 ± 2.2
78.4 ± 2.3
78.8 ± 2.4
48.9 ± 3.3

Local differential privacy collapses to chance accuracy under inner product manipulation across all privacy levels, whereas central
differential privacy preserves non-trivial utility across 𝜖≥1.

D.3
Candidate Feature Encoders under
Differential Privacy

Configuration: Centralised pre-screening with no differential privacy on 68, 650 train images, followed by federated central DP

(𝜖∈{8, 4, 1}, 𝛿= 10−5, exact GDP calibration) on 5 seeds. We
varied the representation across ResNet-18 (R0, width 512), CheXpert DenseNet (R1, width 1024), DINOv2 ViT-B (R2, width 768),
and MIMIC DenseNet (R3, width 1024).

Table 8: Screening gate AUROC (centralised, no DP; 2, 000
bootstraps) and federated DP AUROC for R2 (5 seeds; 𝛿=
10−5). The Diff vs. Matched R0 column compares R1 and R3
against R0 in centralised training, R2 (clean) against clean
federated R0, and R2 at 𝜖∈{8, 4, 1} against federated R0 at
matched 𝜖.

Representation
Width
Central AUROC
Federated DP AUROC
Diff vs. Matched R0

R0 (ResNet-18)
512 0.8220 [+0.8030, +0.8386]0.8073 [+0.7865, +0.8261]
—
R1 (CheXpert)
1024 0.8289 [+0.8102, +0.8461]
—
+0.0069
R2 (DINOv2, clean) 768 0.8352 [+0.8171, +0.8518]0.8158 [+0.7954, +0.8346]
+0.0085
R2 (𝜖= 8)
768
—
0.7875 [+0.7669, +0.8070]
+0.0096
R2 (𝜖= 4)
768
—
0.7431 [+0.7226, +0.7636]
+0.0117
R2 (𝜖= 1)
768
—
0.6006 [+0.5815, +0.6217]
+0.0140
R3 (MIMIC)
1024 0.8314 [+0.8125, +0.8479]
—
+0.0094

Although DINOv2 clears the centralised screening gate over
ResNet-18, the wider representation expands parameter dimension
and scales ℓ2 noise, yielding no statistically detectable advantage
in DP cost under federated central differential privacy.

D.4
Distributed Differential Privacy over
Secure Aggregation

Configuration: Distributed differential privacy using the Skellam
mechanism over coded LightSecAgg (40 colluders, 64 survivors)
versus central DP with RDP accountant, across quantization
bitwidths 𝑏∈{20, 16, 14, 12} at 𝛿= 10−5 over 5 seeds. We evaluated clean utility and clip-skipping sign-flip attacks at 𝜖= 4 with
four and sixteen compromised clients.

Table 9: Distributed vs. central DP AUROC and clip-skipping
poisoning degradation (𝜖= 4, 𝛿= 10−5, 5 seeds). For clean
rows, Central RDP and Dist columns report clean AUROC,
and Diff is the clean AUROC difference (Dist −Central). For
attacked rows, Central RDP and Dist columns report postattack AUROC, and Diff is the excess attack damage inflicted
under distributed DP (DamageDist −DamageCentral), where
damage is defined as clean AUROC minus attacked AUROC.

Condition
Central RDP
Dist (𝑏= 16)
Diff
95% CI

Clean utility: Diff is clean AUROC difference (Dist −Central)
Clean (𝜖= 8)
0.7698
0.7723
+0.0025
[−0.0039, +0.0083]
Clean (𝜖= 4)
0.7105
0.7148
+0.0043
[−0.0048, +0.0127]
Clean (𝜖= 1)
0.5673
0.5694
+0.0021
[−0.0157, +0.0175]

Poisoning attack: Diff is excess damage (DamageDist −DamageCentral)
Sign-flip (4 atk, 𝜖= 4)
0.7000
0.2540
+0.4502
[+0.4121, +0.4886]
Sign-flip (16 atk, 𝜖= 4)
0.6582
0.4819
+0.1805
[+0.1617, +0.1983]

Distributed differential privacy matches central differential privacy utility under benign operation, but because clients add noise
prior to cryptographic aggregation, malicious clients can bypass
local clipping and inflict severe poisoning degradation.


---

## Page 21

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

D.5
Exploratory Patterns across Privacy
Budgets, Attacker Fractions, and
Heterogeneity

Across the 9 exploratory configurations, three patterns emerge
across the 1,440 exploratory runs (and 1,600 total suite runs):

• Larger Privacy Budgets Mitigate Sensitivity Inflation:
At 𝜖= 4.0 and 𝜖= 8.0 (𝑁= 80), Gaussian perturbation
is smaller (𝑧= 3.67 and 𝑧= 1.95). The primary difference
𝑄att
11 −𝑄att
10 under attack shifts to +0.89 percentage points
(95% CI [-0.37, +2.14]) and +0.81 percentage points (95% CI
[-0.08, +1.71]). Attacked interaction is unresolved (−0.45,
95% CI [-1.79, +0.90] and −0.52, 95% CI [-1.47, +0.43]), while
clean interaction narrows to −1.32 (95% CI [-2.53, -0.12])
and −1.04 (95% CI [-1.84, -0.23]). At smaller cohort size
𝑁= 40 (𝜖= 1.0), 𝑄att
11 −𝑄att
10 under attack is −0.40 points
(95% CI [-1.35, +0.56]), with clean interaction −4.04 (95%
CI [-6.11, -1.97]). Note that the 𝜖and 𝑁findings are superseded by the pre-registered factorial price-map study
(Section 5.5).
• Higher Attacker Fractions Do Not Restore Robust Advantage Under Strict Privacy: Increasing compromised
clients to 30% (𝑁= 80) expands the noise-free advantage
of trimming to +2.55 points (95% CI [+1.43, +3.68]). However, under 𝜖= 1.0 privacy, 𝑄att
11 −𝑄att
10 remains negative:
−1.58 points (95% CI [-2.54, -0.62]). At 15% compromised
clients, 𝑄att
11 −𝑄att
10 is −1.51 points (95% CI [-2.93, -0.08]).
In the 30% attacker exploratory configuration (𝑛byz = 24),
trimming parameter 𝛽was held fixed at 0.2 (𝑘= 16 <
𝑛byz = 24) so that the sensitivity bound remained constant;
consequently, at least 8 compromised updates always survive trimming on each coordinate. Trimming parameter 𝛽
was held constant to isolate the impact of attacker fraction
at fixed sensitivity, since increasing 𝛽to filter all 24 attackers would inflate sensitivity further. Across all evaluated
attacker proportions (15%, 20%, and 30%), coordinate trimming never resolves a positive benefit under 𝜖= 1.0 privacy.
• Data Heterogeneity Increases Variance: Under non-IID
Dirichlet client partitioning (𝛼= 0.5), seed-to-seed variance increases. The primary difference 𝑄att
11 −𝑄att
10 under
attack spans wide intervals containing zero at both 𝜖= 4.0
(−0.76, 95% CI [-3.54, +2.02]) and 𝜖= 8.0 (+2.74, 95% CI
[-2.20, +7.67]), resolving no significant advantage with calibrated Gaussian noise.

D.6
Round-by-Round Dynamics and Stopping
Sensitivity

The pre-registered protocol evaluates all primary and secondary
hypotheses at the final communication round (𝑇= 8). Figure 6
plots the paired difference 𝐷= 𝑄att
11 −𝑄att
10 across rounds 1 through
8. In the primary IPM suite (𝑁= 80, 𝜖= 1.0), coordinate-wise
trimming is significantly negative in 7 of the earlier rounds before widening to an unresolved outcome at round 8 (at round 7,
𝐷= −1.25 points, 95% CI [-1.91, -0.59]). During these rounds,
the private clean mean has not fully converged, rising from 70.15

)

Difference D = Q11 −Q10 across rounds

Factorial difference D (points)

−1

−2

Break-even (D = 0)

IPM primary (N = 80, ε = 1)

−3

Sign-flip primary (N = 80, ε = 1)

Price map repeat (N = 80, ε = 1)

1
2
3
4
5
6
7
8
Training round

Figure 6: Per-round factorial difference 𝐷= 𝑄11 −𝑄10 under
attack across training rounds for the Kermany primaries:
IPM primary (𝑁= 80, 𝜖= 1), sign-flip primary (𝑁= 80, 𝜖=
1), and repeat (𝑁= 80, 𝜖= 1). Error bars indicate 95% Student-
𝑡confidence intervals; the dashed line marks zero difference
(𝐷= 0).

points at round 7 to 71.99 points at round 8. Under attack, complete optimization collapse occurs in a subset of private runs, ending at chance baseline in 2 of 20 private clipped mean runs and 3
of 20 private trimmed mean runs. In the 40-seed price-map repeat
of this configuration, the difference is significantly negative in 8
of its rounds, with collapse to chance in 3 of 40 private clipped
mean runs and 4 of 40 private trimmed mean runs. Under sign-flip
attack, the paired difference is significantly negative in 4 rounds.
Across all three Kermany suites, the early and intermediate rounds
consistently indicate a net cost of trimming.

D.7
ALIE Parameterization and Sensitivity

In the evasion-attack study (Section 5.6), the ALIE attack parameter 𝑧ALIE = 0.4888 was computed using the cumulative normal
threshold from Algorithm 3 of the arXiv preprint [11] (Φ−1((𝑁−
𝑠ALIE)/𝑁) with 𝑠ALIE = ⌊𝑁/2 + 1⌋−𝑛byz). The published NeurIPS
version specifies Φ−1((𝑁−𝑛byz −𝑠ALIE)/(𝑁−𝑛byz)), yielding
𝑧ALIE = 0.2777 at 𝑁= 80 with 𝑛byz = 16. An exploratory rerun
at this NeurIPS strength across 40 seeds yields paired difference
𝐷= −4.57 percentage points (95% CI [-5.65, -3.48]) and degradation of the private clipped mean of -0.32 points (95% CI [-0.78,
+0.15]). Under both parameterizations, ALIE does not inflict substantial degradation once updates are clipped, and coordinate trimming provides no resolved net benefit with calibrated Gaussian
noise.

D.8
Design and Attack Implementation Details

We document design properties that shape the empirical outcomes:

• Attacker Count and Trim Parameter: Across all initial
cohort sizes (𝑁∈{80, 160, 320}), the attacker count 𝑛byz
equalled the trimmed coordinate count 𝑘(16, 32 and 64


---

## Page 22

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

compromised clients respectively, with 𝛽
= 0.2). This
configuration represents the most favorable setting for
coordinate-wise trimming, as Byzantine updates saturate
one trimmed tail without exceeding trimming capacity.
This caveat is no longer untested: Study C7 (Appendix E.2)
evaluated attacker counts of 8 (< 𝑘) and 24 (> 𝑘) against
fixed 𝑘= 16, finding that trimming resolves as a cost
with calibrated Gaussian noise across all configurations
(𝐷= −4.00 and −1.71 percentage points under IPM; −3.66
and −1.63 under sign-flip).
• Server Clipping Bound: The server clipping bound 𝐶=
0.4 is 20× to 25× below median unclipped honest update
norms (8.0 to 10.1). Because honest and adversarial updates
are heavily truncated to uniform ℓ2 norm, the attack scaling parameters in IPM and sign-flip do not alter clipped uploads. This caveat is likewise no longer untested: Study C6
(Appendix E.1) evaluated looser clipping bounds up to 𝐶=
8 approaching median honest update norms, finding that
trimming resolves as a cost with calibrated Gaussian noise
across all evaluated bounds (𝐷= −1.06, −1.73, and −1.05
points under IPM; −4.85, −4.87, and −3.89 under Fang).
• Attack Information Model: Attacks are evaluated under
full knowledge of honest client updates, but attack vectors are constructed from unclipped updates rather than
clipped updates. Attacks are not clip-aware. Fang’s attack
is applied directly in gradient update space.
• Data Subsampling: Each evaluated configuration draws
an independent balanced train/test subsample based on its
seed base. Consequently, the 40-seed price-map repeat of
the primary configuration evaluates an independent data
draw from the original 20-seed IPM suite.
• Utility Regime: On Kermany at 𝜖= 1.0, both private
models achieve accuracy substantially below the central
unclipped linear probe ceiling of 81.0%, operating in a
low-utility regime where perturbation noise dominates
fine-grained feature separation.


---

## Page 23

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

E
Limits Studies and the Trim-Aware
Follow-Up

To evaluate whether the empirical findings survive the boundary
conditions and potential objections identified in our disclosures,
fourteen further studies (Studies C6–C19) were executed. Every
study was pre-registered before running: study questions, configurations, seeds, and decision rules were committed to version
control prior to executing any run, and all studies used the same
committed harness (hash a515c65c…) with pinned configuration
hashes. Across the project’s historical C1–C19 studies (nineteen
studies, 39,360 total runs), these fourteen suites systematically
test variations in clipping thresholds, attacker proportions, client
data heterogeneity, per-client volume, repeat sample sizes, training horizons, noise matching, per-rule hyperparameter tuning,
an extended tuning grid, unclipped baseline attacks, adaptive
clip-respecting attacks, and cohort scaling up to 𝑁= 640 across
standard and adaptive attacks. Across all 48 historical settings in
these suites at 𝜖= 1 under full participation, coordinate-wise trimming resolves as a cost in 33, remains unresolved in 13, and pays in
2 under study-local adjustments (Figure 7). Across the full family
of 55 registered historical tests at 𝜖= 1, joint Holm adjustment
yields 2 pays, 33 costs, and 20 unresolved. Joint adjustment yields
five fewer costs and five more unresolved than summing studylocal tallies. Both gains in Study C18 at 𝑁= 160 and 𝑁= 320
remain resolved as paying under joint Holm adjustment. The preregistered prediction that 𝑁= 160 would lose resolution failed.
An unresolved label can accompany a nominal interval excluding
zero. This evaluation is across historical tested settings under full
participation. It does not establish globally universal behavior or
independent replication. In a sensitivity analysis pooling protocolmatched repeat tests into 47 comparison units, Holm adjustment
yields 3 pay, 30 cost, and 14 unresolved.

Study
Runs
Study
Runs

C1
1,600
C11
640
C2
1,600
C12
320
C3
160
C13
8,320
C4
3,840
C14
1,760
C5
960
C15
1,920
C6
1,920
C16
960
C7
1,280
C17
1,920
C8
960
C18
1,920
C9
3,840
C19
4,800
C10
640
C21
2,560

Historical total (Studies C1–C19)
39,360

E.1
Study C6: Looser Server Clipping

Question: Does the lack of net robust benefit with calibrated
Gaussian noise arise because the tight server clipping bound
𝐶= 0.4 truncates updates 20× to 25× below honest norms, rendering attack scaling inert? Design: We varied 𝐶∈{0.4, 2, 8}
(where 𝐶= 8 approaches the median unclipped honest update
norm) crossed with two attacks (IPM scale 4 and Fang’s attack
𝑏= 2) at 𝑁= 80, 𝜖= 1 (six configurations, forty seeds each).
Results: Trimming resolves as a cost with calibrated Gaussian
noise across all six configurations after Holm adjustment: for IPM,

)

Trimming pays
Trimming costs

C4: IPM repeat (N = 80, ε = 1)

C6: C = 0.4, IPM

C6: C = 2, IPM

C6: C = 8, IPM

C6: C = 0.4, Fang

C6: C = 2, Fang

C6: C = 8, Fang

C7: 10% att (8 < k), IPM

C7: 30% att (24 > k), IPM

C7: 10% att (8 < k), Sign-flip

C7: 30% att (24 > k), Sign-flip

C8: Dirichlet α = 1.0, IPM

C8: Dirichlet α = 0.5, IPM

C8: Dirichlet α = 0.1, IPM

C9: Fixed vol N = 80, ε = 1

C9: Fixed vol N = 160, ε = 1

C9: Fixed vol N = 320, ε = 1

C10: Sign-flip repeat

C10: CIFAR-10 repeat

C11: T = 16 rounds, IPM

C11: T = 32 rounds, IPM

C14: N = 80, ε = 1 (ext. grid)

C13: N = 80, ε = 1 (tuned)

C13: N = 160, ε = 1 (tuned)

C15: C = 0.4, IPM ×4

C15: C = 0.4, IPM ×10

C15: C = 0.4, Sign-flip ×10

C16: 20% att, adaptive

C16: 30% att, adaptive

C17: 20% att, adaptive

C17: 30% att, adaptive

C18: Adaptive N = 160

C18: Adaptive N = 320

C18: Adaptive N = 640

C19: IPM N = 160

C19: IPM N = 320

C19: IPM N = 640

C19: Sign-flip N = 160

C19: Sign-flip N = 320

C19: Sign-flip N = 640

C19: ALIE N = 160

C19: ALIE N = 320

C19: ALIE N = 640

C19: Min-Max N = 160

C19: Min-Max N = 320

C19: Min-Max N = 640

C19: Fang N = 160

C19: Fang N = 320

C19: Fang N = 640

−5.0
−2.5
0.0
2.5
5.0

Paired difference D = Qatt
11 −Qatt
10  (points)

Figure 7: Forest plot of paired accuracy difference 𝐷= 𝑄att
11 −
𝑄att
10 (percentage points, final round) across all registered
configurations in the limits and robustness studies (C6–C19)
at target 𝜖= 1, with 95% confidence intervals. Trimming resolves as a cost in 33 of 48 registered settings (unresolved in
13, paying in 2).


---

## Page 24

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

𝐷= −1.06 percentage points (𝐶= 0.4, 95% CI [-1.78, -0.33]),
𝐷= −1.73 points (𝐶= 2, CI [-2.46, -1.00]), and 𝐷= −1.05
points (𝐶= 8, CI [-1.77, -0.33]); for Fang’s attack, 𝐷= −4.85
points (𝐶= 0.4, CI [-5.95, -3.74]), 𝐷= −4.87 points (𝐶= 2, CI
[-5.81, -3.92]), and 𝐷= −3.89 points (𝐶= 8, CI [-4.76, -3.02]).
Failed Prediction: We registered the prediction that with looser
clipping, attacks would become active and the non-private benefit
of trimming under attack (𝑄att
01 −𝑄att
00 ) would become positive.
This prediction failed: the only resolved non-private benefit occurred at tight clipping under IPM (𝐶= 0.4, +1.44 points, CI
[+0.97, +1.91]); at 𝐶= 2 (+0.40 points) and 𝐶= 8 (+0.79 points)
it was unresolved, and against Fang at 𝐶= 2 trimming resolved
as hurting (𝑄att
01 −𝑄att
00 = −1.62 points, CI [-2.28, -0.97]). Attacks
at benchmark strengths remained mild for the non-private mean
even when clipping was loose, showing that tight clipping is only
part of why poisoning is blunted.

E.2
Study C7: Attacker Count Different from
Trim Count

Question: Does trimming fail to pay with calibrated Gaussian
noise because the attacker count 𝑛byz was matched to the coordinate trim count 𝑘= 16 (𝛽= 0.2)? Design: We varied attacker
proportions to 10% (𝑛byz = 8 < 𝑘) and 30% (𝑛byz = 24 > 𝑘)
against fixed trim count 𝑘= 16 at 𝑁= 80, 𝜖= 1, crossed with
IPM and sign-flip (four configurations, forty seeds each). Results:
Trimming resolves as a cost with calibrated Gaussian noise across
all four configurations after Holm adjustment: for IPM, 𝐷= −4.00
percentage points (8 attackers, 95% CI [-4.90, -3.09]) and 𝐷= −1.71
points (24 attackers, CI [-2.65, -0.78]); for sign-flip, 𝐷= −3.66
points (8 attackers, CI [-4.46, -2.87]) and 𝐷= −1.63 points (24
attackers, CI [-2.25, -1.01]). Failed Prediction: We registered the
prediction that under-trimming (24 attackers > 𝑘) would not help
trimming. This prediction failed in part in the absence of noise:
the non-private benefit of trimming under attack became positive
and resolved (+2.86 points for IPM, CI [+2.14, +3.57]; +2.11 points
for sign-flip, CI [+0.71, +3.51]), and trimming avoided more attack
damage with calibrated Gaussian noise (+3.43 and +4.24 points).
However, because trimming’s clean noise penalty remained substantially larger (-5.14 and -5.87 points), trimming continued to
resolve as a net cost with calibrated Gaussian noise.

E.3
Study C8: Non-IID Client Partitions

Question: Does client data heterogeneity change the balance between attack damage avoided and the upfront clean privacy noise
penalty? Design: We replaced the IID partition with Dirichlet
client partitions across concentration parameters 𝛼∈{1, 0.5, 1/10}
under IPM attack at 𝑁= 80, 𝜖= 1 (three configurations, forty
seeds each). Results: Trimming resolves as a cost at 𝛼
= 1
(𝐷= −1.22 percentage points, 95% CI [-1.80, -0.65]) and is unresolved at 𝛼= 0.5 (𝐷= −0.12 points, CI [-1.15, +0.92]) and
𝛼= 1/10 (𝐷= −0.71 points, CI [-1.54, +0.12]). At 𝛼= 1/10,
all attacked models collapsed to chance (50%), so an unresolved
outcome reflects task failure rather than performance parity.
Failed Prediction: We registered the prediction that non-IID partitioning would raise the clean cost of trimming with calibrated
Gaussian noise. This prediction failed in direction: the clean cost

fell from the IID baseline (-4.30 points at 𝛼= 1, -3.87 points at
𝛼= 0.5, and -2.74 points at 𝛼= 1/10). This decrease is confounded
with lower baseline accuracy, as heterogeneous models have less
performance to lose. Non-private benefit under attack remained
unresolved across all non-IID settings.

E.4
Study C9: Fixed Images per Client

Question: In the price map (Study C4), cohort size 𝑁grew by splitting a fixed set of 2,682 training images, confounding cohort size
with per-client data volume. Does trimming pay when per-client
data volume is held constant as 𝑁scales? Design: We evaluated
the full 3 × 4 price map (𝑁∈{80, 160, 320} × 𝜖∈{1, 2, 4, 8}, IPM)
with exactly eight training images per client at every 𝑁, so that
total training images grew with cohort size (640, 1,280, 2,560 images; twelve configurations, forty seeds each). Results: Trimming
resolves as paying after Holm adjustment at 𝑁= 320 for 𝜖≥4 in
both the split-data and fixed-volume designs: at 𝜖= 4, 𝐷= +1.36
percentage points (95% CI [+0.67, +2.04]); at 𝜖= 8, 𝐷= +1.50
points (CI [+0.83, +2.18]). At 𝑁= 160, the gains resolved in C4
did not replicate after Holm adjustment in C9 (𝐷= +0.91 points
at 𝜖= 4, CI [+0.04, +1.79]; 𝐷= +0.60 points at 𝜖= 8, CI [-0.26,
+1.47], both unresolved after Holm). Under OLS trend modeling,
the slope on 𝑁was 𝑏2 = +0.96 points per doubling of 𝑁(95% CI
[+0.63, +1.29], Holm 𝑝= 1.99×10−8) compared to C4’s +0.47, while
the 𝜖slope remained comparable (𝑏1 = +0.90 vs +0.87). At 𝜖= 1,
trimming did not resolve a gain at any cohort size (𝐷= −1.10,
−3.28, and −0.30).

E.5
Study C10: Registered Forty-Seed Repeats

Question: Do the unresolved twenty-seed sign-flip replication and
the negative CIFAR-10 replication hold under pre-registration with
doubled sample size (forty fresh seeds)? Design: We pre-registered
forty-seed repeats of sign-flip on Kermany and IPM on CIFAR-10
at 𝑁= 80, 𝜖= 1 with independent seed streams (two configurations, forty seeds each). Results: Both configurations resolve
as costs with calibrated Gaussian noise. For sign-flip on Kermany,
𝐷= −1.67 percentage points (95% CI [-2.44, -0.90]), resolving as a
cost and showing that the original twenty-seed unresolved verdict
(-0.94 points) reflected statistical power (1.69 points MDE) rather
than parity. For CIFAR-10, 𝐷= −1.49 percentage points (CI [-1.59,
-1.39]), confirming the cost in a low-utility regime close to chance.

E.6
Study C11: Extended Training Rounds

Question: Does coordinate trimming require more training
rounds to overcome its upfront privacy noise penalty? Design:
We evaluated 𝑇= 16 and 𝑇= 32 rounds under IPM at 𝑁= 80,
𝜖= 1, with the Gaussian noise multiplier recomputed by the platform accountant to maintain target privacy across rounds (two
configurations, forty seeds each). Results: More rounds do not
make trimming pay at 𝜖= 1. At 𝑇= 16, the paired difference is
unresolved (𝐷= −0.34 percentage points, 95% CI [-1.24, +0.57]).
At 𝑇= 32, trimming resolves as a cost (𝐷= −0.77 points, CI
[-1.40, -0.14]). Because per-round noise scales with √𝑇to preserve
privacy, private model accuracy does not improve with longer
horizons.


---

## Page 25

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

E.7
Study C12: Noise-Matched Test of the Dip

Question: Is the pronounced accuracy dip at 𝑁= 160, 𝜖= 1 in the
price map an artifact of cohort size 𝑁= 160 or a threshold effect of
Gaussian noise scale? Design: We pre-registered a noise-matched
test at 𝑁= 320, 𝜖= 0.5 (matching the aggregate noise standard
deviation to the 𝑁= 160, 𝜖= 1 setting; one configuration, forty
seeds). Results: The registered outcome is 𝐷= −2.69 percentage
points (95% CI [-3.72, -1.65]). The registered decision rule compared
this against the noise-level dip prediction (-3.05) and the smooth
trend prediction (-1.53). Because the confidence interval contains
-3.05 and lies strictly below -1.53, the registered verdict supports
noise level, not cohort size 𝑁, as the explanation. The secondary
prediction that trimmed runs fail more often than mean runs under
attack was in the expected direction (7 vs 4 runs below 60%), but
was not statistically significant (𝑝= 0.25).

E.8
Study C13: Per-Rule Hyperparameter
Tuning

Question: Does evaluating clipped mean and trimmed mean at
common, untuned hyperparameters (𝐶= 0.4, 𝜂= 0.5) disadvantage the trimmed mean due to its 1.67× higher sensitivity? Design:
Phase A tuned clipping bound 𝐶∈{1/10, 2/10, 4/10, 8/10} and
client learning rate 𝜂∈{1/8, 0.5, 2} independently for each private rule on held-out validation data across twenty seeds at three
settings (𝑁= 80, 𝜖= 1; 𝑁= 160, 𝜖= 1; 𝑁= 320, 𝜖= 4).
Phase B evaluated the selected configurations on forty fresh seeds
on the untouched test set. Results: The registered headline decision rule evaluated whether the 𝜖= 1 conclusion survives when
each rule uses its validation-selected parameters: it survives. At
𝑁= 80, 𝜖= 1, 𝐷tuned = −2.04 percentage points (95% CI [-
2.92, -1.17], Holm 𝑝= 6.09 × 10−5), resolving as a cost. At 𝑁=
160, 𝜖= 1, 𝐷tuned = −1.84 percentage points (CI [-2.54, -1.13],
Holm 𝑝= 1.51 × 10−5), also resolving as a cost. At 𝑁= 320,
𝜖= 4, trimming still pays: 𝐷tuned = +0.71 percentage points (CI
[+0.22, +1.20], Holm 𝑝= 0.0054). Failed Prediction: We predicted
that tuning would help the trimmed mean more than the mean
(𝐷tuned > 𝐷default at 𝑁= 80 and 𝑁= 160 for 𝜖= 1) because
its larger noise would favour smaller 𝐶. This prediction failed: at
𝑁= 80, the tuning effect was -0.64 percentage points (95% CI [-
1.67, +0.39]), while at 𝑁= 160 it was unresolved (+1.00 points,
CI [-0.22, +2.23]), as both rules selected edge hyperparameters on
validation (𝐶= 0.8, 𝜂= 0.125). Limitations of Tuning: Every
attacked selection sat on the grid corner (𝐶= 0.8, 𝜂= 0.125), so
the optimum may lie outside the grid. The privacy cost of model
selection remains unaccounted. At 𝑁= 320, 𝜖= 4, the validationselected point performed worse on test than the default setting
(-2.37 and -2.65 points on 𝑄10 and 𝑄11). A shift between validation
and test is one possible explanation.

E.9
Study C14: Extended Tuning Grid

Question: In Study C13, both private rules under attack selected the corner of the tuning grid (𝐶= 0.8, 𝜂= 0.125) at
𝑁= 80, 𝜖= 1. Does coordinate trimming fail to provide a benefit
only because the optimum was truncated by the grid boundary?
Design: Phase A evaluated an extended hyperparameter grid covering 𝐶∈{0.8, 1.6, 3.2} × 𝜂∈{0.03125, 0.0625, 0.125} (nine points)

)

on held-out validation data over twenty seeds at 𝑁= 80, 𝜖= 1,
with C13’s selection (𝐶= 0.8, 𝜂= 0.125) as the pre-registered
anchor. Both rules selected the anchor under attack (and clean)
with bootstrap stability 1.000, so Phase B evaluated this single
point on forty fresh seeds on the untouched test set. Results:
The pre-registered headline decision rule confirmed that the
𝜖= 1 conclusion survives the extended grid: trimming resolves
as a cost with calibrated Gaussian noise, with paired difference
𝐷tuned = −2.37 percentage points (95% CI [-3.05, -1.68]). Because
both selections are the anchor, this is also the anchor’s fresh-seed
estimate; it is consistent with C13’s estimate at the same point
(𝐷tuned = −2.04 points, CI [-2.92, -1.17]). Predictions: Both preregistered predictions held: neither rule selected 𝐶= 3.2 (both
selected 𝐶= 0.8), and 𝐷tuned did not resolve as paying. Descriptive Observations: Under the registered boundary definition, the
anchor is an edge point of the extended grid. Descriptively, grid
points with equal 𝐶/𝜂ratio agree to within approximately 0.1 percentage points, indicating that validation accuracy traces a single
curve in 𝐶/𝜂that falls monotonically as 𝐶/𝜂increases above 6.4;
and across Studies C13 and C14 (evaluated on independent seeds),
the chosen point is bracketed on both sides.

E.10
Study C15: Unclipped Baseline Attacks
and the Role of Clipping

Question: Does coordinate-wise trimming succeed in the traditional unclipped, non-private setting against standard attacks, and
does differential privacy’s clipping requirement alone neutralize
those attacks? Design: We pre-registered a two-arm study at 𝑁=
80 (1,920 total runs across forty seeds): Arm U (unclipped, no DP,
𝐶= ∞, 𝜖= ∞) and Arm D (𝐶= 0.4, 𝜖= 1). Three attacks
were evaluated in each arm: IPM ×4, IPM ×10, and sign-flip ×10.
The primary metric in Arm U is unclipped trimming benefit 𝐵𝑈=
𝑄att
01 −𝑄att
00 ; in Arm D, paired difference 𝐷= 𝑄att
11 −𝑄att
10 . Results:
In Arm U (unclipped, non-private), trimming provides a decisive
benefit: attacks drive the plain mean to chance (𝑄att
00 = 51.15%,
50.00%, and 50.00%) while the trimmed mean preserves accuracy
(𝑄att
01 = 73.68%, 74.57%, and 74.34%), yielding 𝐵𝑈= +22.53 percentage points (IPM ×4, 95% CI [+20.68, +24.38]), 𝐵𝑈= +24.57
points (IPM ×10, CI [+23.34, +25.80]), and 𝐵𝑈= +24.34 points
(sign-flip ×10, CI [+23.53, +25.14]). All three resolve as trimming
helps under Holm adjustment. Under clip 𝐶= 0.4 and 𝜖= 1
(Arm D), the same attacks move the non-private plain mean by
< 1 point and trimming resolves as a cost across all three attacks:
𝐷= −1.55 points (IPM ×4, CI [-2.26, -0.85]), 𝐷= −1.55 points
(IPM ×10, CI [-2.26, -0.85]), and 𝐷= −2.40 points (sign-flip ×10, CI
[-3.29, -1.52]). Note that under 𝐶= 0.4, IPM ×4 and IPM ×10 clip to
the identical vector. Predictions: The registered predictions held:
trimming provides a large, resolved benefit against unclipped attacks (𝐵𝑈> 0), and clipping blunts large-norm attacks so that
trimming resolves as a cost under DP. Limitations: Evaluated at
𝑁= 80 with non-adaptive attack vectors; does not evaluate adaptive attacks constrained to the clipping sphere.


---

## Page 26

Proceedings on Privacy Enhancing Technologies YYYY(X)
Anon.

E.11
Study C16: Adaptive Clip-Respecting
Attack (Pilot)

Question: When an attacker crafts poisoning updates via projected gradient descent (PGD) constrained to the clipping sphere
(‖𝑣‖2 ≤𝐶), does trimming overcome the privacy noise penalty
with calibrated Gaussian noise? Design: We evaluated an adaptive PGD attack generating clip-respecting adversarial updates at
𝑁= 80 across three configurations (960 total runs across forty
seeds): 20% attackers at 𝜖= 1, 30% attackers at 𝜖= 1, and 20%
attackers at 𝜖= 4. Results: Across forty seeds, all three configurations remain unresolved after Holm adjustment: 𝐷= −2.01
percentage points (20%, 𝜖= 1, 95% CI [-3.97, -0.05], nominal
cost), 𝐷= +2.90 points (30%, 𝜖= 1, CI [+0.47, +5.33], nominal
gain), and 𝐷= +3.48 points (20%, 𝜖= 4, CI [+0.48, +6.47], nominal gain). Predictions: Registered directional predictions were
unresolved under the forty-seed pilot sample size. Limitations:
Forty seeds provided insufficient statistical power to resolve the
adaptive attack’s effect sizes, prompting pre-registered replication
Study C17.

E.12
Study C17: Adaptive Clip-Respecting
Attack Replication (Eighty Seeds)

Question: With doubled sample size (80 fresh seeds), does coordinate trimming resolve a benefit against the clip-respecting adaptive PGD attack? Design: Pre-registered replication of Study C16
with eighty fresh seeds across the same three configurations (1,920
total runs; family size 𝑚= 3). Results: At weaker privacy (𝜖=
4, 20% attackers), trimming resolves as paying after Holm adjustment: 𝐷= +6.21 percentage points (95% CI [+4.54, +7.88], Holm
𝑝= 3.98 × 10−10). At target 𝜖= 1, however, trimming remains
unresolved: 𝐷= +0.04 points at 20% attackers (CI [-1.50, +1.58],
Holm 𝑝= 0.9561) and 𝐷= +1.45 points at 30% attackers (CI
[+0.10, +2.79], Holm 𝑝= 0.0702). In the descriptive pooled sample
of 120 seeds (C16 and C17 combined), the 20% 𝜖= 1 estimate is
−0.64 points (CI [-1.86, +0.57]). Predictions: The registered prediction that 𝜖= 4 resolves as paying held; the prediction that 𝜖= 1 at
20% does not pay held. Limitations: Evaluated at fixed cohort size
𝑁= 80; scaling across larger cohorts was evaluated in Study C18.

E.13
Study C18: Adaptive Attack at Large
Cohorts

Question: Does cohort scaling enable trimming to pay against
the adaptive clip-respecting PGD attack at target 𝜖= 1, and does
the net benefit scale positively with cohort size 𝑁? Design: Preregistered scaling across 𝑁∈{160, 320, 640} with 20% adaptive
attackers at 𝜖= 1 (1,920 total runs across eighty seeds; family size
𝑚= 3). Registered decision rule: if any configuration resolves as
paying after Holm adjustment, the project statement ”at 𝜖= 1
no registered test resolves a gain” is withdrawn and replaced. Results: Trimming resolves as paying at 𝑁= 160 and 𝑁= 320:
𝐷= +2.93 percentage points at 𝑁= 160 (95% CI [+1.11, +4.75],
Holm 𝑝= 0.0019) and 𝐷= +2.38 points at 𝑁= 320 (CI [+1.23,
+3.53], Holm 𝑝= 2.79 × 10−4). At 𝑁= 640, trimming resolves as
a cost: 𝐷= −1.26 points (CI [-1.88, -0.64], Holm 𝑝= 2.79 × 10−4).
Cell means show that these gains occur between heavily damaged

models: at 𝑁= 160, attacked mean accuracy is 𝑄att
10 = 59.64% vs
trimmed 𝑄att
11 = 62.57% (clean accuracies 77.76% vs 74.79%); at 𝑁=
320, 𝑄att
10 = 54.42% vs 𝑄att
11 = 56.80% (clean 78.62% vs 77.48%); at
𝑁= 640, 𝑄att
10 = 56.58% vs 𝑄att
11 = 55.32% (clean 78.15% vs 77.79%).
Failed Prediction: We registered the prediction that the trend in
𝐷with cohort doubling would be positive (𝑏1 > 0). This prediction
failed: the estimated OLS slope is 𝑏1 = −2.10 percentage points per
doubling of 𝑁(95% CI [-3.05, -1.14], 𝑝= 2.41 × 10−5), confirming
a negative trend. Registered Decision: The registered condition
was met, triggering withdrawal and replacement of the unqualified
𝜖= 1 claim. Limitations: Gains are small (+2.38 to +2.93 points)
and confined to intermediate cohort sizes (𝑁∈{160, 320}) where
models remain heavily damaged (54.42% to 62.57% accuracy) relative to clean performance (∼77.76%).

E.14
Study C19: Standard Literature Attacks at
Large Cohorts

Question: Do any of the five standard literature attacks (IPM,
sign-flip, ALIE, Min-Max, Fang) allow trimming to resolve a gain
at 𝜖= 1 when cohorts scale to 𝑁∈{160, 320, 640}? Design:
Pre-registered 5 × 3 factorial design crossing five attacks with
𝑁∈{160, 320, 640} at 𝜖= 1 (4,800 total runs across forty seeds;
family size 𝑚= 15). Results: Across all fifteen configurations,
zero resolve as paying after Holm adjustment: eleven resolve as
costs and four remain unresolved. Every point estimate is negative: for IPM, 𝐷= −0.66, −0.49, and −0.51 points (all unresolved);
for sign-flip, 𝐷= −2.36, −1.17, and −0.81 points (𝑁= 160 and
𝑁= 640 cost; 𝑁= 320 unresolved, Holm 𝑝= 0.0951); for
ALIE, 𝐷= −2.28, −0.83, and −0.65 points (all costs); for Min-
Max, 𝐷= −3.17, −1.44, and -0.66 points (all costs); and for Fang,
𝐷= −4.23, −3.53, and −2.15 points (all costs). Predictions: The
primary registered prediction that none pays held (0 of 15 paying).
The secondary prediction that the IPM trend slope would be positive failed (𝑏1 = +0.07 points per doubling, 95% CI [-0.59, +0.74],
verdict unresolved). Limitations: Heuristic attacks are blunted
by the server clipping bound; the results confirm that coordinate
trimming provides no net benefit against standard attacks across
all tested cohort sizes at 𝜖= 1.

E.15
Study C21: Trim-Aware Poisoning Attack

We evaluated whether trimming’s defensive gains with calibrated
Gaussian noise survive an attack explicitly optimized against the
trimmed mean. Across three primary tested settings (𝑁= 80 and
𝜖= 4, 𝑁= 320 and 𝜖= 1, and 𝑁= 80 and 𝜖= 1 with twenty percent compromised clients), coordinate trimming resolves as a cost
with calibrated Gaussian noise after Holm adjustment across the
three tests. At 𝑁= 80 and 𝜖= 4, the paired accuracy difference
is 𝐷= −1.71 percentage points (95% nominal CI [-2.44, -0.98]). At
𝑁= 320 and 𝜖= 1, 𝐷= −7.82 points (nominal CI [-9.28, -6.35]).
At 𝑁= 80 and 𝜖= 1, 𝐷= −6.51 points (nominal CI [-7.50, -5.52]).
In a paired non-private comparison at 𝑁= 80 and 𝜖= 4, the
accuracy difference between the trim-aware attack and standard
PGD on the trimmed mean was Δ𝑄att
01 = +4.60 points (nominal
CI [+3.40, +5.81]). The registered prediction that the trim-aware attack would leave lower attacked accuracy than PGD failed, as PGD
resulted in lower attacked accuracy on the trimmed mean. This


---

## Page 27

Accounted Central Differential Privacy
for the Coordinate-Wise Trimmed Mean
Proceedings on Privacy Enhancing Technologies YYYY(X

comparison between attacks is distinct from the computed negative defensive difference 𝐷= −1.71 points with calibrated Gaussian noise. In these tested settings, trimming’s defensive gains with
calibrated Gaussian noise do not survive this trim-aware attack instance. These findings are scoped to the tested settings and do not
imply universal conclusions across all attack formulations.

E.16
What Remains Untested

Several empirical and theoretical boundaries remain open for future work:

(1) Hyperparameter Space Beyond the Grid: While
Study C14 extended the grid and confirmed the anchor
selection, the chosen point remains on the grid edge under
the registered boundary definition; exploring further dimensions (local epochs, server optimizer) requires newly
registered searches.
(2) Privacy Accounting for Model Selection: The privacy
cost of evaluating validation splits across candidate hyperparameters was not deducted from the privacy budget.
(3) Deep Architectures and End-to-End Training: Evaluations used linear heads on frozen ResNet-18 representations, while end-to-end deep feature learning under
DP and poisoning remains unassessed. Planned evaluations on FEMNIST (Studies C20F and C23) were paused
after smoke baseline checks failed the preregistered cleanaccuracy smoke gate, leaving cross-task replication for
future study with no conclusion on FEMNIST.
(4) Adaptive and Multi-Round Attacks: Adaptive cliprespecting attacks were evaluated in Studies C16–C18
and a trim-aware attack in Study C21, but white-box attacks with full knowledge of server noise realisations or
dynamic multi-round coordination remain open.
(5) Cohorts Beyond 𝑁= 640 and Large-Scale Subsampling: The full-participation trimmed-mean evaluation
stops at 𝑁= 640. C22 tests two Poisson sampling rates at
a single population size (Section 5.8). Future comparators
include ByzULDP momentum, smaller trim fractions 𝛽,
and fixed-size subsampling without replacement.
(6) Secure Aggregation: Per-coordinate order statistics cannot be recovered from an ordinary secure sum, requiring a
different protocol for coordinate-wise trimming under secure aggregation.

)
