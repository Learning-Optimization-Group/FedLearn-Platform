# Why these posters won: consensus of a 5-reviewer panel

Four past RIT CS "Best Poster" winners were each scored by five specialist reviewers on seven criteria (1–5, so 35 points per reviewer):

| Poster | Topic | Narrative | Design | Figures | Rigor | Engagement | **Total /175** |
|---|---|---|---|---|---|---|---|
| Bentancur, *Modified APF Obstacle Avoidance* | Robotics | 27 | 27 | 25 | 27 | 21 | **127** |
| Bhatia, *WhereNext: Human Mobility Modeling* | Clustering / ML | 29 | 24 | 25 | 23 | 25 | **126** |
| Bennett, *Looking At Faces* | Eye tracking / HCI | 24 | 34 | ~23 | 21 | 32 | **134** |
| Valliappan, *Secure Distance via Homomorphic Encryption* | Crypto / privacy | 27 | 27 | 25 | 27 | 25 | **131** |

**The headline finding:** none of the winners is excellent everywhere. They score 72–77% overall, and each one wins on a different axis:
- Gaze is the most readable and engaging poster, and the weakest on rigor.
- APF has the strongest baseline comparison, and the weakest hook.
- HE has the best technical depth and the most relatable scenario.
- WhereNext has the clearest research question.

The bar is **"solid on every axis, outstanding on one or two."** That is beatable if you avoid the flaws listed below.

## Unanimous patterns (all 5 reviewers flagged these)

1. **A concrete failure in the first two sentences.** Examples: a robot "stuck at local minima… tight spaces such as doors"; Bob wants to know if Alice is nearby without revealing his location; overlapping clusters misclassify points. The judge knows what is broken before seeing any method.
2. **An explicit before/after against a baseline.**
   - Traditional APF vs. 3 modified variants
   - Naive vs. Adaptive K-means vs. DBSCAN
   - Euclidean vs. geohashing, timed on 3 hardware platforms

   Gaze, the only poster without a system baseline, scored lowest on rigor.
3. **One "aha" mechanism picture that comes before the data.** Examples: force-vector diagrams with the new purple F_perp arrow; the Bob/Alice/cloud protocol sketch; the DBSCAN flowchart; the labeled A/B/C experiment photo. A judge understands the contribution without reading.
4. **A predictable 3-column flow: problem → method → results/conclusion.** The widest column (usually the center one, 1:2:1) holds the contribution. Headings are standard (Introduction/Motivation, Approach, Results, Conclusion, Future Work, References).
5. **Real-world evaluation with concrete numbers.** Examples: 316 taxis × ~69k points; 28 participants; 4 physical environments; Raspberry Pi / Odroid / EC2. Judges reward work that touched reality.
6. **Consistent color encoding.** Each method or condition keeps one color across every chart, diagram arrow and equation term. Once a judge decodes the legend, they don't decode it again.

## Majority patterns (3–4 reviewers)

- Results appear as **small multiples of grouped bar charts** (one metric per panel), not a dense table.
- **Equations are treated as figures.** New terms are color-coded to match the diagram, and each equation carries a label.
- **A Future Work section names a specific cause of failure.** APF wrote "localization problems… accounted for numerous failures."
- **RIT branding sits in a stable header.** The tiger is top-left, CS@RIT is top-right, and the student email and advisor name are in the title block.

## Flaws the winners got away with (you should not)

| Flaw | Where it appeared | Reviewers who caught it |
|---|---|---|
| No single big headline result; judges must dig for the takeaway | 3 of 4 posters (APF, WhereNext, HE) | Design, Engagement, Narrative |
| Conclusions without numbers ("fewer collisions", "slightly quicker") | APF, HE | Narrative, Engagement |
| Claims beyond the evidence ("without compromising any other environments", "drastically reduces time", "significant" with no test) | APF, Gaze | Narrative, Rigor |
| A negative result buried or explained away (DBSCAN lowered accuracy) | WhereNext | All five |
| Equation and legend disagree (1 − e vs 1 + e) | APF | Figures, Rigor |
| Subgroup n's don't sum to N (28 vs 26/24) | Gaze | Rigor |
| No error bars, trial counts, units or y-axis titles; axes truncated at 70% | APF, WhereNext | Figures, Rigor |
| Captions name the chart instead of stating a claim | All four | Figures |
| Chart and reference text too small to read at 4–6 ft (~14–20 pt) | APF, HE, Gaze | Design, Figures, Engagement |
| Dense math placed in the prime center spot | HE, APF | Engagement |
| Justified text, mixed fonts, a wall of 4-level bullets | HE, WhereNext | Design |
| No QR code or link to a demo, code or paper (only WhereNext had a QR code, unlabeled) | 3 of 4 posters | Design, Engagement |
| The title promises something never measured ("Perspective Invariant", "Autonomous") | Gaze | Narrative, Rigor |
| Typos ("significant roll") | Gaze | Narrative, Rigor |

## What RIT says officially

There is no public rubric. From the public CSCI-788 / MS Project pages:
- The poster session is worth about 15% of the grade and is judged by CS faculty at the session.
- One syllabus asks for an **A1 PDF (A4 aspect ratio, not US Letter)**, submitted around Week 15 through MyCourses and printed by the instructor.
- **Missing the session fails the course.**

The winners themselves came in several sizes: three are 36×24 in and one is A0. **Confirm the size and deadline with the current instructor.**

Sources: https://www.cs.rit.edu/~jmg/msproject/intro.html · https://cs.rit.edu/~rlaz/MSC_Fall2017/syllabus.html · https://www.rit.edu/brandportal/colors
