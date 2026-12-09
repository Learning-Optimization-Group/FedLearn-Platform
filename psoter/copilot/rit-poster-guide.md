---
name: rit-mscs-poster
description: Plan, draft, build and self-review an RIT MS Computer Science capstone (CSCI-788) research poster using patterns from past Best Poster winners. Use when the user asks to make, outline, critique or improve a capstone, thesis or research poster.
---

# RIT MSCS Capstone Poster

This skill turns a capstone project into a poster that judges can grasp from across the room and still question for three minutes. The rules come from a five-reviewer analysis of four past RIT CS "Best Poster" winners. Those reviewers scored narrative, design, figures, rigor and engagement. The details are in `references/winning-posters-analysis.md`.

**What the panel found:** the winners scored only 72–77% overall, and each won on a different strength. The bar is *solid on every axis and outstanding on one or two*. Most of the points they lost came from fixable mistakes:
- no headline number
- claims that go beyond the charts
- buried negative results
- equation/legend mismatches
- tiny chart text
- captions that label instead of claim

Avoid those and the poster beats the past winners.

## Workflow

Work through these steps in order. Don't open the template until step 4, or the layout will push out thin content.

### 1. Intake
Ask only for what is missing. Get:
- the project title, the advisor, and the advisor's email
- the report, paper or slides, if they exist (read them)
- results data or chart images
- the required poster size and deadline. Past syllabi asked for an **A1 PDF (A4 aspect ratio, not US Letter)** due around Week 15 through MyCourses; past winners were 36×24 in or A0. Tell the user to confirm with their current instructor. Missing the session fails the course.
- the authoring tool they prefer: LaTeX (the template is included), PowerPoint, or Figma/Canva

### 2. Story spine (write this before any layout)
Draft these six lines and get the user to agree to them. Every section of the poster expands one of them.
1. **Failure:** what concretely breaks today, in plain words ("the robot gets stuck in doorways").
2. **Gap:** why existing work [cite] doesn't fix it.
3. **Idea:** your change, as a difference from a baseline ("add a force perpendicular to repulsion").
4. **Evidence:** setup, with n and at least 3 conditions, plus the baseline.
5. **Headline result:** one sentence with a number ("cuts collisions from 1.2 to 0.4 per run").
6. **Surprise / limitation:** one honest puzzle or failure cause, which gives judges a conversation starter.

If line 5 has no number, or the data doesn't support it, stop and fix the claim before designing anything. If the main hypothesis failed, make that the finding ("smaller clusters cut overlap 75%, but accuracy fell 3 pp: here's why"). Never bury it. Every one of the five reviewers caught a buried negative result on a past winner.

### 3. Draft content (word budget about 500–650 words in total)
| Section (column) | Content | Words |
|---|---|---|
| Title block | Plain-language hook, then a colon, then the method name. ≤ 10 words. Every adjective must be measured on the poster. | — |
| Headline banner | Spine line 5, as large text under the title | ≤ 20 |
| Problem (left) | Spine lines 1–2, plus a relatable scenario or photo of the real setup with A/B/C callouts | 60–90 |
| Research Question (left) | **Problem / Gap / Objective** labels, one line each | 30–45 |
| Background (left) | The prior method you build on, plus "We extend [1] by…" | 40–60 |
| Approach (center, widest) | Baseline-vs-ours diagram, plus at most one key equation with the new term color-coded | 50–80 |
| Evaluation Setup (center) | Data or environments with sizes, hardware, every parameter, n trials, metrics with units, statistical test | 40–70 |
| Results (center) | 2–4 grouped-bar or line charts, each with a caption that states a claim | 40–80 |
| Conclusions (right) | Answer the research question yes/no/partly; a number in every bullet | 50–80 |
| Limitations & Future Work (right) | A named cause of failure and the concrete next step | 30–50 |
| Learn More (right) | Labeled QR code to the demo, repo or report, plus emails | 10 |
| References (right or footer) | ≥ 3 entries in one consistent format | — |

Writing rules:
- Bullets go at most 2 levels deep.
- Every sentence earns its space. Delete any sentence a judge can't act on.
- Keep jargon to the Approach block. Use plain words everywhere else.
- Write "pp" for percentage-point differences. Name a test before you say "significant".

### 4. Figures (aim for 45–55% of the poster area)
- **Draw the aha picture first.** Show the baseline and your method side by side, using the same diagram plus your change. This is the most important graphic on the poster.
- **Use one color per method everywhere.** Make the baseline a neutral grey and your method RIT orange (#F76902). If there are extra variants, add one or two more colors, and use the same mapping in charts, arrows and equation terms.
- **Plot the baseline in the same panel** as your method, on shared axes.
- **Label every y-axis with quantity and unit.** Start bar charts at 0. Use a log scale only when the data spans orders of magnitude, and say so on the axis.
- **Add error bars or confidence intervals and state n** in the caption or the setup block.
- **Write captions as claims:** "Ours cuts collisions 67% in narrow passages", not "Average collisions".
- **Turn your key table row into a chart,** or at least bold it and repeat its number in a caption.
- **Clean up images:** crop browser chrome from screenshots, give heatmaps a numeric colorbar, and give photos A/B/C callouts.
- **Check every legend formula against the text equation** (one winner had 1 − e in the text and 1 + e in the plot). Check that subgroup counts sum to N.
- **Export charts as vector PDF/SVG,** or as PNG at ≥ 300 dpi at printed size.
- If the `dataviz` skill is available, use it for chart styling.

### 5. Layout & build
Use 3 columns in a **1 : 2 : 1** ratio: Problem | Approach + Evidence | Takeaways. Read order is top to bottom, then left to right. Columns end at the same height.

**Type sizes** (scale linearly with poster width; never go below the floor):
| Element | A1 / 36×24 in | A0 / 48×36 in |
|---|---|---|
| Title | 72–90 pt bold sans | 96–120 pt |
| Headline banner | 40–48 pt bold | 54–64 pt |
| Section headers | 36–44 pt | 48–60 pt |
| Body | 24–28 pt | 30–36 pt |
| **Floor** (axes, captions, references) | **18 pt** | **24 pt** |

Branding and style:
- Use a white background, black or dark-grey text, and **RIT orange #F76902 as the only accent** (headers, captions, the headline banner).
- Put the RIT tiger or wordmark top-left and CS@RIT / Golisano top-right, using official files from the RIT brand portal. Don't recolor them.
- Use one sans font family, left-aligned (never justified). Use one heading style: either bold orange headers with no boxes, or bars, but not both.
- Keep margins ≥ 1 in (25 mm), gutters ≥ 1 in, and space above every header.

To build:
- **LaTeX:** copy `assets/poster-template.tex`, which is a tikzposter on A1 landscape and already implements the layout, palette, headline banner, claim captions and QR block. Replace each `\figbox{...}` with `\includegraphics[width=\linewidth]{...}`. Compile with `pdflatex`.
- **PowerPoint / Figma / Canva:** set the slide or page to the exact print size, then reproduce the same grid and sizes from the table above.
- Render a PNG preview after each build, look at it, and fix any overflow or uneven columns before going on.

### 6. Self-review (required before printing)
Score the rendered poster with `references/judging-rubric.md`: 5 lenses × 7 criteria. The target is **≥ 145/175 with no lens below 26**; past winners scored 126–134.
- If subagents are available and the user wants a panel, spawn five reviewers, one lens each. Give each the PNG and the extracted text. Ask for scores, evidence and the top 3 fixes.
- Merge their reports and fix every issue that 2 or more lenses raise.
- Then go through the pre-print checklist at the bottom of the rubric. Any "no" blocks printing.

Also run these tests:
- **3-second:** can someone name the topic from a thumbnail?
- **30-second:** is the headline number readable at thumbnail size?
- **Proof print:** print a letter or A4 copy and read it at arm's length. Anything you can't read will be unreadable on the wall.

### 7. Pitch (pair the poster with a 2-minute talk; point at it as you go)
- **0:00–0:15, hook:** point at the scenario or photo. "Imagine…"
- **0:15–0:35, problem:** left column. What breaks today, with one example.
- **0:35–1:05, idea:** walk through the baseline-vs-ours diagram. Name at most one formula.
- **1:05–1:35, evidence:** the headline number, one chart, and n or the dataset.
- **1:35–1:50, surprise:** the limitation or puzzle.
- **1:50–2:00, close:** why it matters, then "Scan the QR for the demo. What would you want to see next?"

Prepare answers in advance for the questions the judges will ask: what the baseline is, how many trials you ran, why the method failed where it did, what you would do with three more months, and what your own contribution is versus the prior work.

## Files
- `references/winning-posters-analysis.md`: per-poster scores from the five-lens panel, unanimous patterns, flaws to avoid, and what RIT publishes officially.
- `references/judging-rubric.md`: the 35-criterion self-review rubric and the pre-print checklist.
- `assets/poster-template.tex`: the A1 tikzposter template implementing this layout (switch sizes in the header comments).


---

# Five-reviewer self-review rubric

Score a draft poster with this rubric before printing. Each lens has 7 criteria scored 1–5, for 35 points per lens and 175 in total.
- Past RIT CS "Best Poster" winners scored **126–134 / 175**.
- Aim for **≥ 145**, with **no lens below 26**.

To run it as a panel: give each lens to a separate reviewer (or a separate agent) along with a rendered PNG of the poster and its extracted text. Ask for scores, evidence, and the top 3 fixes. Merge the results, then fix anything that 2 or more lenses flag.

---

## Lens 1: Research narrative & content
| # | Criterion | 5 looks like |
|---|---|---|
| 1 | Problem framing | A concrete failure in the first 2 sentences (a doorway, Alice/Bob) |
| 2 | Research question | One explicit line, e.g. "Problem / Gap / Objective" |
| 3 | Logical flow | Problem → approach → evidence → conclusion, with standard headings |
| 4 | Claims supported | No sentence claims more than a chart shows; mixed results stated plainly |
| 5 | Quantified takeaways | A number in every conclusion bullet |
| 6 | Limitations & future work | A named cause of failure and a concrete next step |
| 7 | Title & word economy | Title ≤ 10 words, says what and how; total ≤ ~650 words |

## Lens 2: Visual design & layout
| # | Criterion | 5 looks like |
|---|---|---|
| 1 | Grid & alignment | 3 columns (1:2:1), columns end at the same height, consistent gutters |
| 2 | Hierarchy | Title > headline result > headers > body, each step obvious |
| 3 | Distance legibility | Title readable at 10 ft, body at 4–6 ft, nothing below the size floor |
| 4 | Graphic content | 45–55% of the area is figures |
| 5 | Whitespace | No wall of text, no bullets deeper than 2 levels, gutters ≥ 1 in |
| 6 | Brand cohesion | RIT orange #F76902 as the only accent, official logos, one font family |
| 7 | Consistency | One heading style, one caption style, left-aligned (not justified) text |

## Lens 3: Figures & data visualization
| # | Criterion | 5 looks like |
|---|---|---|
| 1 | One-picture idea | A before/after or scenario diagram explains the contribution with no text |
| 2 | Color consistency | Each method has one color across every chart, arrow and equation term |
| 3 | Axes & legends | Every y-axis has quantity + unit; bar charts start at 0; log scale only when justified |
| 4 | Captions as claims | "Ours cuts collisions 67% in narrow passages", not "Average collisions" |
| 5 | Baseline comparison | Baseline and proposed method in the same panel on shared axes |
| 6 | Readability | Axis and legend text ≥ the size floor; labels sit directly under the bar groups |
| 7 | Figures carry the story | A judge reading only the figures and captions gets the result |

## Lens 4: Technical rigor (MS level)
| # | Criterion | 5 looks like |
|---|---|---|
| 1 | Contribution vs prior work | "We extend [1] by…", with prior work cited |
| 2 | Reproducibility | Dataset name and size, hardware models, every hyperparameter, n trials |
| 3 | Quantitative baseline | Every results figure includes the baseline |
| 4 | Breadth | ≥ 3 conditions (environments, datasets, platforms or user groups) |
| 5 | Correctness | Equations match legends; subgroup n's sum to N; units are right |
| 6 | Statistics | Error bars or CIs, a named test for any "significant", pp vs % stated correctly |
| 7 | Title claims measured | Every adjective in the title ("secure", "autonomous") has evidence on the poster |

## Lens 5: Audience engagement
| # | Criterion | 5 looks like |
|---|---|---|
| 1 | 3-second test | A non-CS judge can name the topic from 10 ft |
| 2 | 30-second test | The headline result, with a number, is readable without approaching |
| 3 | 3-minute depth | Enough setup and subgroup results to sustain a conversation |
| 4 | Human hook | A relatable scenario or real photo with A/B/C callouts |
| 5 | Jargon control | Equations confined to the method area; plain words everywhere else |
| 6 | Conversation starters | 1–2 surprising findings or honest puzzles |
| 7 | Follow-up path | Labeled QR code (≥ 2 in / 5 cm) plus student and advisor emails |

---

## Pre-print checklist (any "no" blocks printing)
- [ ] Title, your @rit.edu email, advisor name and email, RIT + CS@RIT/Golisano logos (official files)
- [ ] Headline result sentence with a number, in large type, near the top
- [ ] Problem, research question and stated contribution
- [ ] Mechanism diagram (baseline vs. yours)
- [ ] Setup: data, n, hardware, parameters, number of trials
- [ ] Results vs. baseline with units, error bars and claim captions
- [ ] Conclusions with numbers, answering the research question
- [ ] Limitations & future work
- [ ] ≥ 3 references in one consistent format
- [ ] Labeled QR code to demo, code or report
- [ ] Every equation checked against every legend; subgroup counts sum to N
- [ ] Spell-checked; at least one other person proofread it
- [ ] Page size matches the instructor's spec (A1 in past syllabi — confirm); exported as PDF with embedded fonts
- [ ] Printed a letter- or A4-size proof and read it at arm's length (this simulates the poster at ~6 ft)


---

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
