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
