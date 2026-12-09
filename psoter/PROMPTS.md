# Poster Prompts & Attachment Guide

- **For Microsoft Copilot (3-file limit):** attach all 3 files inside `psoter/copilot/` (`paper-full-text.md`, `visuals-reference.png`, `rit-poster-guide.md`).
- **For the local LLM:** point it to `psoter/` (includes all macros, poster scripts, logos, rubric, and reference deck).

---

## 1. Local LLM Goal Prompt

```text
Goal: Build a brand-new, story-driven PowerPoint poster (.pptx + exported PDF/PNG) from scratch for my RIT MSCS Capstone (CSCI-788), modeled on the clean whitespace and storytelling of psoter/presentation.pptx while enforcing every rule in psoter/SKILL.md and scoring >= 145/175 (no lens below 26) on psoter/judging-rubric.md.

Inputs & Verified Data Sources (all in psoter/):
- Layout & storytelling reference: psoter/presentation.pptx
- Existing verified data loaders & figures: psoter/build_capstone_poster.py, psoter/poster_panels.py, psoter/main.tex, and psoter/macros*.tex (for runtime execution, reference research/poster/ and research/results/ directly)
- Official logos: psoter/RIT_rgb_hor_k.png (top-left) and psoter/CS_Logo_BW_300dpi.jpg (optional top-right; do not recolor)
- Rules & rubric: psoter/SKILL.md, psoter/winning-posters-analysis.md, psoter/judging-rubric.md

Locked Design Decisions:
1. Format & Canvas: 36" x 24" landscape PowerPoint file generated via python-pptx (e.g., research/poster/capstone_poster_v2.pptx) so every text box, shape, and chart can be edited in PowerPoint/Copilot, plus PDF/PNG renders for visual inspection.
2. Identity & Header:
   - Title (72–90 pt bold sans): "The Cost of Trimming in Differentially Private Federated Learning"
   - Author & Advisor: "Anurag (al5150@rit.edu) · MS Computer Science · Advisor: Dr. Haibo Yang (hbycis@rit.edu) · Rochester Institute of Technology"
   - QR target: https://anurag2796.github.io/ (>= 2" x 2" with clear label)
3. Story First (Mirror presentation.pptx simplicity, 500–650 words total):
   - Left column (1x width):
     * "Research question" (Problem / Gap / Objective in plain English, zero jargon)
     * "Why DP trimming has a hidden cost" — simple visual "aha" diagram + 3 short bullets (<= 2 lines each) + Setup summary (Kermany X-rays + CIFAR-10, N=80–640, 20% attackers, C=0.4, eps=1–8)
     * "Key takeaways" — 3 numbered orange circles (1, 2, 3) with one number in each
   - Center column (2x width — 90% research, 10% platform):
     * Step 1: "Baseline vs. Robust Private Aggregation" — side-by-side pipeline showing Plain Mean (noise 2C/N, grey) vs. Trimmed Mean (drop k+k, noise 2C/(N-2k) = 1.67x, RIT orange #F76902) + 1 compact strip for the FedLearn platform pipeline (Sensitivity Registry -> Claim Checker -> Release Ledger)
     * Step 2: Chart 1 — "Noise scaling with population" (2C/(N-2k) vs 2C/N, 300-dpi PNG, >=18 pt axes)
     * Step 3: Chart 2 — "Where accuracy goes (N=80, eps=1, IPM)" (clean slope chart showing 4.74 pp clean cost vs 3.72 pp attack gain -> -1.02 pp net)
   - Right column (1x width):
     * Hero Headline Metric (64–72 pt RIT orange callout, like "+0.363" in presentation.pptx) with a 1-line plain-English subhead explaining when trimming loses vs. pays
     * Chart 3 — "Privacy-population crossover (eps vs N)" (C4 price map showing larger cohorts N>=320, eps>=4 needed for trimming to pay)
     * "Conclusions & Limitations" — 3 crisp bullets with numbers + honest random-participation / adaptive-attack caveat
     * "Learn More & References" — QR code + >= 3 consistent references (>= 18 pt)
4. Cut from capstone_poster.png (for whitespace):
   - Drop the FedML code block box and the C15/C17/C18 dot-plot panel.
   - Keep only the 3 high-impact charts above at 300+ DPI with >= 18 pt chart text and claim-style captions.
5. Strict Quality & Defect Rules:
   - White background, dark grey/black text (#2B2B2B), RIT Orange (#F76902) as the sole accent (matching grey=baseline, #F76902=trimmed mean everywhere).
   - Minimum font sizes: Title 72–84 pt, Headers 34–40 pt, Body 24–26 pt, Floor (captions/axes/references) >= 18 pt everywhere.
   - Zero text overflow, zero overlapping boxes (check all bounding boxes programmatically + visually via rendered PNG).
   - Every number must come strictly from macros/JSON in build_capstone_poster.py or main.tex; verify with a provenance check.

Execution Loop:
1. Extract exact verified numbers from build_capstone_poster.py / macros*.tex and draft the 500–650 word copy + 6-line story spine first.
2. Export the 3 high-DPI (300+ DPI) charts with large (>=18 pt at print size) labels and consistent grey vs #F76902 palette.
3. Build the editable 36" x 24" .pptx using python-pptx, render to PNG, visually inspect the full image for overflow/spacing/legibility, and score against judging-rubric.md.
4. Iterate until score >= 145/175 (no lens < 26) and every pre-print check passes.
```

---

## 2. Microsoft Copilot Goal Prompt (3 Files — Simple Language, One-Shot Final Poster)

```text
Create my complete, final 36" x 24" landscape PowerPoint (.pptx) capstone poster for RIT MS in Computer Science (CSCI-788) in ONE shot. Do NOT stop to ask questions or wait for confirmation—pick the single clearest story yourself and deliver the finished poster completely.

I attached 3 files:
1. paper-full-text.md — all 27 pages of my paper in plain text (with ## Page N markers).
2. visuals-reference.png — layout/storytelling model (presentation.pptx at top) plus my 6 paper figures (Fig 1–Fig 6).
3. rit-poster-guide.md — RIT CSCI-788 rules, winning patterns, and 35-criterion rubric (target >= 145/175, no lens < 26).

Language & Storytelling Rules (CRITICAL):
- Use SIMPLE, PLAIN ENGLISH everywhere—write so a general CS judge who knows nothing about differential privacy or Byzantine robustness grasps the whole poster in 30 seconds (like presentation.pptx).
- Confine math/jargon to one tiny formula in the method box; use everyday words everywhere else (e.g., "hospitals", "fake updates", "extra privacy noise", "accuracy drop").
- Pick the single strongest, easiest-to-understand story from paper-full-text.md and Fig 1–6, and commit to it completely.
- Include one big hero number in the top-right (64–72 pt RIT Orange), one simple "aha" baseline-vs-ours diagram, 2–3 figures from Fig 1–6 with claim-style captions, and an honest limitation/takeaway.

Design & Accuracy Rules:
- Layout model: Match presentation.pptx's calm 3-column (1:2:1) flow, numbered steps (1, 2, 3), and generous whitespace—but FIX its bugs (no overflowing boxes, no overlapping elements, no < 18 pt text, no raw results table, and include RIT logos + QR code).
- Format & Style: 36" x 24" landscape, white background, dark charcoal text, RIT Orange (#F76902) as sole accent (grey = plain mean baseline, orange = trimmed mean), 500–650 words total, 45–55% visuals.
- Font sizes: Title 72–90 pt (<= 10 words), Headers 34–40 pt, Body 24–26 pt, Captions/Axes/References >= 18 pt.
- Identity: Author "Anurag (al5150@rit.edu) · MS Computer Science · Advisor: Dr. Haibo Yang (hbycis@rit.edu) · Rochester Institute of Technology", QR URL "https://anurag2796.github.io/". Scope: ~90% research findings + ~10% FedLearn safety checks (sensitivity registry, claim checker, release ledger).
- Ground truth: Use ONLY verified numbers from paper-full-text.md and Fig 1–6 in visuals-reference.png. Cite the exact Page/Section/Table/Figure in a compact verification list at the end so I can audit every number.

Deliver the COMPLETE final product in this single response:
1. Final Poster Copy (Title, Headline Banner, Left/Center/Right columns, simple captions, 3 numbered takeaways, honest limitation, QR label, >= 3 references — 500–650 words total, plain English).
2. Exact 36" x 24" PowerPoint Slide Layout (exact x, y, width, height in inches for every box with 1" margins and >= 0.75" gutters, zero overlaps, exact font sizes >= 18 pt) AND the downloadable .pptx file if PowerPoint generation is available in your session.
3. Exact Number Provenance List (every number used -> exact Page/Table/Figure in paper-full-text.md).
4. Rubric Self-Score across all 5 lenses of rit-poster-guide.md (plus any fixes already applied to clear >= 145/175).
```
