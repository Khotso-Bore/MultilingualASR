# JATIT Journal Submission - Tshivenda ASR + Misinformation

Companion paper to the COS700 research report (`notes/conclusions.md` and
the rest of `notes/`), condensed for submission to the Journal of
Theoretical and Applied Information Technology (JATIT). Source lives
outside this repo, at
`COS700_Research_Report_Template/journal_submission/build_paper.js`
(a Node script using the `docx` package to generate the `.docx`/`.pdf`
directly, not a LaTeX document like the report).

PDFs: `notes/COS700_Research_Report.pdf` (the actual submitted report,
signed 2026-11-04) and `notes/JATIT_Journal_Paper.pdf` (the actual
submitted journal paper, Paper ID 67999).

## Status

- Submitted 2026-11-20. Paper ID **67999**, under blind review as of
  2026-12-07.
- Evaluation quoted at 15-40 working days.
- Still owed: the signed agreement form
  (`www.jatit.org/agreement_form.docx`, emailed to `mailjatit@gmail.com`).
- Open access fee on acceptance: $650 + VAT.

## What this paper is

Same project as the report (Tshivenda ASR, nine architectures, six
collapses, data augmentation trade-offs, two-stage LoRA, synthetic
misinformation proxy, error-propagation study, end-to-end pipeline run),
condensed to JATIT's two-column journal format and page budget rather
than the report's full depth. Title: "Tshivenda Automatic Speech
Recognition and Its Impact on Downstream Misinformation Classification."

## How it diverged from the report, and why

Two separate revision passes landed on top of the report's own content,
neither of which touched the report itself:

1. **General supervisor review, carried over in condensed form.**
   Abstract rewrite with real numbers, narrowed RQ4, bounded "first"
   claims, expanded methodology detail (training-config table, NCHLT
   speaker/hours detail), rewritten architecture-collapse section with
   two tested-and-disproved hypotheses, corrected Table 2, added
   qualitative-error table, strengthened result caveats throughout,
   rewritten conclusion, reference corrections.
2. **Supervisor's inline PDF annotations on the journal draft itself**
   (68 raw annotation objects extracted via `pdfplumber`, reduced to 19
   actionable comments): hours added throughout, population-figure
   citation, MphayaNER sentence split, Swahili/diacritic tokenizer
   explanation, "38 training runs" clarified, Swivuriso gloss, "complicate
   vs compare" clarified, "wholesale" to "fully", reference-data caveat
   strengthened, distortion-pattern framing tied to the accuracy figures,
   standardised-benchmark future-work direction added.

## The citation that needed fixing twice

An added population claim ("roughly 1.3 million people in Limpopo",
Stats SA) turned out to be wrong on two counts: it conflated a Census
2011 *national* figure with a Census 2022 *Limpopo-specific* claim.
Verified against the real government document (catalogue P0301.4) and
corrected to the actual figure: roughly 1.1 million, 17.4% of Limpopo's
population.

The report (`report.tex`) still has the original, uncited "1.3 million"
claim as submitted on 2026-11-04 - caught after submission, left
uncorrected there since the report was already final and signed. Only
the journal carries the corrected figure. If this report is ever
resubmitted or revised, carry the fix across.

## Keywords

Automatic Speech Recognition, Tshivenda, Low-Resource Languages,
Misinformation Detection, Error Propagation - a deliberate subset of the
report's 10 keywords (JATIT caps at 5), swapped to lead with Error
Propagation over Low-Rank Adaptation since the title's actual claim is
about the ASR-to-downstream-task connection, not the LoRA comparison.

## Format compliance checked against JATIT's own materials

Checked the generated `.docx`/`.pdf` against JATIT's actual
`ManuscriptTemplate.docx`/`.pdf` and the live author-guidelines pages
(not just assumed compliance):

- Letter page size, 1.3/0.6/1.25in margins, Times New Roman 10pt,
  two-column body with single-column title/author/abstract/keywords -
  all correct.
- Abstract 265-270 words (cap 300), 5 keywords correctly formatted,
  14 pages (journal-format range is 10-45, can relax to 50).
- Heading format "1. INTRODUCTION" / "1.1 Subsection" confirmed against
  the template's own rendered example page (an earlier read of an
  ambiguous line in the docx text had incorrectly suggested "1.0, 2.0" -
  corrected after the actual template PDF settled it).
- Found and fixed: no page-number footer existed anywhere in the
  generated document. Added one (`Footer` + `PageNumber.CURRENT` in
  `build_paper.js`), verified rendering on page 1 and the last page.
- Column width left at ~2.9in rather than forced to the template's
  literal 2.8in figure - the template's own numbers don't reconcile
  (2.8in x 2 + 0.2in gutter = 5.8in, but the stated 1.25in margins on
  8.5in paper leave 6.0in of content width), and forcing 2.8in would
  leave unexplained dead space on the page. Treated as the template's
  own rounding, not a real deviation worth "fixing" into a worse one.

## Watch for

- **Self-similarity risk**: JATIT requires under 25% similarity index.
  This paper reuses substantial phrasing from the already-submitted
  COS700 report, which may end up in UP's repository. Not checked
  against an actual similarity tool, just flagged as a real risk given
  the overlap.
- Supervisor has not yet reviewed this specific revised version; the
  fixes above were self-verified against her written feedback and the
  PDF annotations, not re-confirmed by her directly.
