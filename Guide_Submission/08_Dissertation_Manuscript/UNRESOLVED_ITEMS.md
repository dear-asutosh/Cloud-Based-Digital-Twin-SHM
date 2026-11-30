# Unresolved Items Checklist (Action Required Before Final PDF Submission)

This checklist tracks all formatting, academic, bibliographic, and approval items that must be resolved by the author (**Asutosh Sahoo**) and Project Guide (**Dr. Subasish Mohapatra**) before generating a final submission-ready PDF.

---

## 1. University Formatting Template & Rules (Missing)
- [ ] **Provide OUTR MCA Dissertation Template / Formatting Guidelines:** No university-prescribed `.docx`, `.tex`, or formatting specification was found in the repository. Required details:
  - Page size, margins, font family/size, line spacing, and header/footer rules.
  - Prescribed Title Page, Certificate, and Declaration layouts.
  - Citation and bibliography style (e.g., IEEE vs. APA).
  - Figure/table caption placement and numbering conventions.

## 2. Project Guide & Institutional Approvals
- [ ] **Abstract Revision Sign-Off (`PROPOSED_ABSTRACT_CORRECTIONS.md`):** Obtain formal approval from **Dr. Subasish Mohapatra** to update [`01_Project_Overview/Abstract.pdf`](../01_Project_Overview/Abstract.pdf) regarding the exclusion of **K-Nearest Neighbors (KNN)** (excluded due to $O(N \cdot D)$ inference latency). Until signed off, the original approved abstract is preserved verbatim.
- [ ] **Class-Weighting Asymmetry Sign-Off (`MODEL_COMPARISON_METHODOLOGY_NOTES.md`):** Confirm guide acceptance of the documented class-weighting asymmetry (`XGBoost` unweighted vs. balanced `Random Forest` and `SVM-RBF`).
- [ ] **Front-Matter Signatures & Dates:** Populate submission month/year, candidate signature/date, Project Guide signature/date, Head of Department name/signature/date, and External Examiner details on the Certificate and Declaration pages.
- [ ] **Acknowledgement Text:** Author to write and approve personal acknowledgements.

## 3. Incomplete References & Citation Verification
The following existing citations in [`02_Literature_Review/Literature_Review.md`](../02_Literature_Review/Literature_Review.md) and [`02_Literature_Review/References.md`](../02_Literature_Review/References.md) have incomplete fields or minor discrepancies between documents:
- [ ] **Svendsen et al. (2022):** Verify first author initials (`M. N.` in `Literature_Review.md` vs. `B. T.` in `References.md`), exact journal name, volume, issue, and page numbers (`DOI: 10.1007/s13349-021-00530-8`).
- [ ] **Giglioni et al. (2022):** Supply full author list, publication venue (journal/conference), volume, and page numbers.
- [ ] **Eltouny et al. (2023):** Supply full author list and confirm volume/issue/article numbers (`Sensors`, `DOI: 10.3390/s23063290`).
- [ ] **Abdrabo (2024):** Verify author initial (`M.` vs. `F.`) and supply volume/issue/article numbers (`Sensors`, `DOI: 10.3390/s24237866`).
- [ ] **Impraimakis & Palkanoglou (2025):** Verify second author initial (`E.` vs. `A.`) and supply volume/issue/page numbers (`Structural and Multidisciplinary Optimization`, `DOI: 10.1007/s00158-025-04162-0`).
- [ ] **Sinden & Jiménez-Rios (2026):** Verify first author initial (`R.` vs. `K.`) and formal publication venue/DOI if published.
- [ ] **Optional Foundational Citations:** If desired for Chapter 2/4, supply verified bibliographic entries for Breiman (2001, Random Forest), Chen & Guestrin (2016, XGBoost), Cortes & Vapnik (1995, SVM), and Farrar & Worden (2012, SHM).

## 4. Digital Twin UI Screenshots
- [ ] **Capture Live Dashboard Screenshots:** No browser screenshots of the running React dashboard (`http://127.0.0.1:5173`) exist in `Guide_Submission/`. Capture screenshots for Appendix E (main waveform & prediction view, healthy vs. damaged playback, Benchmark Modal).

