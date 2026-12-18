# Reference verification log (18 Dec 2026)

Each entry of `references.bib` was checked against the source below. "Crossref" means the
record returned by `api.crossref.org/works/<DOI>`; "arXiv" means the abstract page.

| Key | Checked against | Status |
|---|---|---|
| deCastro2002clonalg | Crossref 10.1109/TEVC.2002.1011539 | verified |
| deCastroTimmis2002book | Springer book page (ISBN 978-1-85233-594-6) | verified (no DOI on page) |
| deCastroTimmis2002optainet | Crossref 10.1109/CEC.2002.1007011 | verified |
| Burnet1959 | Wellcome Collection catalogue | verified (co-published by Vanderbilt University Press) |
| Garrett2005 | Crossref 10.1162/1063656054088512 | verified |
| Timmis2008theory | Crossref 10.1016/j.tcs.2008.02.011 | verified |
| Brown2020 | NeurIPS proceedings page | verified |
| Lehman2024elm | Crossref 10.1007/978-981-99-3814-8_11 | verified (online 2023, print 2024) |
| Meyerson2024lmx | Crossref 10.1145/3694791; arXiv 2302.12170 | verified |
| Liu2024lmea | Crossref 10.1109/CEC60901.2024.10611913; arXiv 2310.19046 | verified |
| Yang2024opro | ICLR 2024 proceedings page; arXiv 2309.03409 | verified |
| Lange2024les | Crossref 10.1145/3638530.3654238 | verified |
| RomeraParedes2024funsearch | Crossref 10.1038/s41586-023-06924-6 | verified (online Dec 2023, issue Jan 2024) |
| Liu2024eoh | PMLR v235 page (pp. 32201-32223) | verified |
| Ye2024reevo | ML Anthology record, DOI 10.52202/079017-1381 | verified; page numbers not found, left out |
| vanStein2025llamea | Crossref 10.1109/TEVC.2024.3497793 | verified |
| Novikov2025alphaevolve | arXiv 2506.13131 | verified (preprint) |
| Wu2025survey | Crossref 10.1109/TEVC.2024.3506731 | verified |
| Liu2026survey | Crossref 10.1145/3787585 | verified |
| Leng2025imag | arXiv 2512.03356 | verified (preprint) |
| Fang2026immunovlm | arXiv 2605.30745 | verified (preprint) |
| Hansen2021coco | Crossref 10.1080/10556788.2020.1808977 | verified (online 2020, issue 2021) |
| Hansen2009bbobfun | HAL inria-00362633 listing (title, authors) | **partly verified**: HAL blocked the page; report number RR-6829 not re-checked |
| Deb1995sbx | Complex Systems abstract page (vol. 9, no. 2) | **partly verified**: pages 115-148 and year 1995 from secondary sources |
| Castineiras2012weibull | Crossref 10.1007/978-3-642-33558-7_17 | verified; LNCS volume 7514 not shown by Crossref, please check |
| Derrac2011 | Crossref 10.1016/j.swevo.2011.02.002 | verified |
| Wilcoxon1945 | Crossref 10.2307/3001968 | verified (Crossref shows first page only; 80-83) |
| Friedman1937 | Crossref 10.1080/01621459.1937.10503522 | verified |
| Holm1979 | DOI 10.2307/4615733 (JSTOR) via secondary listings | **partly verified**: Crossref lookup failed; vol. 6(2), pp. 65-70 from secondary sources |

## Claims to check

* "To our knowledge, no prior work places an LLM inside the affinity maturation loop of an
  immune algorithm" (Introduction). Based on a literature survey done in this project in
  December 2026; please re-check Google Scholar before submission.
* The BBOB functions are re-implemented with f* = 0 and NumPy-seeded rotations; the
  formulas were checked against the BBOB function definitions page
  (numbbo.github.io/temp-doc-bbob/bbob/def.html). They are not the official COCO instances.
* The LMEA adaptation to real vectors and to programs is ours; the original paper addressed
  the TSP.
