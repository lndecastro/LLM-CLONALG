# Placeholders in main.tex

Everything in red in the PDF still needs input. Search `main.tex` for `\result`, `\todo`,
and `\pending`.

| Where | What is needed | Source |
|---|---|---|
| Title block | affiliation, e-mail, IEEE membership grade | Leo |
| Abstract | main quantitative finding | notebook, paper profile |
| Sec. IV-C | exact model name and version | notebook settings |
| Sec. IV-F | actual queries, tokens, and USD | notebook cell 7 |
| Sec. V-A | description of Tables continuous_d5, continuous_d10, friedman | notebook cell 8 |
| Sec. V-B | compliance rate and budget figure | Table llm_usage, figures/budget_law.pdf |
| Sec. V-C | ablation result | tables |
| Sec. V-D | bin packing results and best heuristic listing | Table binpacking, figures/best_heuristic.py |
| Sec. V-E | usage comments | Table llm_usage |
| Sec. VI-A | confirm the "can only hurt through proposal quality" argument | LLM-CLONALG vs CLONALG |
| Sec. VII | main findings with numbers | all of the above |
| Declaration | adapt to the current IEEE policy on AI-generated content | IEEE author center |
| Acknowledgment | funding | Leo |
| Tables (`\pending`) | filled automatically by notebook cell 9 | notebook |
| Figures (red boxes) | written automatically by notebook cell 9 | notebook |

Only the venue was chosen here: IEEE Transactions on Evolutionary Computation (IEEEtran
journal class). Check the current TEVC page limit and submission guidelines before submitting.
