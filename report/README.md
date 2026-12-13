# Technical report (draft)

`main.tex` + `figs/`: a short arXiv-style report on the Go1 teacher→student project.
All numbers come from the run logs (`runs/*/log.jsonl`, `runs/supervisor.out`) and the eval/render scripts.

## Your steps
1. **Read it and change anything that doesn't sound like you.** You'll be asked about every line in interviews.
2. **Compile:** upload `main.tex` + `figs/` to Overleaf (free) → it builds the PDF. (No LaTeX is installed on this Mac.)
3. **Two TODOs** (red in the PDF): final student numbers (after training finishes) and the GitHub link (once the code repo is public).
4. **Make the code public first**, so the report can link to it.
5. **arXiv:** first-time submitters usually need an **endorsement** for categories like `cs.RO` / `cs.LG`.
   Ask a professor at KIIT who has published on arXiv to endorse you. Without one, publish the PDF on your
   GitHub, Hugging Face and LinkedIn; it still counts on a resume.

## Regenerating figures
Figures were made from the logs with matplotlib (system `python3`), and `figs/terrains.png` from
`results/demo.gif` (`scripts/render_demo.py`).
