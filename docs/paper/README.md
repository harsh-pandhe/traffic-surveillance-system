# IEEE Research Papers

Two standalone 7-page IEEE two-column papers are maintained in `docs/paper/`:

1. **`paper1_proposed_system.pdf`** ([`paper1_proposed_system.tex`](paper1_proposed_system.tex)) — Problem statement, 15-paper literature survey with parameter comparison table, proposed 4-stage architecture, TikZ flowcharts/DFD/UML diagrams, mathematical formulations, and existing vs. proposed algorithm comparison.
2. **`paper2_results_conclusion.pdf`** ([`paper2_results_conclusion.tex`](paper2_results_conclusion.tex)) — Experimental setup, scene classification & enhancement results, leakage-free wheel-count benchmark, 7-class helmet AP@50, 22,480-crop occlusion ablation, INT8 ONNX compression, 30-second CPU runtime speedup, literature comparison, error analysis, and conclusion.

## Rebuilding

```bash
cd docs/paper
pdflatex -interaction=nonstopmode paper1_proposed_system.tex
pdflatex -interaction=nonstopmode paper1_proposed_system.tex
pdflatex -interaction=nonstopmode paper2_results_conclusion.tex
pdflatex -interaction=nonstopmode paper2_results_conclusion.tex
```

All reported numbers are sourced directly from `results/phase1..4/*.json` and measured CPU video benchmarks.
