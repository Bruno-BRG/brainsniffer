# Documentação — índice

Entrada: [`../OVERVIEW.md`](../OVERVIEW.md) (visão geral) e [`../README.md`](../README.md) (manual operacional).

## Artigo (`artigo/`)

- `artigo/README.md` — como construir o artigo: receita de build (Tectonic), gates e render de páginas.
- `artigo/tcc_brainsniffer.tex` + `artigo/referencias.bib` → `artigo/tcc_brainsniffer.pdf` (fonte e PDF do TCC, formato SBC). Build: `scripts/build_tcc_article.sh`.
- `artigo/BrainSniffer - TCC.pptx` + `artigo/roteiro_apresentacao.md` — apresentação da defesa (17 slides principais + 5 anexos) e roteiro sincronizado.
- `artigo/figures/` — figuras do artigo em PDF vetorial + PNG + `README.md` (proveniência).
- `artigo/generate_figures.py` — regenera as figuras a partir de `reports/` e `models/` (padrão sem inferência/download).
- `artigo/latex/` — `sbc-template.sty`, `sbc.bst` e `caption2.sty`.
