# BrainSniffer — Visão Geral

**Título do artigo (TCC):** BrainSniffer: uma CNN compacta e causal para estimar a referência BIS a partir de EEG frontal

Fonte do artigo: `docs/artigo/tcc_brainsniffer.tex` (formato SBC) + `docs/artigo/referencias.bib` + PDF em `docs/artigo/tcc_brainsniffer.pdf`; build com `scripts/build_tcc_article.sh` (ver `docs/artigo/README.md`).

## O que estamos fazendo

Protótipo de engenharia reproduzível que estima, a partir de EEG frontal, um **rótulo de referência BIS** (Índice Bispectral, saída de monitor, 0–100). Não mede consciência, não recomenda dose, não aciona alarme/conduta, não é dispositivo médico.

Pergunta de pesquisa: quanto uma CNN compacta aproxima o rótulo BIS em casos não usados no ajuste, comparada a um baseline espectral, e como isso muda entre fontes (Figshare → VitalDB)?

## Como funciona

1. **Entrada:** janela de 5 s a 128 Hz = 640 amostras, 1 canal frontal, passo 5 s offline. Alvo = BIS do início da janela (`offset` padrão 0 s, quantizado a 5 s no Figshare e 1 s no VitalDB normalizado).
2. **Pré-processamento causal:** banda 0,5–45 Hz (4ª ordem), notch 50 Hz (Q=30), clip ±100 µV, escala 50 µV, saída limitada a [-5,5]. Estado preservado por caso/chunk. Offline existe imputação linear de não-finitos (documentada como limitação); no replay/stream, não-finitos são rejeitados.
3. **Gates de qualidade:** heurística própria (EEG finito ≥90%, lacuna ≤2 s, qualidade global ≥0,35, BIS válido ≥80%, qualidade/janela ≥0,20, desvio-padrão AC ≥0,5 µV, DP BIS ≥2,0, BIS=0 bruto ≤10% e aceito ≤3%, fração aceita ≥80%). Caso Figshare 24 em quarentena por escala incompatível; 20 VitalDB de desenvolvimento em quarentena por lacunas, sinal plano ou BIS=0 anômalo.
4. **Modelos:**
   - Ativo (Modelo A): `Conv1DDepthEstimator` treinado só no Figshare (23 casos elegíveis, split 13/5/5, semente 42).
   - Misto (Modelo B): mesmo código, treinado em 60 grupos limpos (18 Figshare + 42 VitalDB limpos, split 36/12/12; ajuste em 14 Figshare + 22 VitalDB = 73.733 janelas).
   - Baseline: potência absoluta/relativa delta/teta/alfa/beta/gama + SEF90 + entropia espectral + RMS + line length → Random Forest (`n_estimators=100, max_depth=12, min_samples_leaf=2`) ajustado nas mesmas 15.894 janelas de treino do ativo.
5. **Arquitetura CNN (`Conv1DDepthEstimator`):** `Conv1d` channels 1-32-64-128-128, `kernel_size` 7,7,5,5, `padding` 3,3,2,2, `stride` 1, `BatchNorm1d` + GELU por bloco, `MaxPool1d(2)` nos 3 primeiros blocos, `AdaptiveAvgPool1d(1)`, `Linear` 128-64-1 + GELU + Dropout 0.20, saída `100 * sigmoid`. Treino: 10 epochs, `batch_size` 128, `learning_rate` 1e-3, `weight_decay` 1e-4. Código em `src/brainsniffer/nets/cnn.py`.
6. **Avaliação:** split por grupo (Figshare = caso, VitalDB = `subject_id`), métricas pooled por janela (MAE/RMSE/viés/Pearson/$P_K$ + acurácia/macro-F1 em 4 faixas), bootstrap por caso (B=1000, seed 42), sensibilidade a offset (-20…+20 s, sem retreino) e EWMA causal pós-hoc. Resultados são retrospectivos/exploratórios.
7. **Replay:** percorre gravação existente (buffer 5 s, falha fechado em amostras não finitas, emite e registra latência/qualidade). Sem EEG físico neste TCC.

Resultados atuais (5 casos / 5.523 janelas Figshare; 15 participantes / 29.199 janelas VitalDB travada limpa): Figshare CNN ativa MAE 7,03 / r 0,784 ($P_K$ 0,773) vs. Random Forest 8,86 / 0,667 ($P_K$ 0,722); CNN mista 6,88 / 0,839 ($P_K$ 0,775). VitalDB limpo: CNN ativa 7,64 / 0,560 ($P_K$ 0,597), Random Forest 10,29 / 0,314 ($P_K$ 0,529, indistinguível do acaso) e CNN mista 6,24 / 0,696 ($P_K$ 0,689; 5,62 com EWMA span 5; melhora 12/15 casos). Perda de associação e ordenação dos modelos só-Figshare na troca de fonte é o resultado negativo central.

## Datasets e créditos (conferido na web em 14/09/2026)

| Dado | Licença / termos | O que fazer |
|---|---|---|
| Figshare `EEG and BIS raw data` (Ma, 2017, DOI `10.6084/m9.figshare.5589841.v1`, v1, 24 `.mat`) | CC BY 4.0 | Citar Ma 2017 + DOI + indicar alterações (quarentena caso 24). Download via API oficial com MD5. Sem redistribuir `.mat`. |
| VitalDB Open Dataset (Lee et al. 2022 Sci Data + `vitaldb.net/dataset` + `clinical_data.csv` PhysioNet v1.0.0) | `vitaldb.net`: CC BY-NC-SA 4.0 + Data Use Agreement + citação obrigatória a Lee et al. 2022. Espelho PhysioNet tem `LICENSE.txt` CC BY 4.0 — vale o regime mais restritivo do provedor p/ tracks via API | Uso não-comercial, seletivo (`BIS/EEG1_WAV`, `BIS/BIS`), sem redistribuir corpus. Guardar só `.npz` normalizado + métricas. Agrupar por `subject_id`. Para o modelo misto, participantes de teste da mesma fonte medem adaptação dentro da fonte, não validação externa independente. |
| DOSE-I (Zenodo `10.5281/zenodo.18483292`, 171 gravações) | CC BY 4.0 + `Data_Use_Agreement.txt` | Citado, **não usado** no treino (alvo MOAA/S ≠ BIS). Não converter rótulo. |
| Código BrainSniffer | CC BY-NC-SA 4.0 (`LICENSE`, `CITATION.cff`) | Sem uso comercial; derivados sob a mesma licença. Não relicencia dados de terceiros. |

Detalhes: seção `Disponibilidade de dados e código` + `Ética` no `.tex`. Antes de submeter: reconfirmar versão/termos e definir com a instituição se uso secundário precisa de parecer/dispensa (não presumir dispensa por ser público).

## Tecnologias

- **Linguagem/ambiente:** Python 3.12 (`.python-version`), `uv` + `uv.lock`, Hatchling, `pyproject.toml`.
- **ML/sinal:** PyTorch ≥2.4 (CNN + `sigmoid`), scikit-learn ≥1.5 (Random Forest), SciPy ≥1.14 (filtros `sosfilt`, resampler), NumPy ≥2.1, pandas ≥2.2, h5py ≥3.10 (MAT v7.3).
- **Qualidade:** pytest ≥8.3 (`tests/`), ruff (lint, line-length 100), GitHub Actions CI.
- **Docs/artigo:** LaTeX template SBC (`docs/artigo/latex/`, `docs/artigo/tcc_brainsniffer.tex`, `docs/artigo/referencias.bib`, `scripts/build_tcc_article.sh`), `docs/artigo/generate_figures.py` + matplotlib (figuras `pipeline.pdf`, `bis_trajectory.pdf`, `comparison.pdf`, `eeg_windows.pdf`, `corpus_panels.pdf`, `training_panels.pdf`, entre outras).

## Estrutura do repositório

```
brainsniffer/
├── OVERVIEW.md               ← este arquivo (mapa das pastas)
├── README.md                 ← manual operacional completo
├── CITATION.cff / LICENSE   ← citação software / CC BY-NC-SA 4.0
├── pyproject.toml / uv.lock / .python-version
├── src/brainsniffer/         ← código do produto (pacote Python `brainsniffer`)
│   ├── cli.py / config.py
│   ├── data/                 ← figshare.py, vitaldb.py, mat_reader.py, preprocess.py, corpus.py, split.py
│   ├── nets/                 ← cnn.py (código das arquiteturas: Conv1DDepthEstimator + RobustConv1DDepthEstimator)
│   └── pipeline/             ← training.py, metrics.py, baseline.py, realtime.py, streaming.py, stream_audit.py, benchmark.py, intake.py, planning.py
├── docs/
│   ├── README.md             ← índice da documentação
│   └── artigo/               ← TCC: tcc_brainsniffer.tex/.pdf, referencias.bib, latex/, figures/, generate_figures.py
├── models/                   ← artefatos treinados: .pt (pesos, fora do Git) + .json (ficha/hash, versionada); ativo (brainsniffer_cnn) e misto (brainsniffer_corpus_fixed)
├── reports/                  ← evidência congelada do artigo: corpus_manifest.json, *_holdout*.json, *_external*.json, pk_*.json, offset_sensitivity.json
├── data/                     ← dados locais baixados (raw/, vitaldb/, vitaldb_train/, vitaldb_train_v2/, vitaldb_external_v2/); não redistribuir, fora do Git
├── tests/                    ← 17 arquivos de teste do pipeline; rodam no CI junto com o ruff
├── scripts/                  ← build_tcc_article.sh (build do PDF) + reanálises one-off do TCC (ewma, reviewer_reanalysis, coorte VitalDB v2, latência, qualidade, replay)
├── examples/                 ← fichas de manifesto de sinal para bancada/stream (template + sintéticos; não são código de exemplo)
```

> **Dois "models" não são a mesma coisa:** `models/` na raiz guarda os **artefatos treinados**; o **código** das arquiteturas fica em `src/brainsniffer/nets/`. `reports/` e os `models/*.json` são evidência histórica: não apagar nem sobrescrever.

## Rodar rápido

Tudo pela CLI (`uv run brainsniffer --help` lista os subcomandos):

```bash
uv sync --locked --extra dev
uv run --locked --extra dev pytest -q
uv run brainsniffer download-data            # Figshare → data/raw/
uv run brainsniffer download-vitaldb --case 1 --out data/vitaldb
uv run brainsniffer build-corpus --out reports/corpus_manifest.json
uv run brainsniffer evaluate --checkpoint models/brainsniffer_cnn.pt --report reports/figshare_holdout_evaluation.json --bootstrap-samples 1000 --bootstrap-seed 42
```
