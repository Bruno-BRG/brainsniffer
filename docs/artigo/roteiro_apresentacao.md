# Roteiro da defesa — BrainSniffer

**Meta de ensaio: 18:00 · teto: 20:00.** São 17 slides de apresentação, contando capa e agradecimento; cinco anexos ficam depois do encerramento. Os tempos abaixo são orçamentos com pausas e transições, não tempo medido. Use as notas como guia, não como texto para ler.

| Slide | Ponto principal | Tempo | Acumulado |
|---|---|---:|---:|
| 1 | Capa | 0:20 | 0:20 |
| 2 | Identificação e orientação | 0:20 | 0:40 |
| 3 | Problema: estimar um rótulo e evitar vazamento | 1:00 | 1:40 |
| 4 | Perguntas e métricas | 0:55 | 2:35 |
| 5 | Objetivos e evidências | 0:45 | 3:20 |
| 6 | O que o BIS mede — e o que não mede | 0:55 | 4:15 |
| 7 | Fontes, partição e coorte travada | 1:20 | 5:35 |
| 8 | Pipeline e alinhamento temporal | 1:25 | 7:00 |
| 9 | CNN e dois checkpoints | 1:05 | 8:05 |
| 10 | Figshare: CNN vs. Random Forest espectral | 1:35 | 9:40 |
| 11 | VitalDB limpo: perda de transporte entre fontes | 1:15 | 10:55 |
| 12 | Gates anti-BIS=0 e coorte travada limpa | 1:30 | 12:25 |
| 13 | Qualidade e paridade do replay causal | 1:25 | 13:50 |
| 14 | EWMA e comparação com a literatura | 1:35 | 15:25 |
| 15 | MVP e custo em CPU | 1:15 | 16:40 |
| 16 | Conclusão e limites | 1:10 | 17:50 |
| 17 | Agradecimento | 0:10 | 18:00 |

## Guia de fala

**1–3 · Abertura.** Sou Bruno Rocha Guimarães, do curso de Ciência da Computação da Unijorge, com orientação de Igor Gonzales Pimenta. O BrainSniffer estima o rótulo de referência BIS a partir de EEG frontal. O problema metodológico: janelas da mesma cirurgia se parecem; se elas cruzarem treino e teste, a avaliação pode parecer melhor do que realmente é.

**4–6 · Perguntas e escopo.** Quanto erro a CNN tem em casos não vistos frente a um baseline Random Forest? Em que faixa ela fica frente à literatura? O resultado se mantém em outra fonte? MAE mede erro em pontos BIS; Pₖ mede ordenação, não concordância. BIS é referência do monitor, não medida direta de consciência. Dez pontos são uma régua descritiva inspirada em estudos de comparação de montagens, não um limite de aceitação clínica.

**7 · Dados.** Figshare: grupo por gravação, sem identificador de participante (23 elegíveis, caso 24 em quarentena por escala). VitalDB: grupo por participante (`subject_id`). Os dois benchmarks congelados são os 5 casos Figshare e os 15 participantes novos e limpos da coorte VitalDB travada (29.199 janelas), mantidos totalmente fora do ajuste do modelo misto.

**8–9 · Método.** A entrada é uma janela de cinco segundos (640 amostras a 128 Hz), com filtro causal e rejeição de sinal plano (< 0,5 µV AC). Se a janela começa em t, o alvo é o BIS de t, mas a saída só existe em t+5 s. A CNN ativa e o Random Forest (100 árvores, 14 atributos Welch) veem apenas os 13 casos de treino Figshare; a CNN mista parte de 60 grupos limpos (18 Figshare + 42 VitalDB, split 36/12/12).

**10 · Random Forest espectral (Figshare).** Nsugbe e Connelly (2022) motivaram o uso de atributos espectrais no mesmo corpus, usando LDA. O nosso controle é um Random Forest contínuo próprio com 14 atributos na mesma partição da CNN ativa: MAE 8,86 no Random Forest contra 7,03 na CNN (Δ −1,84, IC 95% −2,37 a −0,66) e Pₖ 0,722 contra 0,773 (Δ +0,051). A leitura é exploratória (5 casos, 5.523 janelas), justificando o aprendizado temporal sobre as bandas espectrais.

**11–12 · Transporte e gates anti-BIS=0.** Na coorte VitalDB travada limpa (15 participantes, 29.199 janelas), ambos os modelos treinados só no Figshare perdem desempenho: o Random Forest vai a MAE 10,29 e Pₖ 0,529 (IC inclui acaso 0,5), e a CNN ativa vai a MAE 7,64 e Pₖ 0,597. A CNN mista (que viu 42 participantes VitalDB limpos) reduz o MAE para 6,24 (5,62 no EWMA span 5; Pₖ 0,689), melhorando 12 de 15 casos (p_Wilcoxon = 0,0015). Os gates endurecidos descartaram 114/140 candidatos no lote 2 e 10/17 no lote 1 (entre eles casos com 100% de BIS=0 e ruído de eletrodo desconectado), impedindo atalhos espúrios.

**13 · Replay fail-closed.** No Figshare, as predições em replay coincidem numericamente com o offline (diferença máxima 1,5×10⁻⁵ em 5.523 janelas). Nos 15 casos limpos do VitalDB, o replay fail-closed cobre 99,95% das janelas (29.185 / 29.199) com MAE idêntico ao offline (7,64 no ativo e 6,24 no misto) e diferenças locais (máx. 5,4 e 2,3 pontos) apenas ao reiniciar o filtro após lacunas curtas (< 2 s).

**14 · Literatura.** No Figshare, Sukriti et al. (2026) reportam MAE 6,03 ± 0,38 após suavização com um TCN-BiLSTM de 1,07M parâmetros não causal (45–95 s de idade média). Aqui, com 0,15M parâmetros e cadeia causal, a CNN mista atinge 6,29 com EWMA span 5 pós-hoc (10 s de idade média) e 6,01 no span 10 (22,5 s), enquanto o Random Forest vai a 7,86 e 7,56. Protocolos e causalidade diferem: não é ranking.

**15–17 · Fechamento.** O MVP é CLI reproduzível com replay em CPU: p95 de 1,5 ms por emissão em 1 thread (875× tempo real no caso 19), sem aquisição ao vivo nem atraso de janela/EWMA nessa conta. Limites: retrospectivo, 5 casos Figshare, semente única, EWMA pós-hoc e dependência do rótulo BIS. Agradeça e pare antes dos anexos.
