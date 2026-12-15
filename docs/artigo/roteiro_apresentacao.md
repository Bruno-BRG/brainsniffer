# Roteiro da defesa — BrainSniffer

**Teto: 20 min.** São 21 slides, na ordem do artigo: o sumário (3), a introdução (4), os objetivos (5 e 6), o índice BIS (7), materiais e métodos (8 a 12), os resultados (13 a 18), a conclusão (19), as referências do artigo (20) e o agradecimento (21).

**Atenção ao tempo:** lido inteiro, a 150 palavras por minuto, o roteiro dá cerca de **19:12**. Não leia as falas palavra por palavra: fale a ideia-chave e os números em negrito. Ponto de controle: se passar de **16:40 no fim do slide 17**, resuma o 18 em duas frases e a conclusão (19) só nas respostas às perguntas.

O texto de cada slide é uma fala possível, escrita para ser dita em voz alta. Não decore palavra por palavra: guarde a **ideia-chave** e os números em negrito.

| Slide | Assunto | Tempo | Acumulado |
|---|---|---:|---:|
| 1 | Capa | 0:14 | 0:14 |
| 2 | Identificação | 0:15 | 0:29 |
| 3 | Sumário | 0:12 | 0:41 |
| 4 | Introdução: o problema | 0:40 | 1:21 |
| 5 | Objetivo geral e perguntas | 1:15 | 2:36 |
| 6 | Objetivos específicos e evidências | 0:50 | 3:26 |
| 7 | O índice BIS | 1:08 | 4:34 |
| 8 | Dados: Figshare e VitalDB | 0:50 | 5:24 |
| 9 | Coorte VitalDB | 1:13 | 6:37 |
| 10 | Pré-processamento e gates | 1:23 | 8:00 |
| 11 | A rede | 0:48 | 8:48 |
| 12 | Offline vs. replay | 1:49 | 10:37 |
| 13 | MAE: CNN × Random Forest | 0:55 | 11:32 |
| 14 | MAE: caso 19 | 0:40 | 12:12 |
| 15 | MAE: CNN ativa × mista | 0:55 | 13:07 |
| 16 | Pₖ: ordenação por modelo | 1:05 | 14:12 |
| 17 | Implantabilidade: EWMA e literatura | 1:56 | 16:08 |
| 18 | MVP e tempo em CPU | 1:20 | 17:28 |
| 19 | Conclusão | 1:32 | 19:00 |
| 20 | Referências | 0:05 | 19:05 |
| 21 | Obrigado | 0:07 | 19:12 |

Tempos calculados pelo número de palavras de cada fala (150 por minuto, mais 5 s de transição).

No roteiro, **[pré-banca]** marca as falas que respondem a um pedido do parecer de 27/10. Isso é só para você: nos slides não há marcação; o ponto é mostrado pelo conteúdo. O mapa completo está no fim do arquivo.
---

## 1 · Capa (0:15)

> Bom dia. Vou apresentar o BrainSniffer: uma rede neural convolucional compacta e causal que estima o índice BIS a partir do EEG frontal.

## 2 · Identificação (0:20)

> Meu nome é Bruno Rocha Guimarães, sou do curso de Ciência da Computação da Unijorge, e meu orientador é o professor Igor Gonzales Pimenta.

## 3 · Sumário (0:12)

**Ideia-chave:** só anuncie as cinco partes; não leia os números da direita.

> O roteiro tem cinco partes, na ordem do artigo: os objetivos, o índice BIS, materiais e métodos, os resultados e a conclusão. As referências ficam no fim.

## 4 · Introdução: o problema (0:40)

**Ideia-chave:** a introdução do artigo em duas frases: o BIS é fechado, e o jeito comum de testar modelos que o imitam engana.

> Antes dos objetivos, o problema. Na anestesia geral, o BIS é a referência mais usada para saber se o paciente está hipnotizado o bastante. Mas ele é uma caixa-preta: o fabricante não publica a regra que transforma o EEG no número.
>
> Já existem redes que tentam aproximar esse número, e aí aparecem duas lacunas. Primeira: muitas dividem as janelas ao acaso, e janelas vizinhas da mesma cirurgia são quase idênticas — então o teste mede casos já vistos, não cirurgias novas. Segunda: falta um estimador compacto e causal, avaliado por caso, comparado a um baseline clássico e testado entre duas fontes públicas. É isso que o BrainSniffer propõe.

## 5 · Objetivo geral e perguntas (1:15) [pré-banca: variabilidade do monitor]

**Ideia-chave:** o objetivo geral é a pergunta principal, em destaque (erro abaixo de 10 pontos); embaixo, duas secundárias (literatura e troca de base).

> O BIS, o monitor de profundidade anestésica mais usado, é fechado: a fórmula não é publicada. Por isso o objetivo geral do trabalho é responder à pergunta principal, em destaque no slide, avaliando com cirurgias inteiras separadas entre treino e teste, para não medir memória no lugar de generalização.
>
> A pergunta principal: uma rede convolucional pequena, avaliada com casos que ela nunca viu, consegue errar menos de 10 pontos na escala do BIS? E por que 10 pontos? Porque é o limite usado em estudos que comparam o próprio monitor BIS com ele mesmo, em montagens de eletrodo diferentes — Dahaba, Shiraishi e Harada, que estão nas referências do slide. É o limite que esses estudos usam para dizer que duas leituras do monitor concordam. Uso como régua descritiva, não como critério clínico, e não afirmo que o modelo atinge a variabilidade do monitor.
>
> Embaixo, duas perguntas secundárias. A primeira: ela fica na mesma ordem de grandeza de um modelo publicado cerca de 7 vezes maior, mantendo a possibilidade de rodar ao vivo?
>
> A segunda: o resultado se mantém quando troco de base de dados, do Figshare para o VitalDB?

## 6 · Objetivos específicos e evidências (0:50) [pré-banca: objetivos específicos]

**Ideia-chave:** passe rápido: cinco objetivos, cada um com a evidência ao lado. Não leia os números.

> A pré-banca pediu que os objetivos específicos ficassem explícitos, então aqui estão os cinco, cada um ligado a uma evidência.
>
> Primeiro, montar uma cadeia causal — filtro, rede e suavização — que rode em CPU. Segundo, medir erro e ordenação em casos do Figshare que o modelo nunca viu. Terceiro, comparar, em ordem de grandeza, com o modelo TCN-BiLSTM da literatura. Quarto, medir quanto se perde ao trocar de base, usando dois modelos treinados. E quinto, verificar se o modo ao vivo, o replay, reproduz a avaliação offline, com o alinhamento no tempo explícito.
>
> Duas métricas foram fixadas antes dos experimentos. O **MAE**, que é o erro médio em pontos de BIS. E o **Pₖ**, que mede se o modelo coloca as janelas na ordem certa — se, quando o paciente está mais profundo, a estimativa também desce. Pₖ de 0,5 é acaso; 1 é ordenação perfeita.
>
> À direita estão as evidências de cada um; vou detalhar todas nos resultados.

## 7 · O índice BIS (1:15)

**Ideia-chave:** o que os números significam e por que o BIS é um rótulo, não a verdade.

> Agora o BIS em mais detalhe. A escala vai de 0 a 100. De 80 a 100, o paciente está acordado. De 60 a 80, sedado. De **40 a 60** é a faixa típica de anestesia geral, que é onde se quer manter o paciente na cirurgia. Abaixo de 40, a hipnose é profunda; no extremo, o EEG fica plano e o BIS vai a zero.
>
> Quatro cuidados. Primeiro, ele é proprietário: combina características do sinal por uma regra que não é publicada. Segundo, ele pode ser enganado: atividade muscular, bloqueador neuromuscular e alguns fármacos, como a cetamina, alteram a leitura. Terceiro, ele já chega suavizado e com atraso, porque o próprio monitor demora para calcular — isso vai justificar a suavização que uso adiante.
>
> E quarto, o mais importante: o que eu estimo é o número que o monitor mostraria. Não estou medindo consciência nem efeito do fármaco diretamente. O BIS é o meu rótulo de referência.

## 8 · Dados (1:15)

**Ideia-chave:** duas bases públicas, e nenhum caso cruza treino e teste.

> Usei duas bases públicas. O Figshare tem 24 cirurgias com EEG frontal e BIS a cada 5 segundos, mas não identifica o paciente — então ali separo por gravação. O VitalDB é uma base grande de cirurgias em Seul, com BIS a cada segundo e identificação do paciente; então separo por paciente, e reoperações da mesma pessoa ficam juntas.
>
> No total foram 101 arquivos. Depois dos filtros de qualidade, sobraram **80 casos limpos**, e o corpus tem cerca de 145 mil janelas.
>
> A regra é simples: nenhum caso aparece em mais de um conjunto. E 15 pacientes do VitalDB ficaram travados desde o início, fora de qualquer ajuste, só para o teste final.

## 9 · Coorte travada limpa (1:15) [pré-banca: impacto dos casos VitalDB reprovados]

**Ideia-chave:** o que ficou de fora do VitalDB, com que dados a mista treina e em quais é testada.

> Ainda nos dados: aqui está como montei a coorte do VitalDB.
>
> No VitalDB apareceram gravações com BIS zerado o tempo todo e eletrodo desconectado, como os casos 39, 86, 120, 123 e 131. O perigo é o modelo aprender "sinal ruim, chuta zero" e parecer bom sem entender anestesia. Por isso os gates de qualidade, que detalho no próximo slide, rodaram antes de qualquer treino: das **62** gravações de desenvolvimento, **20** ficaram em quarentena.
>
> No gráfico, à esquerda, de onde vêm os dados; à direita, os motivos, a maioria por BIS zerado. A figura soma 21: as 20 do VitalDB e uma do Figshare. Quarentena é a gravação reprovada nos gates: não entra em treino, validação nem teste, e fica no manifesto com o critério que falhou. Com o eletrodo solto o monitor registra zero, então não há referência válida para medir o erro.
>
> Sobraram **42** limpas. A rede mista, que apresento a seguir, treina com elas e com **18** casos do Figshare. E os **15** participantes de teste ficaram travados desde o início, com os mesmos gates.

## 10 · Pré-processamento e alinhamento (1:30) [pré-banca: critérios de qualidade e alinhamento temporal]

**Ideia-chave:** do sinal bruto até a janela de 5 s, usando só passado; e quando a estimativa sai em relação ao alvo.

> Este é o caminho do sinal. Entra um canal de EEG frontal. Primeiro passam os gates, no cartão da esquerda: saem o EEG com amostras ausentes ou buraco de mais de 2 segundos, o sinal **plano** de eletrodo solto e o BIS zerado ou parado. Depois vem um filtro de frequência de 0,5 a 45 hertz, com remoção do ruído da rede elétrica. Ajusto a amplitude e corto em janelas de **5 segundos**, que dão 640 amostras.
>
> O ponto central é que tudo é **causal**: o filtro usa só o passado e o presente, nunca o futuro. É isso que permite rodar o mesmo código ao vivo, numa cirurgia, e não só em análise posterior.
>
> A pré-banca pediu que eu deixasse claro o alinhamento no tempo, então: uma janela cobre de **t** até **t + 5 segundos**. O alvo é o BIS registrado no instante **t**, o início da janela. Mas a estimativa só pode sair em **t + 5**, quando a janela termina. Ou seja: na hora em que o número aparece, a referência que ele estima já tem 5 segundos de idade — além do atraso que o próprio monitor BIS já tem.

## 11 · A rede (1:00)

**Ideia-chave:** uma CNN pequena: 5 s de EEG entram, um número de BIS sai.

> A rede é uma CNN de uma dimensão. Ela recebe os 5 segundos de EEG e passa por quatro blocos convolucionais, que aprendem padrões no sinal — por exemplo, o aumento das ondas lentas quando a anestesia aprofunda. No fim, a saída é um único número entre 0 e 100: o BIS estimado para aquela janela.
>
> O modelo tem cerca de **150 mil parâmetros**, o que é pequeno para uma rede neural e permite rodar em um processador comum, sem GPU.
>
> Treinei duas versões. A **ativa** só viu dados do Figshare. A **mista** foi treinada com Figshare e VitalDB juntos — sem nunca ver os 15 pacientes travados.

## 12 · Offline vs. replay (1:20) [pré-banca: diferença entre offline e replay causal]

**Ideia-chave:** a fala segue as duas colunas do slide, passo a passo. Os números embaixo só confirmam que os dois modos dão o mesmo resultado.

> Aqui está a diferença entre os dois modos de executar o modelo. Começo pela coluna da esquerda.
>
> **Offline** é como avalio o modelo. Um: a gravação inteira já está disponível. Dois: aplico o filtro causal no caso todo. Três: corto em janelas de 5 segundos, com passo de 5 segundos. Quatro: passo todas as janelas pela rede de uma vez. É o jeito normal de medir erro, mas não é assim que o sistema funcionaria numa cirurgia, porque numa cirurgia o sinal ainda não existe inteiro.
>
> **Replay** é a simulação do uso ao vivo, na coluna da direita. Um: o sinal chega em blocos de 5 segundos, na ordem do tempo. Dois: o filtro guarda o estado de um bloco para o outro, e o sistema só conhece o que já chegou — nada do futuro. Três: a estimativa sai em t + 5, quando a janela termina, como mostrei no slide 10. Quatro: se chega um bloco com sinal inválido, ele descarta, reinicia o filtro e não emite nada. É o que chamo de fail-closed: na dúvida, fica calado em vez de mostrar um número errado.
>
> E a pergunta é: o que eu medir offline vale para o ao vivo? Na faixa de baixo está a resposta. No Figshare, o replay reproduz o offline em 100% das janelas, com diferença máxima de 1,5 vezes 10 elevado a menos 5 — praticamente zero. No VitalDB, cobre 99,95% das janelas com o mesmo erro médio. As poucas diferenças aparecem só quando o filtro reinicia depois de uma falha curta de sinal.

## 13 · MAE: CNN × Random Forest (0:55) [pré-banca: comparação entre modelos]

**Ideia-chave:** seção 4.1 do artigo, só números, como a tabela do artigo. A CNN erra menos que o Random Forest nas duas bases; no VitalDB, sem retreino, a CNN fica abaixo da régua e o Random Forest passa.

> Agora os resultados, na ordem do artigo. Começo pelo erro, o MAE, comparando a CNN ativa, treinada só com o Figshare, com um Random Forest que usa 14 características de frequência do EEG, no estilo de Nsugbe e Connelly, de 2022. O Random Forest é meu, treinado com a mesma divisão de casos.
>
> À esquerda, os 5 casos de teste do Figshare: a CNN erra **7,03 pontos**, contra **8,86** do Random Forest. A comparação é pareada, sorteando casos inteiros no bootstrap: **1,84 ponto** a menos, com intervalo que não cruza o zero. São só 5 casos, então é uma leitura exploratória.
>
> À direita, o VitalDB, outra base e sem retreino: a CNN vai para **7,64** e continua abaixo da régua de 10; o Random Forest passa dela, com **10,29**.

## 14 · MAE: CNN ativa, caso 19 (0:40)

**Ideia-chave:** ainda a seção 4.1, a figura do artigo: um caso inteiro, para ver como a rede erra.

> Para ver como esse erro aparece numa cirurgia, o caso 19 do Figshare. A rede acompanha a queda da indução e a recuperação — a correlação no caso é de **0,910** —, mas no meio da cirurgia fica acima do BIS real, um viés de cerca de **5 pontos**.

## 15 · MAE: CNN ativa × mista (0:55)

**Ideia-chave:** ainda a seção 4.1. A mista erra menos no VitalDB e melhora 12 dos 15 participantes — é adaptação à fonte, não generalização.

> Ainda no erro: agora as duas redes nos mesmos 15 participantes travados.
>
> No gráfico, à esquerda, o erro e o Pearson das duas redes nas duas bases; à direita, cada participante, com a ativa em azul e a mista em laranja. A mista erra **6,24**, contra 7,64 da ativa: **1,40 ponto** a menos, com intervalo que não cruza o zero. Ela melhora **12 dos 15** participantes; os três que pioram, pioram menos de meio ponto. Com a suavização que explico no slide 17, o erro desce para **5,62**.
>
> A leitura precisa ser proporcional: isso mostra que a rede mista se adaptou a esta fonte, o VitalDB. Não mostra que ela generaliza para um terceiro hospital ou equipamento — isso eu não testei.

## 16 · Pₖ: ordenação por modelo (1:05) [pré-banca: comparação entre modelos e Pearson]

**Ideia-chave:** seção 4.2 do artigo. A CNN ordena melhor que o Random Forest; no VitalDB o Random Forest cai ao acaso e a mista recupera a ordenação.

> A segunda métrica é o Pₖ: se o modelo coloca os momentos da cirurgia na ordem certa. 0,5 é acaso; 1 é ordem perfeita. No gráfico, olhe as barras cheias; as hachuradas são com a suavização, que vem no próximo slide.
>
> No Figshare, a CNN ordena melhor que o Random Forest: **0,773** contra **0,722**, uma diferença de **+0,051**, com intervalo de 0,012 a 0,081, sem cruzar o zero.
>
> No VitalDB, o Random Forest cai para **0,529**, no nível do acaso. A CNN ativa cai para 0,597, e a mista recupera a ordenação: **0,689**.
>
> O Pearson é secundário: mede se as curvas sobem e descem juntas, não se os valores batem, e a referência dele é zero, não 0,5. A concordância eu meço pelo MAE.

## 17 · Comparação com a literatura e EWMA (1:55) [pré-banca: diferenças de protocolo e causalidade]

**Ideia-chave:** mesma ordem de grandeza de um modelo 7× maior — mas não é ranking.

> A segunda pergunta era a comparação com a literatura. O trabalho mais próximo é o de Sukriti e colegas, de 2026, na mesma base Figshare: uma rede TCN-BiLSTM com cerca de 1 milhão de parâmetros, que chega a erro de **6,03**.
>
> Para comparar no mesmo formato, apliquei a mesma suavização que eles usam, a **EWMA**, média móvel exponencial. É um filtro simples sobre as estimativas: cada nova saída é uma mistura da estimativa atual com a saída anterior, dando mais peso ao que é recente. Isso reduz as oscilações de uma janela para outra. E ela é causal: só usa estimativas passadas, então funciona igual no offline e ao vivo.
>
> O preço da suavização é atraso. Como ela mistura estimativas antigas, a saída representa, em média, um momento um pouco anterior. Nesta pipeline, com span 5 e uma estimativa a cada 5 segundos, essa idade média é de **10 segundos**. No TCN-BiLSTM, o fator escolhido leva a **45 a 95 segundos**. Esse atraso aparece em qualquer pipeline que use o filtro, offline ou ao vivo, e soma-se aos 5 segundos da janela. Com essa suavização, a minha rede fica em **6,29**.
>
> Os números ficam próximos, mas a diferença está nas outras linhas da tabela: meu modelo é cerca de 7 vezes menor e é causal, com 10 segundos de atraso médio da suavização. O modelo deles usa informação do futuro e tem de 45 a 95 segundos — não daria para rodar ao vivo daquele jeito.
>
> Dois cuidados: os protocolos são diferentes, então isso não é um ranking; e escolhi o tamanho da suavização depois de ver os resultados, o que precisa ser confirmado em dados novos.

## 18 · MVP e tempo em CPU (1:05) [pré-banca: requisitos, módulos, reprodução e tempo de processamento]

**Ideia-chave:** à esquerda, o que o sistema faz — cada requisito virou um módulo do código. À direita, quanto custa rodar: quase nada.

> O MVP é uma ferramenta de linha de comando. À esquerda está o que ela faz, e cada requisito virou um módulo do código. O módulo **data** lê as gravações, aplica os gates e separa por caso. O **preprocess** filtra o sinal usando só o passado. O **nets/training** estima o BIS, com a CNN e com o Random Forest. O **metrics** calcula MAE, Pₖ e os intervalos de confiança. E o **realtime** roda o replay: se o sinal fica ruim, ele não emite.
>
> À direita, quanto custa rodar isso. Numa máquina comum, com um único núcleo e sem placa de vídeo, o sistema faz uma estimativa nova a cada segundo. Cada estimativa leva **1,2 milissegundo** no típico e 1,5 nos 5% mais lentos. Ou seja, usa só **0,15%** de cada segundo; o resto fica livre. Uma cirurgia inteira de 72 minutos é processada em 5 segundos.
>
> Embaixo, o cuidado: esse tempo é só o software. Não conta a aquisição do sinal, a tela nem os 5 segundos de espera da janela. E tudo se reproduz a partir do repositório, com uv sync e a linha de comando.

## 19 · Conclusão (1:20)

**Ideia-chave:** a pergunta principal teve resposta positiva, e as duas secundárias também; depois, contribuição e limites.

> Para fechar, as respostas às perguntas.
>
> A pergunta principal: sim. A rede aproxima o BIS, com erro de 7 pontos contra quase 9 do modelo clássico, e ordena os momentos da cirurgia acima do acaso.
>
> A primeira secundária: sim. Ela é competitiva, em ordem de grandeza, com um modelo publicado este ano e 7 vezes maior. Com a suavização, chega a **6,29** contra **6,03** do TCN-BiLSTM, mantendo a cadeia causal: a suavização tem 10 segundos de idade média, contra 45 a 95 do outro modelo, que não é causal. E roda em CPU, a 1,5 milissegundo por estimativa. É comparação de ordem de grandeza, não ranking, porque os protocolos diferem.
>
> A segunda secundária: sim, com uma ressalva. A CNN mantém o erro — só 0,61 ponto a mais no VitalDB —, mas ordena pior; o modelo clássico cai ao acaso. Treinar com as duas fontes recupera a ordenação e melhora 12 dos 15 pacientes, o que mostra que testar em outra fonte é necessário.
>
> A contribuição é uma cadeia compacta, causal e auditável para testar hipóteses — **não é um sistema clínico**. Os limites: é um estudo retrospectivo, com só 5 casos de teste no Figshare; o alvo é o próprio BIS, com as limitações dele; e a suavização foi escolhida depois dos resultados. O próximo passo é testar numa coorte travada de outra fonte.

## 20 · Referências (0:05)

**Depois da conclusão, antes do agradecimento.** Não leia: é uma página só, com todas as referências do artigo. Siga para a conclusão.

> Aqui estão as referências do trabalho.

## 21 · Obrigado (0:15)

> Obrigado. Fico à disposição para perguntas.


---

## Mapa da pré-banca (parecer de 27/10/2026, prof. Nirton)

| Pedido do parecer | Onde aparece na apresentação |
|---|---|
| Explicitar os objetivos específicos | Slide 6 — passe pelos cinco |
| Diferença entre offline e replay causal | Slide 12 (e os blocos de 5 s no slide 10) |
| Alinhamento temporal entre entrada, alvo e emissão | Slide 10 — "alvo em t, emissão em t + 5" |
| Critérios de qualidade | Slide 10 (gates) e slide 9 |
| Impacto dos casos VitalDB que não atendem aos critérios | Slide 9 |
| Comparação com a literatura considerando protocolo e causalidade | Slide 17 |
| Conclusões sobre exposição ao domínio proporcionais às evidências | Slides 13, 15 e 19 — "adaptação à fonte, não generalização" |
| Requisitos e módulos do MVP | Slide 18 |
| Reprodução e tempo de processamento | Slide 18 |
| Comparação entre modelos (estatística) | Slides 13 e 16 — diferença pareada com IC (MAE no 13, Pₖ no 16) |
| Referência nula de Pearson | Slide 16 — fala do Pearson (nulo r = 0) |
| Variabilidade do monitor | Slide 5 — régua de 10 pontos, com as fontes |

**Pedidos que não estão em nenhum slide — tenha a resposta pronta:**

- **"Você atinge a variabilidade do monitor?"** Não afirmo isso. Os 10 pontos são uma régua de leitura, inspirada em estudos que comparam montagens do BIS, não um limite de aceitação clínica.
- **"Qual é o desenho do estudo?"** Estudo retrospectivo e observacional de avaliação de modelos, sem intervenção clínica e sem planejamento fatorial: modelos fixos avaliados, sem retreino, em dois conjuntos de teste congelados.
- **"E o Pearson?"** O Pearson é métrica secundária e mede associação linear, não concordância. A referência nula dele é r = 0, diferente do Pₖ, cujo acaso é 0,5. Para concordância uso o MAE.
- **"E a declaração de uso de IA?"** Está no artigo, depois das referências.
- **"O artigo diz que as três perguntas foram respondidas afirmativamente, mas o desempenho cai no VitalDB."** Responda em duas partes, sem negar a queda:
  > "A terceira pergunta tem duas partes. Para a CNN treinada só no Figshare, o erro transfere: sobe 0,61 ponto, fica abaixo da régua de 10 e continua 2,65 pontos melhor que o Random Forest, com IC de −3,14 a −2,15. A ordenação cai em parte: o Pₖ vai de 0,773 para 0,597. O Random Forest não transfere. Na Discussão eu destaquei a CNN mista porque ela mostra que adaptar com dados limpos recupera a ordenação, mas isso é adaptação à fonte, não generalização, como a Seção 3 e o fim da 4.1 dizem. A frase da Discussão ficou mais forte do que devia; o resultado completo está na 4.1."
- **"Quais são exatamente os limiares dos gates?"** São heurísticos, sem calibração clínica (Seção 3 do artigo). Por caso: pelo menos 90% de amostras de EEG presentes (ausente = posição sem valor gravado, não ruído), lacuna máxima de 2 s, qualidade global ≥ 0,35, pelo menos 80% de BIS válido, desvio-padrão do BIS ≥ 2,0 (o "parado"), no máximo 10% de BIS=0 bruto e no máximo 3% nas janelas aceitas, com pelo menos 80% de janelas aceitas. Por janela: qualidade ≥ 0,20 e sinal com desvio-padrão ≥ 0,5 µV (abaixo disso é "plano").
- **"O replay roda a cada 1 s ou a cada 5 s?"** A paridade com o offline foi medida em blocos de 5 s, no mesmo passo do BIS do Figshare. A latência de 1,5 ms foi medida com atualização a cada 1 s (Seção 4.4). Rodar o replay a 1 s na grade do VitalDB é um próximo passo citado no artigo.

## Termos que a banca pode perguntar

- **Causal:** só usa o passado e o presente do sinal, nunca o futuro. É o que permite rodar ao vivo.
- **Vazamento:** quando dados quase iguais aparecem no treino e no teste e deixam o resultado otimista. A solução usada aqui é separar por caso.
- **MAE:** erro absoluto médio, em pontos de BIS.
- **Pₖ:** probabilidade de o modelo ordenar corretamente dois momentos com BIS diferente. 0,5 é acaso.
- **EWMA:** média móvel exponencial; suaviza a saída dando mais peso ao recente.
- **Fail-closed:** com sinal ruim, o sistema não emite estimativa.
- **Ativo × misto:** o ativo foi treinado só com Figshare; o misto, com Figshare e VitalDB, sem os 15 pacientes de teste.
