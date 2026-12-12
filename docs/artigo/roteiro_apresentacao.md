# Roteiro da defesa — BrainSniffer

**Teto: 20 min.** São 21 slides visíveis: 17 de conteúdo, o agradecimento (18) e 3 de referências (19 a 21), que fecham a apresentação. Os slides 22 e 23 estão ocultos (benchmarks e EEG na anestesia) e só entram se a banca pedir.

**Atenção ao tempo:** lido inteiro, a 150 palavras por minuto, o roteiro dá cerca de **20:00** — no limite. Não leia as falas palavra por palavra: fale a ideia-chave e os números em negrito. Ponto de controle: se passar de **17:00 no fim do slide 15**, resuma o 16 em duas frases e o 17 só nos três itens.

O texto de cada slide é uma fala possível, escrita para ser dita em voz alta. Não decore palavra por palavra: guarde a **ideia-chave** e os números em negrito.

| Slide | Assunto | Tempo | Acumulado |
|---|---|---:|---:|
| 1 | Capa | 0:14 | 0:14 |
| 2 | Identificação | 0:15 | 0:29 |
| 3 | Por que estimar o BIS | 1:43 | 2:12 |
| 4 | Três perguntas de pesquisa | 1:21 | 3:33 |
| 5 | Objetivos e evidências | 0:48 | 4:21 |
| 6 | O índice BIS | 1:08 | 5:29 |
| 7 | Dados: Figshare e VitalDB | 0:50 | 6:19 |
| 8 | Pré-processamento e alinhamento | 1:23 | 7:42 |
| 9 | A rede | 0:48 | 8:30 |
| 10 | Resultados da CNN | 1:02 | 9:32 |
| 11 | CNN vs. Random Forest | 1:25 | 10:57 |
| 12 | CNN mista: a coorte | 1:23 | 12:20 |
| 13 | CNN ativa vs. mista | 0:57 | 13:17 |
| 14 | Offline vs. replay | 1:49 | 15:06 |
| 15 | Literatura e EWMA | 1:56 | 17:02 |
| 16 | MVP e tempo em CPU | 1:20 | 18:22 |
| 17 | Conclusão | 1:32 | 19:54 |
| 18 | Obrigado | 0:07 | 20:01 |
| 19–21 | Referências | 0:10 | 20:11 |

Tempos calculados pelo número de palavras de cada fala (150 por minuto, mais 5 s de transição).

No roteiro, **[pré-banca]** marca as falas que respondem a um pedido do parecer de 27/10. Isso é só para você: nos slides não há marcação; o ponto é mostrado pelo conteúdo. O mapa completo está no fim do arquivo.
---

## 1 · Capa (0:15)

> Bom dia. Vou apresentar o BrainSniffer: uma rede neural convolucional compacta e causal que estima o índice BIS a partir do EEG frontal.

## 2 · Identificação (0:20)

> Meu nome é Bruno Rocha Guimarães, sou do curso de Ciência da Computação da Unijorge, e meu orientador é o professor Igor Gonzales Pimenta.

## 3 · Por que estimar a referência BIS? (1:30)

**Ideia-chave:** a dose de anestesia precisa ser medida; o monitor que faz isso é fechado; e avaliar um modelo de forma errada engana.

> Na anestesia geral, o paciente precisa estar inconsciente o suficiente para não acordar durante a cirurgia, mas sem receber anestésico demais. Errar para menos pode levar a um paciente que desperta no meio da operação; errar para mais significa mais fármaco do que o necessário.
>
> Para acompanhar isso, o anestesista olha a atividade elétrica do cérebro, o EEG, captada por um sensor na testa. O monitor mais usado para isso é o BIS, que transforma esse EEG em um número de 0 a 100: perto de 100 é acordado, perto de 0 é sono anestésico muito profundo. Vou detalhar o BIS daqui a pouco.
>
> O problema é que o BIS é proprietário: a fórmula que calcula esse número não é publicada. Então a pergunta deste trabalho é: dá para construir um modelo aberto que, olhando só o EEG, chegue no mesmo número que o monitor mostraria?
>
> Tem um terceiro ponto, que é metodológico. O EEG é cortado em janelas de poucos segundos, e janelas vizinhas da mesma cirurgia são quase iguais. Se eu sorteio janelas ao acaso para treino e teste, o modelo vê no teste pedaços quase idênticos aos que já viu no treino. O resultado parece ótimo, mas mede memória, não generalização. Por isso, aqui, cada cirurgia inteira fica só no treino ou só no teste.
>
> A lacuna, então, é essa: um estimador pequeno, que funcione em tempo real, avaliado separando por caso e testado em mais de uma base de dados.

## 4 · Três perguntas de pesquisa (1:20) [pré-banca: variabilidade do monitor]

**Ideia-chave:** erro, comparação com a literatura, troca de base.

> O trabalho responde três perguntas.
>
> Primeira: uma rede convolucional pequena, avaliada com casos que ela nunca viu, consegue errar menos de 10 pontos na escala do BIS? E por que 10 pontos? Porque é o limite usado em estudos que comparam o próprio monitor BIS com ele mesmo, em montagens de eletrodo diferentes — Dahaba, Shiraishi e Harada, que estão na fonte do slide. É o limite que esses estudos usam para dizer que duas leituras do monitor concordam. Uso como régua descritiva, não como critério clínico, e não afirmo que o modelo atinge a variabilidade do monitor.
>
> Segunda: ela fica na mesma ordem de grandeza de um modelo publicado cerca de 7 vezes maior, mantendo a possibilidade de rodar ao vivo?
>
> Terceira: o resultado se mantém quando troco de base de dados, do Figshare para o VitalDB?
>
> Duas métricas foram fixadas antes dos experimentos. O **MAE**, que é o erro médio em pontos de BIS. E o **Pₖ**, que mede se o modelo coloca as janelas na ordem certa — se, quando o paciente está mais profundo, a estimativa também desce. Pₖ de 0,5 é acaso; 1 é ordenação perfeita.

## 5 · Objetivos e evidências (1:00) [pré-banca: objetivos específicos]

**Ideia-chave:** cinco objetivos, cada um com sua evidência. Diga os cinco em uma frase cada; não leia os números todos.

> A pré-banca pediu que os objetivos específicos ficassem explícitos, então aqui estão os cinco, cada um ligado a uma evidência.
>
> Primeiro, montar uma cadeia causal — filtro, rede e suavização — que rode em CPU. Segundo, medir erro e ordenação em casos do Figshare que o modelo nunca viu. Terceiro, comparar, em ordem de grandeza, com o modelo TCN-BiLSTM da literatura. Quarto, medir quanto se perde ao trocar de base, usando dois modelos treinados. E quinto, verificar se o modo ao vivo, o replay, reproduz a avaliação offline, com o alinhamento no tempo explícito.
>
> À direita estão as evidências de cada um; vou detalhar todas nos resultados.

## 6 · O índice BIS (1:15)

**Ideia-chave:** o que os números significam e por que o BIS é um rótulo, não a verdade.

> Agora o BIS em mais detalhe. A escala vai de 0 a 100. De 80 a 100, o paciente está acordado. De 60 a 80, sedado. De **40 a 60** é a faixa típica de anestesia geral, que é onde se quer manter o paciente na cirurgia. Abaixo de 40, a hipnose é profunda; no extremo, o EEG fica plano e o BIS vai a zero.
>
> Quatro cuidados. Primeiro, ele é proprietário: combina características do sinal por uma regra que não é publicada. Segundo, ele pode ser enganado: atividade muscular, bloqueador neuromuscular e alguns fármacos, como a cetamina, alteram a leitura. Terceiro, ele já chega suavizado e com atraso, porque o próprio monitor demora para calcular — isso vai justificar a suavização que uso adiante.
>
> E quarto, o mais importante: o que eu estimo é o número que o monitor mostraria. Não estou medindo consciência nem efeito do fármaco diretamente. O BIS é o meu rótulo de referência.

## 7 · Dados (1:15)

**Ideia-chave:** duas bases públicas, e nenhum caso cruza treino e teste.

> Usei duas bases públicas. O Figshare tem 24 cirurgias com EEG frontal e BIS a cada 5 segundos, mas não identifica o paciente — então ali separo por gravação. O VitalDB é uma base grande de cirurgias em Seul, com BIS a cada segundo e identificação do paciente; então separo por paciente, e reoperações da mesma pessoa ficam juntas.
>
> No total foram 101 arquivos. Depois dos filtros de qualidade, sobraram **80 casos limpos**, e o corpus tem cerca de 145 mil janelas.
>
> A regra é simples: nenhum caso aparece em mais de um conjunto. E 15 pacientes do VitalDB ficaram travados desde o início, fora de qualquer ajuste, só para o teste final.

## 8 · Pré-processamento e alinhamento (1:30) [pré-banca: critérios de qualidade e alinhamento temporal]

**Ideia-chave:** do sinal bruto até a janela de 5 s, usando só passado; e quando a estimativa sai em relação ao alvo.

> Este é o caminho do sinal. Entra um canal de EEG frontal. Primeiro passam os gates, no cartão da esquerda: saem o EEG com amostras ausentes ou buraco de mais de 2 segundos, o sinal **plano** de eletrodo solto e o BIS zerado ou parado. Depois vem um filtro de frequência de 0,5 a 45 hertz, com remoção do ruído da rede elétrica. Ajusto a amplitude e corto em janelas de **5 segundos**, que dão 640 amostras.
>
> O ponto central é que tudo é **causal**: o filtro usa só o passado e o presente, nunca o futuro. É isso que permite rodar o mesmo código ao vivo, numa cirurgia, e não só em análise posterior.
>
> A pré-banca pediu que eu deixasse claro o alinhamento no tempo, então: uma janela cobre de **t** até **t + 5 segundos**. O alvo é o BIS registrado no instante **t**, o início da janela. Mas a estimativa só pode sair em **t + 5**, quando a janela termina. Ou seja: na hora em que o número aparece, a referência que ele estima já tem 5 segundos de idade — além do atraso que o próprio monitor BIS já tem.

## 9 · A rede (1:00)

**Ideia-chave:** uma CNN pequena: 5 s de EEG entram, um número de BIS sai.

> A rede é uma CNN de uma dimensão. Ela recebe os 5 segundos de EEG e passa por quatro blocos convolucionais, que aprendem padrões no sinal — por exemplo, o aumento das ondas lentas quando a anestesia aprofunda. No fim, a saída é um único número entre 0 e 100: o BIS estimado para aquela janela.
>
> O modelo tem cerca de **150 mil parâmetros**, o que é pequeno para uma rede neural e permite rodar em um processador comum, sem GPU.
>
> Treinei duas versões. A **ativa** só viu dados do Figshare. A **mista** foi treinada com Figshare e VitalDB juntos — sem nunca ver os 15 pacientes travados.

## 10 · Resultados da CNN (1:00)

**Ideia-chave:** nas duas bases a CNN fica abaixo da régua; o erro transfere, a ordenação cai.

> Começo pelos resultados da rede sozinha: a CNN ativa, treinada só com o Figshare.
>
> No cartão da esquerda, o Figshare. Nos 5 casos de teste, que ficaram fora do treino, ela erra em média **7,03 pontos**, abaixo da régua de 10. O Pₖ é **0,773**: ela ordena bem os momentos da cirurgia, já que o acaso seria 0,5. São só 5 casos, então é uma leitura exploratória.
>
> No cartão da direita, a mesma rede no VitalDB, outra base, sem nenhum retreino: 15 participantes que ela nunca viu. O erro vai para **7,64**, só **0,61 ponto** a mais, e continua abaixo da régua. Nesse sentido, o erro transfere. O que cai é a ordenação: o Pₖ vai para **0,597**, ainda acima do acaso, mas bem mais perto dele.
>
> Isso responde à primeira pergunta e abre a terceira. Agora comparo com um modelo clássico.

## 11 · CNN vs. Random Forest (1:25) [pré-banca: comparação entre modelos e Pearson]

**Ideia-chave:** nas duas bases a CNN erra menos que o modelo clássico; no VitalDB o Random Forest passa da régua e ordena no nível do acaso.

> Para saber se a rede vale a pena, comparo com um Random Forest que usa 14 características de frequência do EEG. A ideia de usar esse tipo de característica nessa base vem de Nsugbe e Connelly, de 2022. O Random Forest é meu, treinado com exatamente a mesma divisão de casos.
>
> O cartão da esquerda mostra como comparei: os mesmos casos, a mesma escala de 0 a 100 e uma comparação pareada, sorteando casos inteiros no bootstrap.
>
> No Figshare, a CNN erra **1,84 ponto** a menos que o Random Forest, que fica em 8,86, com intervalo de 0,66 a 2,37. No Pₖ, a vantagem é de **+0,051**, com intervalo de 0,012 a 0,081. Os dois intervalos não cruzam o zero.
>
> No VitalDB a distância aumenta: o Random Forest passa da régua, com erro de **10,29**, e o Pₖ dele, 0,529, fica no nível do acaso. A CNN erra 2,65 pontos a menos. O modelo clássico não transfere.
>
> O Pearson aparece como métrica secundária: 0,784 contra 0,667. Ele mede se as curvas sobem e descem juntas, não se os valores batem na escala, e a referência dele é zero, não 0,5 como no Pₖ. Por isso a concordância eu meço pelo MAE.

## 12 · CNN mista: a coorte (1:20) [pré-banca: impacto dos casos VitalDB reprovados]

**Ideia-chave:** antes do resultado da mista, mostro com que dados ela treinou, em quais foi testada e o que ficou de fora.

> Antes do resultado da rede mista, preciso mostrar com que dados ela foi treinada e testada.
>
> No VitalDB apareceram gravações com BIS zerado o tempo todo e eletrodo desconectado, como os casos 39, 86, 120, 123 e 131. Isso é perigoso: o modelo pode aprender a reconhecer "sinal ruim" e chutar zero, e parecer bom sem entender nada de anestesia. Por isso os gates foram aplicados antes de qualquer treino: das **62** gravações do pool de desenvolvimento, **20** ficaram em quarentena.
>
> No cartão da esquerda, o que é a quarentena: a gravação reprovou nos gates — mais de 10% de BIS zerado, lacuna maior que 2 segundos ou sinal plano. Ela não entra em treino, validação nem teste, mas fica no manifesto com o critério que falhou. No cartão da direita, por que retirar: com o eletrodo solto o monitor registra zero, então não há referência válida para medir o erro.
>
> Sobraram **42** gravações limpas. A rede mista é a mesma arquitetura, treinada com **18** casos do Figshare e essas 42 do VitalDB. E os **15** participantes de teste ficaram travados desde o início: passaram pelos mesmos gates e nunca entraram em treino nem validação.

## 13 · CNN ativa vs. mista (0:55)

**Ideia-chave:** a mista melhora o erro e a ordenação no VitalDB — é adaptação à fonte, não generalização.

> Agora, as duas redes nos mesmos 15 participantes travados.
>
> No gráfico, à esquerda, o erro e o Pearson das duas redes nas duas bases; à direita, cada participante, com a ativa em azul e a mista em laranja. A mista erra **6,24**, contra 7,64 da ativa, e o Pₖ sobe de 0,597 para **0,689**. Ela melhora **12 dos 15** participantes; os três que pioram, pioram menos de meio ponto. Com a suavização que explico no slide 15, o erro desce para **5,62**.
>
> A leitura precisa ser proporcional: isso mostra que a rede mista se adaptou a esta fonte, o VitalDB. Não mostra que ela generaliza para um terceiro hospital ou equipamento — isso eu não testei. O que fica claro é que avaliar em uma base só não basta.

## 14 · Offline vs. replay (1:20) [pré-banca: diferença entre offline e replay causal]

**Ideia-chave:** a fala segue as duas colunas do slide, passo a passo. Os números embaixo só confirmam que os dois modos dão o mesmo resultado.

> Aqui está a diferença entre os dois modos de executar o modelo. Começo pela coluna da esquerda.
>
> **Offline** é como avalio o modelo. Um: a gravação inteira já está disponível. Dois: aplico o filtro causal no caso todo. Três: corto em janelas de 5 segundos, com passo de 5 segundos. Quatro: passo todas as janelas pela rede de uma vez. É o jeito normal de medir erro, mas não é assim que o sistema funcionaria numa cirurgia, porque numa cirurgia o sinal ainda não existe inteiro.
>
> **Replay** é a simulação do uso ao vivo, na coluna da direita. Um: o sinal chega em blocos de 5 segundos, na ordem do tempo. Dois: o filtro guarda o estado de um bloco para o outro, e o sistema só conhece o que já chegou — nada do futuro. Três: a estimativa sai em t + 5, quando a janela termina, como mostrei no slide 8. Quatro: se chega um bloco com sinal inválido, ele descarta, reinicia o filtro e não emite nada. É o que chamo de fail-closed: na dúvida, fica calado em vez de mostrar um número errado.
>
> E a pergunta é: o que medi offline vale para o ao vivo? Na faixa de baixo está a resposta. No Figshare, o replay reproduz o offline em 100% das janelas, com diferença máxima de 1,5 vezes 10 elevado a menos 5 — praticamente zero. No VitalDB, cobre 99,95% das janelas com o mesmo erro médio. As poucas diferenças aparecem só quando o filtro reinicia depois de uma falha curta de sinal.

## 15 · Comparação com a literatura e EWMA (1:55) [pré-banca: diferenças de protocolo e causalidade]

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

## 16 · MVP e tempo em CPU (1:05) [pré-banca: requisitos, módulos, reprodução e tempo de processamento]

**Ideia-chave:** à esquerda, o que o sistema faz — cada requisito virou um módulo do código. À direita, quanto custa rodar: quase nada.

> O MVP é uma ferramenta de linha de comando. À esquerda está o que ela faz, e cada requisito virou um módulo do código. O módulo **data** lê as gravações, aplica os gates e separa por caso. O **preprocess** filtra o sinal usando só o passado. O **nets/training** estima o BIS, com a CNN e com o Random Forest. O **metrics** calcula MAE, Pₖ e os intervalos de confiança. E o **realtime** roda o replay: se o sinal fica ruim, ele não emite.
>
> À direita, quanto custa rodar isso. Numa máquina comum, com um único núcleo e sem placa de vídeo, o sistema faz uma estimativa nova a cada segundo. Cada estimativa leva **1,2 milissegundo** no típico e 1,5 nos 5% mais lentos. Ou seja, usa só **0,15%** de cada segundo; o resto fica livre. Uma cirurgia inteira de 72 minutos é processada em 5 segundos.
>
> Embaixo, o cuidado: esse tempo é só o software. Não conta a aquisição do sinal, a tela nem os 5 segundos de espera da janela. E tudo se reproduz a partir do repositório, com uv sync e a linha de comando.

## 17 · Conclusão (1:20)

**Ideia-chave:** três entregas, uma contribuição, limites claros.

> Para fechar, três respostas.
>
> Um: a rede aproxima o BIS, com erro de 7 pontos contra quase 9 do modelo clássico, e ordena os momentos da cirurgia acima do acaso.
>
> Dois: ela é competitiva, em ordem de grandeza, com um modelo publicado este ano e 7 vezes maior. Com a suavização, chega a **6,29** contra **6,03** do TCN-BiLSTM, mantendo a cadeia causal: a suavização tem 10 segundos de idade média, contra 45 a 95 do outro modelo, que não é causal. E roda em CPU, a 1,5 milissegundo por estimativa. É comparação de ordem de grandeza, não ranking, porque os protocolos diferem.
>
> Três: a transferência entre bases é parcial. A CNN mantém o erro — só 0,61 ponto a mais no VitalDB —, mas ordena pior; o modelo clássico cai ao acaso. Treinar com as duas fontes recupera a ordenação e melhora 12 dos 15 pacientes, o que mostra que testar em outra fonte é necessário.
>
> A contribuição é uma cadeia compacta, causal e auditável para testar hipóteses — **não é um sistema clínico**. Os limites: é um estudo retrospectivo, com só 5 casos de teste no Figshare; o alvo é o próprio BIS, com as limitações dele; e a suavização foi escolhida depois dos resultados. O próximo passo é testar numa coorte travada de outra fonte.

## 18 · Obrigado (0:15)

> Obrigado. Fico à disposição para perguntas.

## 19–21 · Referências (0:10)

**Última coisa da apresentação.** Não leia: passe as três páginas rapidamente, ou deixe parado enquanto a banca se organiza para a arguição.

> Aqui estão as referências.

**Depois daqui, só se a banca pedir.** Os slides ocultos (22 e 23) são os benchmarks e o EEG em cada faixa do BIS.

---

## Mapa da pré-banca (parecer de 27/10/2026, prof. Nirton)

| Pedido do parecer | Onde aparece na apresentação |
|---|---|
| Explicitar os objetivos específicos | Slide 5 — diga os cinco |
| Diferença entre offline e replay causal | Slide 14 (e os blocos de 5 s no slide 8) |
| Alinhamento temporal entre entrada, alvo e emissão | Slide 8 — "alvo em t, emissão em t + 5" |
| Critérios de qualidade | Slide 8 (gates) e slide 12 |
| Impacto dos casos VitalDB que não atendem aos critérios | Slide 12 |
| Comparação com a literatura considerando protocolo e causalidade | Slide 15 |
| Conclusões sobre exposição ao domínio proporcionais às evidências | Slides 10, 13 e 17 — "adaptação à fonte, não generalização" |
| Requisitos e módulos do MVP | Slide 16 |
| Reprodução e tempo de processamento | Slide 16 |
| Comparação entre modelos (estatística) | Slide 11 — diferença pareada com IC (MAE e Pₖ) |
| Referência nula de Pearson | Slide 11 — linha do Pearson (nulo r = 0) |
| Variabilidade do monitor | Slide 4 — régua de 10 pontos, com as fontes |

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
