# Roteiro de Fala Simples e Natural — Rede Neural RBF (15 Minutos)

**Arquivo dos slides:** `apresentacao_rbf.pdf` (**12 slides principais** + **2 slides de backup `B1` e `B2`**)  
**Regra de ouro:** nada de conta complicada nem gráfico difícil! Tudo foi feito para você conseguir explicar **com as suas próprias palavras**, de forma leve, clara e segura.

---

## Tempo por Bloco (~15 minutos tranquilos)

| Bloco | Slides | Tempo sugerido |
|---|---|---|
| 1. Abertura e Ideia da RBF | Slides 1 a 4 | **5 min** |
| 2. A Gaussiana e os 2 Passos do Treino | Slides 5 e 6 | **3 min** |
| 3. Dados Reais da Amazônia e Resultados | Slides 7 a 9 | **4 min 30 s** |
| 4. Escolha de Centros, RBF vs. MLP e Fechamento | Slides 10 a 12 | **2 min 30 s** |

---

## O que falar em cada slide (leia em voz alta 1 ou 2 vezes!)

### Slide 1 — Capa *(00:00 – 00:45)*
> *"Boa tarde, professores Lázaro e Marcelo, boa tarde pessoal. Hoje eu vou apresentar para vocês sobre as **Redes Neurais de Funções de Base Radial**, as **RBFs** — mostrando de forma bem prática como elas funcionam e aplicando a rede em um problema real: a previsão de risco de queimadas na Amazônia com dados de 2025 e 2026.*
>
> *Eu implementei a rede do zero em Python e testei em mais de 13 mil dias reais do INMET e do INPE."*

---

### Slide 2 — O que vamos ver *(00:45 – 01:45)*
> *"A apresentação está bem direta, em quatro partes: primeiro a ideia intuitiva de como a RBF pensa; depois os dois passos simples do treinamento; em seguida os testes reais na Amazônia; e por fim os cuidados na configuração e a comparação com a rede MLP.*
>
> *O legal da RBF é que ela é muito rápida para treinar — roda em menos de um segundo — e funciona de um jeito fácil de visualizar: ela compara um dia novo com exemplos típicos que ela aprendeu dos dados."*

---

### Slide 3 — O que é uma Rede RBF? (3 Camadas) *(01:45 – 03:30)*
> *(Aponte para o desenho da esquerda, seguindo 1 → 2 → 3)*  
> *"Uma Rede RBF tem sempre **três camadas**:*
> 1. *Na **entrada**, chegam os dados do dia — temperatura, umidade, chuva, secura.*
> 2. *Na **camada oculta**, ficam os **centros**. Pensem em cada centro como uma **antena de radar** posicionada em um tipo comum de clima — por exemplo, 'dia muito seco', 'clima moderado' ou 'dia chuvoso'. Quando chega um dia novo, a rede só mede a **proximidade** até cada centro: se o dia for muito parecido com aquele centro, a antena acende forte (perto de 1); se for longe, fica apagada (perto de 0).*
> 3. *Na **saída**, cada centro dá o seu voto multiplicado por um **peso**. Centros de clima seco ganham peso positivo (aumentam o risco de fogo) e centros de clima chuvoso ganham peso negativo (diminuem o risco). Somando tudo, sai o risco final do dia!*
>
> *Ou seja: em uma frase, a RBF decide por **similaridade** com exemplos típicos."*

---

### Slide 4 — Por que a RBF supera uma Linha Reta? *(03:30 – 05:00)*
> *(Aponte para o gráfico da esquerda e depois para o da direita — super fácil de explicar!)*  
> *"Para mostrar por que isso é tão útil, fiz esse teste visual com dois grupos de pontos: o grupo vermelho no meio e o grupo azul cercando por fora.*
>
> *Olhem o gráfico da **esquerda**: um modelo linear comum só consegue traçar uma **linha reta**. Por mais que ele tente girar a reta, não tem jeito de separar um círculo dentro do outro — ele erra quase metade, acertando só **56%**.*
>
> *Agora olhem na **direita**: a nossa Rede RBF colocou aquelas estrelinhas amarelas como **centros** e mediu a distância ao redor delas. Com isso, ela criou uma fronteira circular fechada e acertou **100%** dos pontos! Essa é a grande força da RBF: resolver padrões curvos e não lineares."*

---

### Slide 5 — A Função Gaussiana (Sem Complicação) *(05:00 – 06:30)*
> *(Aqui você NÃO precisa fazer conta nenhuma — só apontar para as 3 peças coloridas da fórmula!)*  
> *"Essa é a única fórmula que a gente precisa entender na RBF: a **função Gaussiana**, aquela curva em formato de sino. Ela só tem duas coisas principais:*
> - *Primeiro, a **distância** do dia analisado `x` até o centro `c`. Se a distância for zero — ou seja, o dia é igualzinho ao centro — o resultado é **1** (ativação máxima). Se estiver bem longe, vai caindo suavemente até **0**.*
> - *Segundo, o **sigma** (em amarelo), que é simplesmente o **raio de alcance** desse centro. Se o raio for muito pequeno, cada centro só enxerga o próprio ponto; se for equilibrado, a transição entre um centro e outro fica suave.*
>
> *Depois de medir essa proximidade em todos os centros, a saída é só uma **média ponderada** multiplicando cada ativação pelo seu peso.*
>
> *E um detalhe importante: antes de medir distância, a gente sempre **padroniza** as variáveis para a mesma escala — assim, um número grande como a umidade (de 0 a 100) não esmaga uma variável pequena."*

---

### Slide 6 — Como a Rede Aprende? (2 Passos) *(06:30 – 08:00)*
> *"Outro ponto muito legal da RBF é que ela aprende em **apenas dois passos**:*
>
> *No **Passo 1**, a rede ainda nem olha onde teve fogo — é a parte **não supervisionada**. A gente roda o algoritmo **K-Means**, que agrupa automaticamente os dias de clima parecido em **40 grupos**. O meio de cada grupo vira um centro da RBF, e o espaçamento entre esses centros define o raio sigma automaticamente.*
>
> *No **Passo 2**, que é a parte **supervisionada**, agora sim mostramos para a rede quais dias tiveram fogo e quais não tiveram. E aqui está a mágica: como a saída é apenas uma soma ponderada simples, o computador calcula os melhores pesos **de uma só vez** usando Mínimos Quadrados — sem precisar ficar rodando 500 épocas de tentativa e erro! Por isso a rede treinou mais de 7 mil dias em menos de **1 segundo**."*

---

### Slide 7 — Nossa Base Real: Amazônia (2025 → 2026) *(08:00 – 09:30)*
> *"Para testar a rede em um problema real e atual, usei dados públicos do **INMET** (estações meteorológicas) e do **INPE** (focos de queimada por satélite) na Amazônia, considerando focos num raio de **25 km** ao redor de cada estação.*
>
> *Para o teste ser 100% honesto, separamos por ano:*
> - *A rede aprendeu tudo usando **7.070 dias de 2025** (em 20 estações).*
> - *Depois congelamos a rede inteira e testamos em **6.605 dias de 2026** (em 22 estações) — incluindo cidades que ela nunca tinha visto antes, como Parintins no Amazonas e Cacoal em Rondônia.*
>
> *De entrada, demos 9 informações simples do clima: temperatura máxima e média, umidade mínima e média, chuva, dias sem chuva, secura acumulada e a época do ano."*

---

### Slide 8 — Resultados nos Dados Inéditos de 2026 *(09:30 – 11:00)*
> *(Gráfico de barras super fácil: só apontar de baixo para cima!)*  
> *"Aqui estão os resultados reais no teste cego de 2026, comparando a nossa Rede RBF contra a fórmula oficial atual do INPE e contra um modelo linear comum.*
>
> *No gráfico da **esquerda**, vemos quantos por cento dos dias com fogo cada modelo conseguiu avisar:*
> - *O padrão do INPE (no corte de 0,40) avisou **53,6%** dos dias com fogo.*
> - *O modelo linear subiu para **69,9%**.*
> - *E a **nossa Rede RBF** chegou a **78,4%** — quase **25 pontos percentuais a mais** que o padrão do INPE!*
>
> *No gráfico da **direita**, vemos o equilíbrio geral entre avisar o fogo e não dar alarme falso à toa (o F1-Score): nossa RBF de 9 variáveis também ficou em **primeiro lugar**, com **70,2%**, acertando **81,8%** de todos os dias do ano."*

---

### Slide 9 — Na Prática: Crise de Outubro/2026 em Pacajá (PA) *(11:00 – 12:30)*
> *(As duas setas já estão escritas no gráfico — é só apontar e ler junto com a plateia!)*  
> *"Para sair só das porcentagens e ver o que isso significa na vida real, peguei o caso de **Pacajá no Pará**, em outubro de 2026 — que foi o pior mês de queimadas do ano.*
>
> *As barras vermelhas mostram quantos focos de fogo aconteceram em cada dia. A linha tracejada cinza é o alerta do INPE, e a linha verde é a nossa Rede RBF.*
>
> *Olhem o que aconteceu no **dia 19**: caiu uma chuva isolada. Na hora, o alerta do INPE despencou perto de zero — praticamente desligou o alerta! Só que logo depois, entre os dias 21 e 24, o fogo voltou com força total, batendo **148 focos num único dia**.*
>
> *Já a nossa **Rede RBF** viu que o calor e a secura continuavam altos, manteve o alerta lá em cima e não perdeu o surto. Somando todas as 22 cidades em outubro de 2026, de **433 dias com fogo**, a RBF avisou **419 dias — 96,8% de acerto**, contra **68,4%** do INPE!"*

---

### Slide 10 — Quantos Centros (K) Usar? *(12:30 – 13:30)*
> *(Aponte para os 3 cartões: amarelo → verde → vermelho)*  
> *"Na hora de montar a RBF, tem um cuidado muito importante: escolher **quantos centros (`K`)** usar. Testei vários valores na prática e vi claramente os três cenários:*
> - *Com **poucos centros (`K = 3`)**, a rede fica simples demais — é o **underfitting** — não consegue representar todos os tipos de clima da Amazônia.*
> - *Com **`K = 40`**, achamos a medida certa nos testes de 2025, e ela entregou o melhor resultado em 2026.*
> - *Já com **centros demais (`K = 250`)**, acontece a famosa **decoreba (overfitting)**: a rede decora 2025, mas quando chegam os dados novos de 2026 o desempenho cai para 84,8%!*
>
> *Isso prova na prática que mais neurônios nem sempre significa resultado melhor."*

---

### Slide 11 — RBF vs. MLP *(13:30 – 14:20)*
> *"Por fim, comparando rapidamente a **RBF** com a **MLP** tradicional que já vimos na disciplina:*
> - *A **RBF** decide de forma **local** (por proximidade até centros), treina super rápido em dois passos e é mais fácil de interpretar.*
> - *A **MLP** decide de forma **global** (combinando planos), demora mais para treinar e é mais 'caixa-preta', porém ganha de lavada quando você tem **milhares de variáveis**, como imagens e texto.*
>
> *Então para um problema físico com 9 variáveis climáticas como o nosso, a RBF encaixa como uma luva."*

---

### Slide 12 — Conclusões e Encerramento *(14:20 – 15:00)*
> *"Em resumo: a Rede RBF foi simples de implementar do zero, treinou em menos de um segundo e teve um resultado muito forte nos dados reais de 2026 — avisando 96,8% dos dias de fogo na crise de outubro.*
>
> *Sendo bem honesto sobre as limitações: o modelo olha só o clima, não sabe quando existe ação humana ou tipo de vegetação — o que explica alguns alarmes em dias muito secos que acabam não pegando fogo — e sempre precisa de cuidado na normalização e na escolha de `K`.*
>
> *Aqui embaixo estão as referências principais. Muito obrigado pela atenção, e fico aberto para as perguntas de vocês!"*

---

## Respostas Curtas e Seguras para Perguntas dos Professores (Sem Enrolação!)

- **Se perguntarem: *"Por que você normalizou os dados antes?"***  
  > *"Porque a RBF mede distância entre variáveis. Sem normalizar, uma variável de escala grande como umidade (0 a 100) dominaria a conta e apagaria variáveis menores como chuva ou mês."*

- **Se perguntarem: *"Como você resolveu os pesos da saída? Usou gradiente?"***  
  > *"Não precisei de gradiente na saída — usei a solução direta por Mínimos Quadrados com regularização (`np.linalg.solve` no Python), porque a saída da RBF é linear nos pesos. Isso deixa o treino bem mais rápido e estável."* *(Se quiser, mostre o **Backup B2**!)*

- **Se perguntarem: *"Qual foi a AUC-ROC ou a Matriz de Confusão exata?"***  
  > *"Deixei a tabela completa aqui no Slide de Backup B1!"* → **Clique para o Slide B1** e leia direto da tela: `AUC 2026 = 0,881`, `F1 = 0,702`, `1.417` dias de fogo acertados e `3.983` dias sem fogo acertados!

- **Se perguntarem: *"Como você escolheu o raio `sigma`?"***  
  > *"Usei a fórmula clássica do livro do Haykin baseada na maior distância entre os centros, e também testei um sigma diferente para cada grupo — deu praticamente empate (0,881 contra 0,880), então fiquei com a versão global por ser mais simples."*

- **Se perguntarem: *"Você usou função pronta ou programou a RBF?"***  
  > *"Programei a classe da RBF do zero em Python (K-Means + Gaussiana + resolução dos pesos). Inclusive trouxe um script de emergência em Python puro que roda até sem nenhuma biblioteca instalada!"* → Se pedirem para rodar no Linux Mint: `python3 emergencia/rbf_emergencia_puro.py`.
