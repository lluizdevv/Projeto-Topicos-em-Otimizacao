#  Otimização de Rotas para Visitas de Vendas Externas em Recife: Um Modelo VRPTW com Janelas de Atendimento, Duração de Reuniões e Limite de Jornada

Código do artigo **"Otimização de Rotas para Visitas de Vendas Externas com Restrições de Janela de Tempo (VRPTW)"**, da disciplina de Projetos de Otimização (UFRPE).

O trabalho modela o roteiro diário de um vendedor externo como um Problema de Roteamento de Veículos com Janelas de Tempo para um único veículo (equivalente ao TSPTW), formulado em Programação Linear Inteira Mista (MILP). Compara quatro estratégias em instâncias **sintéticas** georreferenciadas na Região Metropolitana do Recife:

| Estratégia | Descrição |
|---|---|
| Ordem de cadastro | Visita os clientes na ordem 0 → 1 → 2 → … → n → 0 (rota não otimizada) |
| Ordem cronológica | Visita por abertura de janela crescente (rota não otimizada) |
| Heurística NN-TW + 2-opt | Vizinho mais próximo com janelas de tempo, refinado por busca local 2-opt |
| MILP exato | Modelo da Seção 3.2 do artigo, resolvido com PuLP e o solver CBC |

## Estrutura do projeto

```
.
├── vrptw_simulacao.py        # Modelo, heurística, MILP e experimentos principais
├── experimentos_extras.py    # Experimentos dos gráficos 6 e 8 (convergência e sensibilidade)
├── graficos.py               # Gera os 8 gráficos a partir dos JSON
├── resultados.json           # Saída de vrptw_simulacao.py (gerado)
├── extras.json               # Saída de experimentos_extras.py (gerado)
├── comparacao_rotas.png      # Figura das rotas, caso de referência (gerado)
├── graficos/                 # grafico1 … grafico8 (gerados)
└── artigo_corrigido.docx/.pdf
```

## Requisitos

- Python 3.10 a 3.12
- **PuLP 2.9.0 (versão fixa)**, NumPy e Matplotlib

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install "pulp==2.9.0" numpy matplotlib
```

> **Atenção à versão do PuLP.** A API de `LpVariable` mudou nas versões 3.x e 4.x, e o código foi testado apenas com a 2.9.0. Com `pip install pulp` sem versão, o script pode quebrar.

No VS Code, instale a extensão **Python** e selecione o interpretador `.venv` (`Ctrl+Shift+P` → *Python: Select Interpreter*).

## Como executar

Rode os três passos na ordem, a partir da pasta do projeto:

```bash
python vrptw_simulacao.py          # ~8 min   → resultados.json, comparacao_rotas.png
python experimentos_extras.py      # ~8 min   → extras.json
python graficos.py                 # segundos → graficos/*.png
```

Para testar rapidamente (resultados menores, **não usar no artigo**):

```bash
python vrptw_simulacao.py --rapido
python experimentos_extras.py --rapido
```

`vrptw_simulacao.py` aceita ainda `--workers N` (padrão 2). Os tempos de execução do MILP dependem da máquina e do número de processos em paralelo, então variam de uma execução para outra. Rotas e distâncias são determinísticas, dadas as sementes.

## Experimentos

**1. Instância de referência** (`vrptw_simulacao.py`): n = 12, semente 42, limite de 120 s. Alimenta as Tabelas 2 e 3 e a figura das rotas.

**2. Várias instâncias** (`vrptw_simulacao.py`): 10 sementes (1 a 10) para cada n ∈ {8, 12, 15}, limite de 30 s. Alimenta as Tabelas 4 e 5.

**3. Escalabilidade** (`vrptw_simulacao.py`): n ∈ {8, 12, 15, 25, 40}, semente 42, limite de 60 s. Alimenta a Tabela 6.

**4. Convergência do MILP** (`experimentos_extras.py`): n = 12 (30 s) e n = 15 (90 s), semente 42, com o log do CBC lido para extrair a melhor solução ao longo do tempo (gráfico 6).

**5. Sensibilidade** (`experimentos_extras.py`): n = 10, 8 sementes, limite de 30 s, variando a velocidade média (10 a 40 km/h, com τ = 1,30) e o fator de tortuosidade τ (1,0 a 1,7, com 25 km/h) (gráfico 8).

## Dados

Os dados são **sintéticos** e reproduzíveis: cada instância é definida por `n` e por uma semente.

- Depósito em (−8,05428; −34,88130); clientes sorteados uniformemente entre as latitudes −8,135 e −8,015 e as longitudes −34,945 e −34,872.
- Distância = Haversine × fator de tortuosidade τ (padrão 1,30); tempo de viagem = distância / velocidade (padrão 25 km/h). As distâncias são **simétricas**.
- Janelas sorteadas entre cinco modelos (manhã, intermediária, tarde, longa, integral); duração do atendimento de 20, 25, 30 ou 35 min.
- Jornada de 600 min (08h00 às 18h00) para n ≤ 12. Para n > 12, o horizonte e as janelas são multiplicados por n/12, senão a instância fica inviável por construção (a soma dos atendimentos já excede o dia). Isso equivale a planejar mais de um dia de visitas.

Para usar dados reais, substitua `gerar_instancia()` por uma função que devolva `pontos`, `dist`, `tempo` e `t_max` no mesmo formato, por exemplo com matrizes do OSRM.

## Como ler os resultados

O estado do MILP é sempre um de:

- **Ótimo**: otimalidade comprovada pelo solver.
- **Incumbente**: melhor solução viável ao atingir o limite de tempo, sem prova de otimalidade.
- **Sem solução**: nenhuma rota viável encontrada no limite de tempo. Isso **não** prova que a instância seja inviável.
- **Inviável**: o solver provou que não existe rota viável.

Detalhes que ajudam a interpretar os números:

- Quando a heurística acha uma rota viável, ela é passada ao CBC como solução inicial (*warm start*). Por isso o MILP nunca é pior que a heurística, e uma solução "incumbente" pode ser idêntica à da heurística.
- Uma violação é contada quando a chegada ocorre após o fim da janela do cliente, ou quando o retorno ao depósito excede a jornada.
- As médias das Tabelas 4 e 5 consideram só as instâncias em que o MILP achou rota viável. As instâncias mais difíceis ficam de fora e podem puxar a média para baixo.
- A comparação de distância favorece as rotas não otimizadas, porque elas violam janelas.
- O limitante inferior do gráfico 6 é registrado de forma esparsa pelo CBC e deve ser lido só como ordem de grandeza.

## Gráficos

| Arquivo | Conteúdo |
|---|---|
| `grafico1_espaco_de_busca.png` | Crescimento de n! e de n²2ⁿ (tempo estimado, 10⁹ op/s) |
| `grafico2_tempo_de_execucao.png` | Tempo do MILP e da heurística × n |
| `grafico3_distancia_vs_n.png` | Distância das 4 estratégias × n |
| `grafico4_reducao_vs_n.png` | Redução percentual da distância × n |
| `grafico5_viabilidade_vs_n.png` | Fração de instâncias com rota viável × n |
| `grafico6_convergencia_milp.png` | Melhor solução e limitante do CBC ao longo do tempo |
| `grafico7_cronograma_gantt.png` | Cronograma da rota de cadastro vs. a rota ótima |
| `grafico8_sensibilidade.png` | Viabilidade e distância ótima × velocidade e tortuosidade |

## Limitações

- Dados sintéticos, com distâncias geodésicas (Haversine × τ), simétricas e com velocidade constante.
- Tempos de viagem e de reunião determinísticos, sem incerteza.
- Amostra de 10 instâncias por tamanho e limites de tempo curtos para o solver.
- Para n = 25 e 40, os resultados vêm de uma única instância e o MILP não provou otimalidade.
- As heurísticas implementadas se limitam à NN-TW com 2-opt. Busca tabu, recozimento simulado e algoritmos genéticos ficam como trabalho futuro.

## Referências

- TOTH, P.; VIGO, D. *Vehicle Routing: Problems, Methods, and Applications*. 2. ed. SIAM, 2014.
- SOLOMON, M. M. Algorithms for the Vehicle Routing and Scheduling Problems with Time Window Constraints. *Operations Research*, v. 35, n. 2, 1987.
- DESROSIERS, J. et al. Time Constrained Routing and Scheduling. *Handbooks in OR & MS*, v. 8, 1995.
- DANTZIG, G. B.; RAMSER, J. H. The Truck Dispatching Problem. *Management Science*, v. 6, n. 1, 1959.
- SAVELSBERGH, M. W. P. Local Search in Routing Problems with Time Windows. *Annals of Operations Research*, v. 4, 1985.
- CORMEN, T. H. et al. *Introduction to Algorithms*. 3. ed. MIT Press, 2009.

## Uso de IA

Ferramentas de IA generativa foram usadas como apoio à revisão textual, à formatação de equações e à estruturação e correção do código. Os resultados numéricos vêm exclusivamente da execução deste código.
