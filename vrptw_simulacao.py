# -*- coding: utf-8 -*-
"""
Simulações do artigo "Otimização de Rotas para Visitas de Vendas Externas
com Restrições de Janela de Tempo (VRPTW)".

Dependências (IMPORTANTE: fixar a versão do PuLP; a API de LpVariable mudou
nas versões 3.x/4.x e o código abaixo foi testado com 2.9.0):

    pip install "pulp==2.9.0" numpy matplotlib

Uso:
    python vrptw_simulacao.py            # roda os 3 experimentos
    python vrptw_simulacao.py --rapido   # versão curta, só para testar

Saídas (na pasta atual):
    resultados.json       todos os números usados nas Tabelas 2, 3, 4 e 5
    comparacao_rotas.png  Figura 1 (rota não otimizada x rota MILP, n = 12)
"""

import argparse
import json
import math
import os
import random
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pulp

# --------------------------------------------------------------------------
# Parâmetros globais
# --------------------------------------------------------------------------
T_MAX_BASE = 600          # jornada de 10 h (08h00-18h00), em minutos
VELOCIDADE_KMH = 25.0     # velocidade média urbana
TORTUOSIDADE = 1.30       # fator viário sobre a distância de Haversine
N_REF_HORIZONTE = 12      # acima deste n, o horizonte é ampliado (n / 12)
JANELAS_MODELO = [(30, 210), (90, 300), (240, 450), (300, 540), (60, 480)]
DURACOES = [20, 25, 30, 35]


# --------------------------------------------------------------------------
# Instância
# --------------------------------------------------------------------------
def haversine_viario(lat1, lon1, lat2, lon2, tortuosidade=TORTUOSIDADE):
    """Distância aproximada (km): Haversine x fator de tortuosidade viária."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a)) * tortuosidade


def gerar_instancia(n_clientes=12, seed=42, velocidade_kmh=VELOCIDADE_KMH):
    """
    Instância sintética na Região Metropolitana do Recife.

    Para n <= 12 a jornada é de 600 min. Para n > 12, a soma dos tempos de
    atendimento (~27,5 min/cliente) somada ao deslocamento consome quase todo
    o dia e a instância tende à inviabilidade por construção; por isso o
    horizonte e as janelas são multiplicados por n/12 (densidade de trabalho
    constante). Na prática equivale a planejar mais de um dia de visitas.
    """
    rng = random.Random(seed)
    fator = max(1.0, n_clientes / N_REF_HORIZONTE)
    t_max = T_MAX_BASE * fator

    pontos = [{"id": 0, "lat": -8.05428, "lon": -34.88130, "a": 0, "b": t_max, "s": 0}]
    for i in range(1, n_clientes + 1):
        lat = rng.uniform(-8.135, -8.015)
        lon = rng.uniform(-34.945, -34.872)
        a_i, b_i = rng.choice(JANELAS_MODELO)
        s_i = rng.choice(DURACOES)
        pontos.append({"id": i, "lat": lat, "lon": lon,
                       "a": a_i * fator, "b": b_i * fator, "s": s_i})

    N = len(pontos)
    dist = np.zeros((N, N))
    tempo = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                d = haversine_viario(pontos[i]["lat"], pontos[i]["lon"],
                                     pontos[j]["lat"], pontos[j]["lon"])
                dist[i][j] = round(d, 3)
                tempo[i][j] = round(d / velocidade_kmh * 60.0, 2)
    return pontos, dist, tempo, t_max


# --------------------------------------------------------------------------
# Avaliação de rotas
# --------------------------------------------------------------------------
def avaliar_rota(rota, pontos, dist, tempo, t_max):
    """Retorna (distância, tempo em trânsito, nº de violações, instante final)."""
    dist_total = tempo_viagem = tempo_atual = 0.0
    violacoes = 0
    for k in range(len(rota) - 1):
        i, j = rota[k], rota[k + 1]
        dist_total += dist[i][j]
        tempo_viagem += tempo[i][j]
        chegada = tempo_atual + tempo[i][j]
        if j != 0:
            if chegada > pontos[j]["b"] + 1e-9:
                violacoes += 1
            tempo_atual = max(chegada, pontos[j]["a"]) + pontos[j]["s"]
        else:
            tempo_atual = chegada
            if tempo_atual > t_max + 1e-9:
                violacoes += 1
    return float(dist_total), float(tempo_viagem), violacoes, float(tempo_atual)


# --------------------------------------------------------------------------
# Rotas de referência (não otimizadas)
# --------------------------------------------------------------------------
def rota_ordem_cadastro(pontos):
    """0 -> 1 -> 2 -> ... -> n -> 0 (ordem em que os clientes foram cadastrados)."""
    return list(range(len(pontos))) + [0]


def rota_ordem_cronologica(pontos):
    """Visita por abertura de janela crescente (agenda 'por horário')."""
    ordem = sorted(range(1, len(pontos)), key=lambda i: (pontos[i]["a"], pontos[i]["b"]))
    return [0] + ordem + [0]


# --------------------------------------------------------------------------
# Heurística: vizinho mais próximo com janelas + 2-opt
# --------------------------------------------------------------------------
def heuristica_nn_2opt(pontos, dist, tempo, t_max):
    t0 = time.perf_counter()
    N = len(pontos)
    nao_visitados = set(range(1, N))
    rota, atual, tempo_atual = [0], 0, 0.0

    while nao_visitados:
        melhor_j, melhor_custo = None, float("inf")
        for j in nao_visitados:
            chegada = tempo_atual + tempo[atual][j]
            if chegada <= pontos[j]["b"]:
                espera = max(0.0, pontos[j]["a"] - chegada)
                custo = dist[atual][j] + 0.05 * espera + 0.01 * pontos[j]["b"]
                if custo < melhor_custo:
                    melhor_custo, melhor_j = custo, j
        if melhor_j is None:  # nenhum candidato viável: o mais urgente
            melhor_j = min(nao_visitados, key=lambda j: pontos[j]["b"])
        chegada = tempo_atual + tempo[atual][melhor_j]
        tempo_atual = max(chegada, pontos[melhor_j]["a"]) + pontos[melhor_j]["s"]
        rota.append(melhor_j)
        nao_visitados.remove(melhor_j)
        atual = melhor_j
    rota.append(0)

    # 2-opt: aceita se (violações, distância) melhora lexicograficamente.
    # Assim a busca nunca piora a viabilidade e ainda pode repará-la.
    d0, _, v0, _ = avaliar_rota(rota, pontos, dist, tempo, t_max)
    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(1, len(rota) - 2):
            for j in range(i + 1, len(rota) - 1):
                nova = rota[:i] + rota[i:j + 1][::-1] + rota[j + 1:]
                d1, _, v1, _ = avaliar_rota(nova, pontos, dist, tempo, t_max)
                if (v1, d1) < (v0, d0 - 1e-6):
                    rota, d0, v0 = nova, d1, v1
                    melhorou = True
    return rota, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Modelo exato (MILP) com PuLP / CBC
# --------------------------------------------------------------------------
def resolver_milp(pontos, dist, tempo, t_max, time_limit=60, inicial=None):
    """
    Retorna (rota | None, tempo_s, status) com status em:
      'Ótimo'                  solução ótima comprovada
      'Incumbente'             melhor solução viável ao atingir o limite de tempo
      'Inviável'               o solver provou que não existe rota viável
      'Sem solução'            limite de tempo sem nenhuma solução viável
    """
    t0 = time.perf_counter()
    N = len(pontos)
    V, C = range(N), range(1, N)

    m = pulp.LpProblem("VRPTW_Vendas_Externas", pulp.LpMinimize)
    x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat="Binary")
         for i in V for j in V if i != j}
    w = {i: pulp.LpVariable(f"w_{i}", lowBound=pontos[i]["a"], upBound=pontos[i]["b"])
         for i in V}

    m += pulp.lpSum(dist[i][j] * x[(i, j)] for i in V for j in V if i != j)

    for i in V:
        m += pulp.lpSum(x[(i, j)] for j in V if j != i) == 1
    for j in V:
        m += pulp.lpSum(x[(i, j)] for i in V if i != j) == 1

    M = max(pontos[i]["b"] + pontos[i]["s"] + tempo[i][j] - pontos[j]["a"]
            for i in V for j in V if i != j)
    for i in V:
        for j in C:
            if i != j:
                m += w[i] + pontos[i]["s"] + tempo[i][j] - M * (1 - x[(i, j)]) <= w[j]
    for i in C:
        m += w[i] + pontos[i]["s"] + tempo[i][0] - M * (1 - x[(i, 0)]) <= t_max
    m += w[0] == 0

    usar_inicio = inicial is not None
    if usar_inicio:  # ponto de partida viável (rota da heurística)
        arcos = set(zip(inicial[:-1], inicial[1:]))
        for (i, j), var in x.items():
            var.setInitialValue(1 if (i, j) in arcos else 0)
        ta = 0.0
        w[0].setInitialValue(0)
        for k in range(1, len(inicial) - 1):
            i, j = inicial[k - 1], inicial[k]
            ta = max(ta + (pontos[i]["s"] if k > 1 else 0) + tempo[i][j], pontos[j]["a"])
            w[j].setInitialValue(ta)
    m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, warmStart=usar_inicio))
    dt = time.perf_counter() - t0

    if pulp.LpStatus[m.status] == "Infeasible":
        return None, dt, "Inviável"

    # Reconstrução da rota, validando que é um único ciclo com todos os nós.
    rota, atual = [0], 0
    for _ in range(N):
        prox = [j for j in V if j != atual
                and pulp.value(x[(atual, j)]) is not None
                and pulp.value(x[(atual, j)]) > 0.5]
        if not prox:
            break
        atual = prox[0]
        rota.append(atual)
        if atual == 0:
            break
    if len(rota) != N + 1 or sorted(rota[:-1]) != list(range(N)) or rota[-1] != 0:
        return None, dt, "Sem solução"

    status = "Ótimo" if m.sol_status == pulp.LpSolutionOptimal else "Incumbente"
    return rota, dt, status


# --------------------------------------------------------------------------
# Execução de uma instância (usada em paralelo)
# --------------------------------------------------------------------------
def rodar_instancia(args):
    n, seed, time_limit = args
    pontos, dist, tempo, t_max = gerar_instancia(n, seed)
    out = {"n": n, "seed": seed, "t_max": t_max}

    for nome, rota in (("cad", rota_ordem_cadastro(pontos)),
                       ("cron", rota_ordem_cronologica(pontos))):
        d, t, v, _ = avaliar_rota(rota, pontos, dist, tempo, t_max)
        out[f"{nome}_dist"], out[f"{nome}_tempo"], out[f"{nome}_viol"] = d, t, v

    rota_h, th = heuristica_nn_2opt(pontos, dist, tempo, t_max)
    d, t, v, _ = avaliar_rota(rota_h, pontos, dist, tempo, t_max)
    out.update(heur_dist=d, heur_tempo=t, heur_viol=v, heur_exec=th, heur_rota=rota_h)

    inicial = rota_h if v == 0 else None  # só usa a heurística se for viável
    out["milp_com_partida"] = inicial is not None
    rota_m, tm, status = resolver_milp(pontos, dist, tempo, t_max, time_limit, inicial)
    out.update(milp_status=status, milp_exec=tm, milp_rota=rota_m)
    if rota_m is not None:
        d, t, v, _ = avaliar_rota(rota_m, pontos, dist, tempo, t_max)
        out.update(milp_dist=d, milp_tempo=t, milp_viol=v)
    else:
        out.update(milp_dist=None, milp_tempo=None, milp_viol=None)
    return out


# --------------------------------------------------------------------------
# Figura
# --------------------------------------------------------------------------
def plotar_comparacao(pontos, rota_base, rota_otima, arquivo="comparacao_rotas.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    titulos = ["Rota não otimizada (ordem de cadastro)", "Rota otimizada (MILP exato)"]
    for ax, rota, titulo, cor in zip(axes, [rota_base, rota_otima], titulos,
                                     ["#d62728", "#1f77b4"]):
        ax.plot([pontos[i]["lon"] for i in rota], [pontos[i]["lat"] for i in rota],
                color=cor, linewidth=2, alpha=0.8, zorder=1)
        ax.scatter([p["lon"] for p in pontos[1:]], [p["lat"] for p in pontos[1:]],
                   c="#2ca02c", s=70, zorder=2, label="Clientes")
        ax.scatter([pontos[0]["lon"]], [pontos[0]["lat"]], c="#000000", marker="s",
                   s=110, zorder=3, label="Depósito (0)")
        for p in pontos:
            ax.annotate(str(p["id"]), (p["lon"], p["lat"]), textcoords="offset points",
                        xytext=(5, 5), fontsize=9, fontweight="bold")
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(arquivo, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------
# Principal
# --------------------------------------------------------------------------
def media_dp(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"media": st.mean(xs), "dp": st.stdev(xs) if len(xs) > 1 else 0.0, "k": len(xs)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="teste curto")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    TL_REF, TL_SEEDS, TL_ESC = (20, 10, 15) if args.rapido else (120, 30, 60)
    SEEDS = list(range(1, 4 if args.rapido else 11))
    NS_SEEDS = [8, 12] if args.rapido else [8, 12, 15]
    NS_ESC = [8, 12, 15] if args.rapido else [8, 12, 15, 25, 40]

    resultados = {"parametros": dict(T_MAX_BASE=T_MAX_BASE, VELOCIDADE_KMH=VELOCIDADE_KMH,
                                     TORTUOSIDADE=TORTUOSIDADE, TL_REF=TL_REF,
                                     TL_SEEDS=TL_SEEDS, TL_ESC=TL_ESC)}

    # ---- Experimento 1: instância de referência (n = 12, seed 42) ----
    print("== Experimento 1: instância de referência (n=12, seed=42) ==")
    ref = rodar_instancia((12, 42, TL_REF))
    pontos, dist, tempo, t_max = gerar_instancia(12, 42)
    resultados["referencia"] = ref
    resultados["tabela2"] = [
        {k: (round(p[k], 5) if k in ("lat", "lon") else p[k]) for k in ("id", "lat", "lon", "a", "b", "s")}
        for p in pontos[:5]
    ]
    for chave, nome in (("cad", "Ordem de cadastro"), ("cron", "Ordem cronológica"),
                        ("heur", "NN-TW + 2-opt"), ("milp", f"MILP ({ref['milp_status']})")):
        d, t, v = ref[f"{chave}_dist"], ref[f"{chave}_tempo"], ref[f"{chave}_viol"]
        print(f"{nome:28s} {d:7.2f} km | {t:7.1f} min | violações: {v}")
    print(f"tempo MILP: {ref['milp_exec']:.2f}s | tempo heurística: {ref['heur_exec']:.4f}s")
    if ref["milp_rota"]:
        plotar_comparacao(pontos, rota_ordem_cadastro(pontos), ref["milp_rota"])
        print("Figura salva em comparacao_rotas.png")

    # ---- Experimento 2: várias seeds ----
    print("\n== Experimento 2: múltiplas instâncias aleatórias ==")
    tarefas = [(n, s, TL_SEEDS) for n in NS_SEEDS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        brutos = list(ex.map(rodar_instancia, tarefas))
    resultados["seeds_brutos"] = brutos

    resumo = {}
    for n in NS_SEEDS:
        rs = [r for r in brutos if r["n"] == n]
        viaveis = [r for r in rs if r["milp_status"] in ("Ótimo", "Incumbente") and r["milp_viol"] == 0]
        otimas = [r for r in viaveis if r["milp_status"] == "Ótimo"]
        gaps = [(r["heur_dist"] - r["milp_dist"]) / r["milp_dist"] * 100
                for r in otimas if r["heur_viol"] == 0]
        red_cad = [(r["cad_dist"] - r["milp_dist"]) / r["cad_dist"] * 100 for r in viaveis]
        red_cron = [(r["cron_dist"] - r["milp_dist"]) / r["cron_dist"] * 100 for r in viaveis]
        resumo[n] = {
            "instancias": len(rs),
            "inviaveis": sum(r["milp_status"] == "Inviável" for r in rs),
            "otimas": len(otimas),
            "incumbentes": sum(r["milp_status"] == "Incumbente" for r in rs),
            "sem_solucao": sum(r["milp_status"] == "Sem solução" for r in rs),
            "viol_cad": media_dp([r["cad_viol"] for r in viaveis]),
            "viol_cron": media_dp([r["cron_viol"] for r in viaveis]),
            "heur_viaveis": sum(r["heur_viol"] == 0 for r in viaveis),
            "dist_cad": media_dp([r["cad_dist"] for r in viaveis]),
            "dist_cron": media_dp([r["cron_dist"] for r in viaveis]),
            "dist_heur": media_dp([r["heur_dist"] for r in viaveis]),
            "dist_milp": media_dp([r["milp_dist"] for r in viaveis]),
            "t_milp": media_dp([r["milp_exec"] for r in viaveis]),
            "gap_heur": media_dp(gaps),
            "red_cad": media_dp(red_cad),
            "red_cron": media_dp(red_cron),
        }
        print(n, json.dumps(resumo[n], ensure_ascii=False))
    resultados["seeds_resumo"] = resumo

    # ---- Experimento 3: escalabilidade (seed 42) ----
    print("\n== Experimento 3: escalabilidade (seed=42) ==")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        esc = list(ex.map(rodar_instancia, [(n, 42, TL_ESC) for n in NS_ESC]))
    resultados["escalabilidade"] = esc
    for r in esc:
        md = "-" if r["milp_dist"] is None else f"{r['milp_dist']:.2f}"
        print(f"n={r['n']:>2} | MILP {r['milp_status']:<11} {r['milp_exec']:6.2f}s {md:>7} km "
              f"| heur {r['heur_exec']:.4f}s {r['heur_dist']:.2f} km viol={r['heur_viol']} "
              f"| cad viol={r['cad_viol']}")

    # rotas não são serializadas de forma problemática: são listas de int
    with open("resultados.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=1, default=float)
    print("\nresultados.json salvo.")
