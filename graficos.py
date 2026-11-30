# -*- coding: utf-8 -*-
"""
Gera os 8 gráficos do artigo a partir de resultados.json e extras.json.

    pip install "pulp==2.9.0" numpy matplotlib
    python vrptw_simulacao.py            # gera resultados.json (e comparacao_rotas.png)
    python experimentos_extras.py        # gera extras.json (gráficos 6 e 8)
    python graficos.py                   # gera graficos/grafico1_...png até grafico8_...png

Os gráficos 1 a 5 e 7 só leem resultados.json; os gráficos 6 e 8 leem extras.json.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import vrptw_simulacao as V

SAIDA = "graficos"
os.makedirs(SAIDA, exist_ok=True)

# Paleta categórica (validada): azul, laranja, verde-água, amarelo, magenta, violeta
AZUL, LARANJA, VERDE, AMARELO, MAGENTA, VIOLETA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
VERMELHO = "#ec4647"
TXT, TXT2, GRADE = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "axes.titlecolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
    "font.family": "DejaVu Sans",
})

R = json.load(open("resultados.json", encoding="utf-8"))
EXTRAS = json.load(open("extras.json", encoding="utf-8")) if os.path.exists("extras.json") else None
ESC = {e["n"]: e for e in R["escalabilidade"]}
SEEDS = R["seeds_brutos"]
NS_SEEDS = [8, 12, 15]


def salvar(fig, nome):
    caminho = os.path.join(SAIDA, nome)
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("salvo:", caminho)


def estilo_leg(ax, **kw):
    return ax.legend(**kw)


# --------------------------------------------------------------------------
# 1. Crescimento do espaço de busca
# --------------------------------------------------------------------------
def grafico1():
    n = np.arange(1, 31)
    fat = np.array([math.factorial(int(k)) for k in n], dtype=float)
    hk = n.astype(float) ** 2 * 2.0 ** n
    seg_fat, seg_hk = fat / 1e9, hk / 1e9  # tempo a 10^9 operações/s

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(n, seg_fat, color=LARANJA, marker="o", ms=4, label=r"Enumeração exaustiva  $n!$")
    ax.plot(n, seg_hk, color=AZUL, marker="s", ms=4, ls="--", label=r"Programação dinâmica (Held–Karp)  $n^2 2^n$")
    ax.set_yscale("log")
    refs = [(1, "1 segundo"), (3600, "1 hora"), (86400 * 365, "1 ano"), (4.4e17, "idade do universo")]
    for y, rot in refs:
        ax.axhline(y, color="#9c9c9c", lw=0.8, ls=":")
        ax.text(1.2, y * 1.6, rot, fontsize=8.5, color=TXT2, va="bottom")
    ax.set_xlabel("Número de clientes $n$")
    ax.set_ylabel("Tempo estimado (s), a $10^9$ operações/s")
    ax.set_xlim(1, 30)
    ax.set_ylim(1e-10, 1e34)
    ax.set_yticks([10.0 ** k for k in range(-9, 34, 6)])
    estilo_leg(ax, loc="upper left", bbox_to_anchor=(0.0, 0.86))
    salvar(fig, "grafico1_espaco_de_busca.png")


# --------------------------------------------------------------------------
# 2. Tempo de execução x n
# --------------------------------------------------------------------------
def grafico2():
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ns = sorted(ESC)
    # pontos individuais das sementes (dispersão)
    rng = np.random.default_rng(0)
    for n in NS_SEEDS:
        ts = [b["milp_exec"] for b in SEEDS if b["n"] == n]
        th = [b["heur_exec"] for b in SEEDS if b["n"] == n]
        ax.scatter(n + rng.uniform(-0.25, 0.25, len(ts)), ts, s=16, color=AZUL, alpha=0.30, zorder=2)
        ax.scatter(n + rng.uniform(-0.25, 0.25, len(th)), th, s=16, color=LARANJA, alpha=0.30, zorder=2)
    # instância de referência (semente 42)
    tm = [ESC[n]["milp_exec"] for n in ns]
    th = [ESC[n]["heur_exec"] for n in ns]
    ax.plot(ns, tm, color=AZUL, marker="o", label="MILP exato (CBC) – semente 42", zorder=3)
    ax.plot(ns, th, color=LARANJA, marker="s", label="Heurística NN-TW + 2-opt – semente 42", zorder=3)
    for n in ns:  # marcador vazado quando o limite de tempo foi atingido
        if ESC[n]["milp_status"] != "Ótimo":
            ax.plot(n, ESC[n]["milp_exec"], marker="o", ms=7, mfc="white", mec=AZUL, mew=2, zorder=4)
    ax.axhline(R["parametros"]["TL_ESC"], color=VERMELHO, lw=1, ls="--")
    ax.text(8.0, R["parametros"]["TL_ESC"] * 1.15, f"limite de tempo do solver ({R['parametros']['TL_ESC']} s)",
            fontsize=8.5, color=TXT2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlabel("Número de clientes $n$")
    ax.set_ylabel("Tempo de execução (s)")
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=AZUL, mew=2, label="MILP parou no limite de tempo"))
    h.append(plt.Line2D([], [], marker="o", ls="", color="#9c9c9c", alpha=0.5, ms=5, label="10 sementes (pontos claros)"))
    ax.legend(handles=h, loc="lower right", fontsize=8.5)
    salvar(fig, "grafico2_tempo_de_execucao.png")


# --------------------------------------------------------------------------
# 3. Distância x n
# --------------------------------------------------------------------------
def grafico3():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    estr = [("cad", "Ordem de cadastro", VERMELHO, "o", "-"), ("cron", "Ordem cronológica", AMARELO, "^", "-"),
            ("heur", "Heurística NN-TW + 2-opt", LARANJA, "s", "--"), ("milp", "MILP (CBC)", AZUL, "D", "-")]
    ns = sorted(ESC)
    for k, nome, cor, mk, ls in estr:
        a1.plot(ns, [ESC[n][f"{k}_dist"] for n in ns], color=cor, marker=mk, ls=ls, label=nome, zorder=3)
    for n in ns:
        if ESC[n]["milp_status"] != "Ótimo":
            a1.plot(n, ESC[n]["milp_dist"], marker="D", ms=7, mfc="white", mec=AZUL, mew=2, zorder=4)
    a1.set_xticks(ns)
    a1.set_xlabel("Número de clientes $n$")
    a1.set_ylabel("Distância total (km)")
    a1.set_title("(a) Instância de referência (semente 42)", loc="left")
    h, l = a1.get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="D", ls="", mfc="white", mec=AZUL, mew=2, label="MILP sem prova de ótimo"))
    a1.legend(handles=h, fontsize=8.5, loc="upper left")

    S = R["seeds_resumo"]
    for k, nome, cor, mk, ls in estr:
        m = [S[str(n)][f"dist_{k}"]["media"] for n in NS_SEEDS]
        dp = [S[str(n)][f"dist_{k}"]["dp"] for n in NS_SEEDS]
        a2.errorbar(NS_SEEDS, m, yerr=dp, color=cor, marker=mk, ls=ls, capsize=3, label=nome, zorder=3)
    a2.set_xticks(NS_SEEDS)
    a2.set_xlabel("Número de clientes $n$")
    a2.set_ylabel("Distância total (km)")
    a2.set_title("(b) Média ± desvio padrão (10 sementes)", loc="left")
    a2.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    salvar(fig, "grafico3_distancia_vs_n.png")


# --------------------------------------------------------------------------
# 4. Redução percentual x n
# --------------------------------------------------------------------------
def grafico4():
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    S = R["seeds_resumo"]
    for chave, nome, cor, mk in (("red_cad", "vs. ordem de cadastro", VERMELHO, "o"),
                                 ("red_cron", "vs. ordem cronológica", AMARELO, "^")):
        m = [S[str(n)][chave]["media"] for n in NS_SEEDS]
        dp = [S[str(n)][chave]["dp"] for n in NS_SEEDS]
        ax.errorbar(NS_SEEDS, m, yerr=dp, color=cor, marker=mk, capsize=3, label=f"Rota ótima {nome} (média ± dp, 10 sementes)", zorder=3)
    # n = 25 e 40: semente única, solução incumbente (sem prova de ótimo)
    nx = [25, 40]
    for k, nome, cor, mk in (("cad", "cadastro", VERMELHO, "o"), ("cron", "cronológica", AMARELO, "^")):
        ys = [(ESC[n][f"{k}_dist"] - ESC[n]["milp_dist"]) / ESC[n][f"{k}_dist"] * 100 for n in nx]
        ax.plot(nx, ys, color=cor, marker=mk, mfc="white", mew=2, ls=":", zorder=3)
    ax.plot([], [], marker="o", mfc="white", mec="#666666", mew=2, ls=":", color="#666666",
            label="n = 25 e 40: semente 42, solução incumbente")
    ax.set_xlabel("Número de clientes $n$")
    ax.set_ylabel("Redução de distância (%)")
    ax.set_xticks([8, 12, 15, 25, 40])
    ax.set_ylim(0, 80)
    ax.legend(fontsize=8.5, loc="lower right")
    salvar(fig, "grafico4_reducao_vs_n.png")


# --------------------------------------------------------------------------
# 5. Viabilidade x n
# --------------------------------------------------------------------------
def grafico5():
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    frac = lambda f: [100 * sum(f(b) for b in SEEDS if b["n"] == n) / sum(1 for b in SEEDS if b["n"] == n) for n in NS_SEEDS]
    series = [
        ("MILP encontrou rota viável", frac(lambda b: b["milp_status"] in ("Ótimo", "Incumbente")), AZUL, "D", "-"),
        ("Heurística NN-TW + 2-opt", frac(lambda b: b["heur_viol"] == 0), LARANJA, "s", "--"),
        ("Ordem cronológica", frac(lambda b: b["cron_viol"] == 0), AMARELO, "^", "-"),
        ("Ordem de cadastro", frac(lambda b: b["cad_viol"] == 0), VERMELHO, "o", "-"),
    ]
    for nome, ys, cor, mk, ls in series:
        ax.plot(NS_SEEDS, ys, color=cor, marker=mk, ls=ls, label=nome, zorder=3)
    ax.set_xticks(NS_SEEDS)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Número de clientes $n$")
    ax.set_ylabel("Instâncias com rota viável (%)")
    ax.legend(fontsize=8.5, loc="upper right")
    salvar(fig, "grafico5_viabilidade_vs_n.png")


# --------------------------------------------------------------------------
# 6. Convergência do MILP no tempo
# --------------------------------------------------------------------------
def grafico6():
    if not EXTRAS:
        print("extras.json ausente: gráfico 6 não gerado"); return
    conv = EXTRAS["convergencia"]
    fig, axes = plt.subplots(1, len(conv), figsize=(5.6 * len(conv), 4.4), squeeze=False)
    for ax, c in zip(axes[0], conv):
        tf = c["t_total"]
        inc = sorted(c["incumbente"])
        # curva em degraus da melhor solução, começando na heurística (ponto de partida) em t = 0
        ts, ys = [0.0], [c["heur_dist"]]
        for t, v in inc:
            if v < ys[-1] - 1e-9:
                ts.append(t); ys.append(v)
        ts.append(tf); ys.append(ys[-1])
        ax.step(ts, ys, where="post", color=AZUL, label="Melhor solução (incumbente)", zorder=3)
        lim = sorted(c["limitante"])
        if lim:
            tl = [0.0] + [t for t, _ in lim] + [tf]
            yl = [lim[0][1]] + [v for _, v in lim] + [c["milp_dist"] if c["status"] == "Ótimo" else lim[-1][1]]
            ax.step(tl, yl, where="post", color=LARANJA, ls="--", label="Limitante inferior", zorder=3)
        elif c["status"] == "Ótimo":
            ax.plot([tf, tf], [ys[-1], ys[-1]], marker="o", color=LARANJA)
        ax.axhline(c["heur_dist"], color="#9c9c9c", ls=":", lw=1)
        ax.text(tf * 0.02, c["heur_dist"], "heurística (ponto de partida)", ha="left", va="bottom", fontsize=8.5, color=TXT2)
        if c["status"] == "Ótimo":
            ax.plot(tf, c["milp_dist"], marker="*", ms=14, color=VERDE, zorder=5, label="Ótimo comprovado")
        ax.set_xlabel("Tempo de execução (s)")
        ax.set_ylabel("Distância (km)")
        ax.set_title(f"$n = {c['n']}$ (semente {c['seed']})", loc="left")
        ax.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    salvar(fig, "grafico6_convergencia_milp.png")


# --------------------------------------------------------------------------
# 7. Cronograma da rota (Gantt)
# --------------------------------------------------------------------------
def cronograma(rota, pontos, dist, tempo):
    """Lista (cliente, chegada, início, fim, a, b, viola) na ordem de visita."""
    ev, atual = [], 0.0
    for k in range(len(rota) - 2):
        i, j = rota[k], rota[k + 1]
        cheg = atual + tempo[i][j]
        ini = max(cheg, pontos[j]["a"])
        fim = ini + pontos[j]["s"]
        ev.append((j, cheg, ini, fim, pontos[j]["a"], pontos[j]["b"], cheg > pontos[j]["b"] + 1e-9))
        atual = fim
    volta = atual + tempo[rota[-2]][0]
    return ev, volta


def hora(m):
    t = 480 + m
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def grafico7():
    ref = R["referencia"]
    pontos, dist, tempo, t_max = V.gerar_instancia(12, 42)
    rotas = [("Ordem de cadastro (rota não otimizada)", V.rota_ordem_cadastro(pontos)),
             ("Rota ótima (MILP exato)", ref["milp_rota"])]
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.5), sharex=True)
    xmax = 0
    for ax, (titulo, rota) in zip(axes, rotas):
        ev, volta = cronograma(rota, pontos, dist, tempo)
        xmax = max(xmax, volta)
        nviol = sum(e[6] for e in ev) + (1 if volta > t_max + 1e-9 else 0)
        for y, (j, cheg, ini, fim, a, b, viol) in enumerate(ev):
            ax.barh(y, b - a, left=a, height=0.62, color="#e9eef7", edgecolor="#b8c6e0", lw=0.8, zorder=1)
            if ini > cheg:  # espera
                ax.barh(y, ini - cheg, left=cheg, height=0.30, color="#c9c9c9", hatch="////", edgecolor="#8a8a8a", lw=0.0, zorder=2)
            ax.barh(y, fim - ini, left=ini, height=0.46, color=VERMELHO if viol else AZUL, zorder=3)
            if viol:
                ax.text(fim + 6, y, f"+{cheg - b:.0f} min após o fim da janela", va="center", fontsize=8, color=VERMELHO)
        ax.set_yticks(range(len(ev)))
        ax.set_yticklabels([f"Cliente {e[0]}" for e in ev], fontsize=9)
        ax.invert_yaxis()
        ax.axvline(t_max, color="#666666", lw=1, ls="--")
        ax.set_title(f"{titulo} — {nviol} violações; retorno ao depósito às {hora(volta)}", loc="left")
        ax.grid(axis="y", visible=False)
    ticks = list(range(0, int(max(xmax, t_max)) + 60, 60))
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([hora(t) for t in ticks])
    axes[1].set_xlim(0, max(xmax, t_max) + 180)
    axes[1].set_xlabel("Horário do dia (a linha tracejada marca o fim da jornada, 18:00)")
    h = [plt.Rectangle((0, 0), 1, 1, color="#e9eef7", ec="#b8c6e0"), plt.Rectangle((0, 0), 1, 1, color=AZUL),
         plt.Rectangle((0, 0), 1, 1, color="#c9c9c9", hatch="////", ec="#8a8a8a"), plt.Rectangle((0, 0), 1, 1, color=VERMELHO)]
    fig.legend(h, ["Janela de atendimento", "Reunião", "Espera pela abertura da janela", "Reunião com janela violada"],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    salvar(fig, "grafico7_cronograma_gantt.png")


# --------------------------------------------------------------------------
# 8. Sensibilidade (velocidade e tortuosidade)
# --------------------------------------------------------------------------
def grafico8():
    if not EXTRAS:
        print("extras.json ausente: gráfico 8 não gerado"); return
    S = EXTRAS["sensibilidade"]
    cfg = EXTRAS["sens_cfg"]
    seeds = cfg["seeds"]
    ok = lambda r: r["status"] in ("Ótimo", "Incumbente") and r["viol"] == 0
    fmt = lambda v: f"{v:g}"

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, (chave, valores, xl, nome) in enumerate([
        ("v", cfg["vels"], "Velocidade média (km/h)", "velocidade média"),
        ("tort", cfg["torts"], "Fator de tortuosidade $\\tau$", "tortuosidade"),
    ]):
        # a outra grandeza fica no valor-base (tortuosidade 1,30 ou velocidade 25 km/h)
        sel = [r for r in S if (r["tort"] == 1.30 if chave == "v" else r["v"] == 25.0)]
        achar = lambda s_, v: next((r for r in sel if r["seed"] == s_ and r[chave] == v), None)

        # linha 1: fração de instâncias com rota viável
        ax = axes[0][col]
        frac = [100 * sum(1 for s_ in seeds if (achar(s_, v) and ok(achar(s_, v)))) / len(seeds) for v in valores]
        ax.bar(range(len(valores)), frac, color=AZUL, width=0.6, zorder=3)
        for x, f in enumerate(frac):
            ax.text(x, f + 2, f"{f:.0f}%", ha="center", fontsize=8.5, color=TXT2)
        ax.set_xticks(range(len(valores))); ax.set_xticklabels([fmt(v) for v in valores])
        ax.set_ylim(0, 112)
        ax.set_ylabel("Instâncias com rota viável (%)")
        ax.set_xlabel(xl)
        ax.set_title(f"({'ab'[col]}) Viabilidade × {nome}", loc="left")
        ax.grid(axis="x", visible=False)

        # linha 2: distância ótima. Cinza = cada semente; azul = média pareada
        ax = axes[1][col]
        base = [i for i, f in enumerate(frac) if f >= 50]          # valores com viabilidade >= 50%
        comuns = [s_ for s_ in seeds if all(achar(s_, valores[i]) and ok(achar(s_, valores[i])) for i in base)]
        for s_ in seeds:
            ys = [achar(s_, v)["dist"] if (achar(s_, v) and ok(achar(s_, v))) else np.nan for v in valores]
            ax.plot(range(len(valores)), ys, color="#bdbdbd", lw=1, marker="o", ms=3, zorder=2)
        if comuns:
            M = np.array([[achar(s_, valores[i])["dist"] for i in base] for s_ in comuns])
            ax.plot(base, M.mean(axis=0), color=AZUL, marker="o", zorder=3,
                    label=f"média pareada ({len(comuns)} instâncias)")
            ax.plot([], [], color="#bdbdbd", marker="o", ms=3, label="cada semente")
            ax.legend(fontsize=8.5, loc="upper right" if chave == "v" else "upper left")
        ax.set_xticks(range(len(valores))); ax.set_xticklabels([fmt(v) for v in valores])
        ax.set_xlabel(xl)
        ax.set_ylabel("Distância ótima (km)")
        ax.set_title(f"({'cd'[col]}) Distância ótima × {nome}", loc="left")
    fig.suptitle(f"Sensibilidade do modelo exato ($n = {cfg['n']}$, {len(seeds)} sementes)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    salvar(fig, "grafico8_sensibilidade.png")


if __name__ == "__main__":
    for f in (grafico1, grafico2, grafico3, grafico4, grafico5, grafico6, grafico7, grafico8):
        f()
