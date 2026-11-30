# -*- coding: utf-8 -*-
"""
Experimentos extras do artigo (gráficos 6 e 8). Requer vrptw_simulacao.py na mesma pasta.

    python experimentos_extras.py            # completo (alguns minutos)
    python experimentos_extras.py --rapido   # teste curto

Saída: extras.json
"""
import argparse, json, re
from concurrent.futures import ProcessPoolExecutor
import vrptw_simulacao as V


def parse_log(caminho):
    """Extrai do log do CBC a melhor solução (incumbente) e o limitante inferior ao longo do tempo."""
    inc, lim = [], []
    for linha in open(caminho, encoding="utf-8", errors="ignore"):
        m = re.search(r"Integer solution of ([\d.e+-]+) .*\(([\d.]+) seconds\)", linha)
        if m:
            inc.append((float(m.group(2)), float(m.group(1))))
        m = re.search(r"([\d.e+-]+) best solution, best possible ([\d.e+-]+) \(([\d.]+) seconds\)", linha)
        if m:
            inc.append((float(m.group(3)), float(m.group(1))))
            lim.append((float(m.group(3)), float(m.group(2))))
        m = re.search(r"Objective value:\s+([\d.e+-]+)", linha)
    return inc, lim


def convergencia(args):
    n, seed, tl = args
    pontos, dist, tempo, t_max = V.gerar_instancia(n, seed)
    rota_h, th = V.heuristica_nn_2opt(pontos, dist, tempo, t_max)
    d_h, _, v_h, _ = V.avaliar_rota(rota_h, pontos, dist, tempo, t_max)
    log = f"cbc_n{n}_s{seed}.log"
    rota, dt, status = V.resolver_milp(pontos, dist, tempo, t_max, tl,
                                       rota_h if v_h == 0 else None, log_path=log)
    inc, lim = parse_log(log)
    d_m = V.avaliar_rota(rota, pontos, dist, tempo, t_max)[0] if rota else None
    return dict(n=n, seed=seed, status=status, t_total=dt, heur_dist=d_h, heur_viol=v_h,
                milp_dist=d_m, incumbente=inc, limitante=lim, time_limit=tl)


def sens(args):
    n, seed, v, tort, tl = args
    pontos, dist, tempo, t_max = V.gerar_instancia(n, seed, velocidade_kmh=v, tortuosidade=tort)
    rota, dt, status = V.resolver_milp(pontos, dist, tempo, t_max, tl)
    d = V.avaliar_rota(rota, pontos, dist, tempo, t_max) if rota else None
    return dict(n=n, seed=seed, v=v, tort=tort, status=status, t_exec=dt,
                dist=d[0] if d else None, tempo_viagem=d[1] if d else None,
                viol=d[2] if d else None, fim=d[3] if d else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    rapido = a.rapido
    out = {}

    print("== Convergência do MILP ==")
    cfg = [(12, 42, 30), (15, 42, 90)] if not rapido else [(12, 42, 10)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        out["convergencia"] = list(ex.map(convergencia, cfg))
    for c in out["convergencia"]:
        print(c["n"], c["status"], round(c["t_total"], 1), len(c["incumbente"]), len(c["limitante"]))

    print("== Sensibilidade (velocidade e tortuosidade) ==")
    N, TL = (10, 30) if not rapido else (8, 10)
    seeds = range(1, 9) if not rapido else range(1, 3)
    vels = [10, 15, 20, 25, 30, 40]
    torts = [1.0, 1.15, 1.30, 1.50, 1.70]
    tarefas = [(N, s, v, 1.30, TL) for s in seeds for v in vels] + \
              [(N, s, 25.0, t, TL) for s in seeds for t in torts if t != 1.30]
    with ProcessPoolExecutor(max_workers=2) as ex:
        out["sensibilidade"] = list(ex.map(sens, tarefas))
    out["sens_cfg"] = dict(n=N, seeds=list(seeds), vels=vels, torts=torts, tl=TL)
    json.dump(out, open("extras.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("extras.json salvo.")
