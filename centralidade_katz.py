import json
import sys
import numpy as np
import pandas as pd
from grafo_biologico import GrafoBiologico, TipoInteracao


def matriz_influencias(g, params):
    p = dict(g.parametros)
    p.update(params)
    vertices = g.vertices
    ordem = {v: i for i, v in enumerate(vertices)}
    Matriz = np.zeros((len(vertices), len(vertices)))

    for influencia in g.influencias():
        aresta = influencia.aresta
        if aresta.tipo is TipoInteracao.DIFERENCIACAO and influencia.alvo == aresta.origem:
            continue                                    
        Matriz[ordem[influencia.fonte], ordem[influencia.alvo]] += influencia.sinal * p.get(aresta.rate, 1.0)

    return Matriz, vertices


def katz_calculo(Matriz, vertices, alfa_frac=0.5):
    numero_vertices = len(vertices)
    Identidade = np.eye(numero_vertices)
    auto_influencias = np.diag(Matriz).copy()          #
    Matriz = Matriz - np.diag(auto_influencias)

    rho = max(abs(np.linalg.eigvals(np.abs(Matriz))))
    alfa = alfa_frac / rho if rho > 0 else 1.0

    K_abs = np.linalg.inv(Identidade - alfa * np.abs(Matriz)) - Identidade    
    K_liq = np.linalg.inv(Identidade - alfa * Matriz) - Identidade            
    K_pos = (K_abs + K_liq) / 2
    K_neg = (K_abs - K_liq) / 2

    loop_pos, loop_neg = np.diag(K_pos), np.diag(K_neg)  
    K_pos, K_neg, K_abs = K_pos * (1 - Identidade), K_neg * (1 - Identidade), K_abs * (1 - Identidade)

    df = pd.DataFrame({
        "Ativa":  K_pos.sum(axis=1),
        "Inibe":  K_neg.sum(axis=1),
        "Total":  K_abs.sum(axis=1),
        "Recebe": K_abs.sum(axis=0),
        "Loop+":  loop_pos,
        "Loop-":  loop_neg,
        "Auto":   auto_influencias,
    }, index=vertices)
    
    return df.sort_values("Total", ascending=False)


def primeiro(serie):
    if serie.max() < 00000.1:
        return "ninguém (0)"
    
    return " = ".join(serie[np.isclose(serie, serie.max())].index)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        dados = json.load(f)
    params = {}
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as f:
            extra = json.load(f)
        
        params = extra.get("parametros", extra)

    grafos = dados if isinstance(dados, list) else [dados]
    for k, d in enumerate(grafos, start=1):
        grafo = GrafoBiologico.from_dict(d)
        Matriz, vertices = matriz_influencias(grafo, params)
        df = katz_calculo(Matriz, vertices)

        print(f"---------------- {grafo.nome} ----------------")
        print(df.round(2).to_string())
        print(f"\nMais influente: {primeiro(df['Total'])}")
        print(f"Mais sensível: {primeiro(df['Recebe'])}")
        print(f"Mais ativador:  {primeiro(df['Ativa'])}")
        print(f"Mais inibidor:  {primeiro(df['Inibe'])}")