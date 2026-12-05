"""Análise estrutural do GrafoBiologico.
Usa apenas g.vertices e g.influencias() do arquivo grafo_biologico.py. 
Uso: python analise.py grafo.json
"""
from __future__ import annotations


def adjacencia(g) -> dict[str, set[tuple[str, int]]]:
    """fonte -> {(alvo, sinal)}, já incluindo Pos, Neg e consumo."""
    adj = {v: set() for v in g.vertices}
    """Uso de Dictionary Comprehension, cira-se um dicionário rapidamente a partir de um laço.
        Para cada vértice em g.vertices, adj[v] = set()"""
    for inf in g.influencias():
        adj[inf.fonte].add((inf.alvo, inf.sinal))
    return adj

"""Cada elemento inf contém informações sobre uma influência, que são:
fonte
alvo
sinal
via
aresta
"""


def alcancaveis(adj, origem: str) -> set[str]:
    """Quem é afetado (direta ou indiretamente) por 'origem'.
        Uso do algoritmo DFS (depth-first search)"""

    """Recebe como parâmetros:
        Adj: estrutura de adjacência
        Origem: vértice a partir do qual queremos iniciar a busca"""
    
    vistos, pilha = set(), [origem]
    while pilha:
        u = pilha.pop()
        for v, _ in adj[u]:
            if v not in vistos:
                vistos.add(v)
                pilha.append(v)
    return vistos


def ciclos(adj) -> list[tuple[list[tuple[str, int]], int]]:
    """Todos os ciclos simples. Cada um: ([(vértice, sinal da aresta que sai)], produto).

    Cada ciclo é contado uma vez, a partir do seu vértice de menor índice.
    Custo exponencial no pior caso, aceitável para redes pequenas.
    """
    ordem = {v: i for i, v in enumerate(adj)}
    achados = []

    def dfs(inicio, u, caminho, visitados, produto):
        for v, s in sorted(adj[u]):
            if v == inicio:
                achados.append((caminho + [(u, s)], produto * s))
            elif v not in visitados and ordem[v] > ordem[inicio]:
                dfs(inicio, v, caminho + [(u, s)], visitados | {v}, produto * s)

    for v in adj:
        dfs(v, v, [], {v}, 1)
    return achados

def caminhos(adj, origem: str, destino: str) -> list[list[tuple[str, int, str]]]:
    """Todos os caminhos simples de 'origem' a 'destino'.

    Cada caminho é uma lista de arestas (fonte, sinal, alvo). Se origem == destino,
    devolve os ciclos que passam pelo vértice. Custo exponencial no pior caso.
    """
    for v in (origem, destino):
        if v not in adj:
            raise ValueError(f"Vértice {v!r} não existe.")
    achados = []

    def dfs(u, caminho, visitados):
        for v, s in sorted(adj[u]):
            passo = caminho + [(u, s, v)]
            if v == destino:
                achados.append(passo)
            elif v not in visitados:
                dfs(v, passo, visitados | {v})

    dfs(origem, [], {origem})
    return achados


def sinal_final(caminho) -> int:
    """Sinal da última aresta."""
    return caminho[-1][1]


def sinal_liquido(caminho) -> int:
    """Produto dos sinais: efeito resultante da origem sobre o destino."""
    produto = 1
    for _, s, _ in caminho:
        produto *= s
    return produto


def formatar_caminho(caminho) -> str:
    txt = caminho[0][0]
    for _, s, v in caminho:
        txt += f" -({'+' if s > 0 else '-'})-> {v}"
    return txt


def componentes_fortemente_conexas(adj) -> list[list[str]]:
    """Fiz o uso do Algoritmo de Tarjan, O(V + E).

    Em cada componente, todo vértice alcança todos os outros. 
    A ordem de saída das componentes é: as que não afetam as demais aparecem primeiro,
    sendo esta a ordem topológica reversa.
    """
    indice, menor = {}, {}
    pilha, na_pilha, componentes = [], set(), []

    def visitar(u):
        indice[u] = menor[u] = len(indice)
        pilha.append(u)
        na_pilha.add(u)
        for v, _ in sorted(adj[u]):
            if v not in indice:
                visitar(v)
                menor[u] = min(menor[u], menor[v])
            elif v in na_pilha:
                menor[u] = min(menor[u], indice[v])
        if menor[u] == indice[u]:  # u é a raiz de uma componente
            comp = []
            while True:
                w = pilha.pop()
                na_pilha.remove(w)
                comp.append(w)
                if w == u:
                    break
            componentes.append(sorted(comp))

    for u in adj:
        if u not in indice:
            visitar(u)
    return componentes



def balanceamento(adj, ignorar_lacos: bool = False) -> dict[str, dict[int, set[str]]]:
    """Para cada alvo, as fontes das arestas positivas e negativas que chegam.

    Critério do enunciado: o sinal do caminho é o da última aresta.
    """
    res = {v: {1: set(), -1: set()} for v in adj}
    for u in adj:
        for v, s in adj[u]:
            if not (ignorar_lacos and u == v):
                res[v][s].add(u)
    return res


def formatar_ciclo(passos) -> str:
    txt = "".join(f"{v} -({'+' if s > 0 else '-'})-> " for v, s in passos)
    return txt + passos[0][0]
 
 
def relatorio(g) -> str:
    adj = adjacencia(g)
    out = ["Alcance (quem cada vértice afeta):"]
    out += [f"  {v}: {sorted(alcancaveis(adj, v))}" for v in adj]
    out.append("Componentes fortemente conexas:")
    out += [f"  {c}" for c in componentes_fortemente_conexas(adj)]
    out.append("Caminhos entre populações (final = última aresta | líquido = produto):")
    sinal = {1: "+", -1: "-"}
    for u in adj:
        for v in adj:
            if u != v:
                out += [f"  {formatar_caminho(c)}  [final {sinal[sinal_final(c)]} | "
                        f"líquido {sinal[sinal_liquido(c)]}]" for c in caminhos(adj, u, v)]
    out.append("Ciclos de realimentação:")
    for passos, p in ciclos(adj):
        out.append(f"  [{'positivo' if p > 0 else 'negativo'}] {formatar_ciclo(passos)}")
    out.append("Balanceamento (origens da última aresta):")
    for v, d in balanceamento(adj).items():
        ok = "ok" if d[1] and d[-1] else "NÃO balanceado"
        out.append(f"  {v}: + de {sorted(d[1])} | - de {sorted(d[-1])} -> {ok}")
    return "\n".join(out)
 
 
if __name__ == "__main__":
    import sys
    from grafo_biologico import GrafoBiologico
 
    for caminho in sys.argv[1:]:
        g = GrafoBiologico.carregar_json(caminho)
        print(g.resumo())
        print(relatorio(g))
 