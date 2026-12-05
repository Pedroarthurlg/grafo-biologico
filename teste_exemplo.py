from grafo_biologico import GrafoBiologico
from analise import relatorio
 
# (origem, destino, sinal, [Pos])
EXEMPLOS = {
    1: ("A B", ["A B -+", "B B -"]),
    2: ("A B", ["A A +", "A B +", "B A -", "B B -"]),
    3: ("S P R", ["S S +", "S P -+ R", "P R -", "R R +", "P P -"]),
    4: ("V I T C", ["V I +", "I V +", "I C +", "C T +", "T I -", "T T + C",
                    "V V -", "T T -", "C C -"]),
}
 
for n, (vertices, arestas) in EXEMPLOS.items():
    g = GrafoBiologico(f"Exemplo {n}")
    for v in vertices.split():
        g.adicionar_vertice(v)
    for i, a in enumerate(arestas, 1):
        u, v, s, *pos = a.split()
        g.adicionar_aresta(u, v, s, f"k{i}", pos=pos)
    print(f"=== Exemplo {n}")
    print(relatorio(g))
 