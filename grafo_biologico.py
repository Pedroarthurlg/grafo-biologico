from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator, NamedTuple

__all__ = [
    "ErroGrafo",
    "TipoInteracao",
    "Aresta",
    "Influencia",
    "GrafoBiologico",
    "classificar",
]

SINAIS_VALIDOS = ("+", "-", "-+")


class ErroGrafo(ValueError):
    """Erro de construção ou de validação do grafo."""


class TipoInteracao(Enum):
    POSITIVA_DIRETA = "positiva_direta"   
    NEGATIVA_DIRETA = "negativa_direta"   
    DIFERENCIACAO = "diferenciacao"      
    AUTO_ESTIMULO = "auto_estimulo"       
    MORTE = "morte"                       


def classificar(sinal: str, origem: str, destino: str) -> TipoInteracao:
    """Deduz o tipo de interação a partir do sinal e de a aresta ser laço."""
    if sinal not in SINAIS_VALIDOS:
        raise ErroGrafo(
            f"Sinal inválido {sinal!r} na aresta {origem}->{destino}; "
            f"use um de {SINAIS_VALIDOS}."
        )
    laco = origem == destino
    if sinal == "-+":
        if laco:
            raise ErroGrafo(
                f"Diferenciação ('-+') não pode ser laço ({origem}->{destino}): "
                "uma população não se diferencia nela mesma."
            )
        return TipoInteracao.DIFERENCIACAO
    if sinal == "+":
        return TipoInteracao.AUTO_ESTIMULO if laco else TipoInteracao.POSITIVA_DIRETA
    return TipoInteracao.MORTE if laco else TipoInteracao.NEGATIVA_DIRETA

@dataclass
class Aresta:
    origem: str
    destino: str
    sinal: str                      
    rate: str                       
    pos: tuple[str, ...] = ()       
    neg: tuple[str, ...] = ()       
    k_neg: dict[str, str] = field(default_factory=dict)
    tipo: TipoInteracao = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.rate, str) or not self.rate.strip():
            raise ErroGrafo(
                f"Aresta {self.origem}->{self.destino}: 'rate' é obrigatório "
                "e deve ser um nome de parâmetro (ex.: 'k1')."
            )
        self.rate = self.rate.strip()
        self.pos = tuple(self.pos)
        self.neg = tuple(self.neg)
        self.tipo = classificar(self.sinal, self.origem, self.destino)

        for nome, lista in (("Pos", self.pos), ("Neg", self.neg)):
            if len(set(lista)) != len(lista):
                raise ErroGrafo(
                    f"Aresta {self}: variável repetida em {nome} {list(lista)}."
                )
        comuns = set(self.pos) & set(self.neg)
        if comuns:
            raise ErroGrafo(
                f"Aresta {self}: {sorted(comuns)} aparece(m) em Pos e Neg ao mesmo tempo."
            )
        extras = set(self.k_neg) - set(self.neg)
        if extras:
            raise ErroGrafo(
                f"Aresta {self}: K_neg define constantes para {sorted(extras)}, "
                "que não estão em Neg."
            )

    @property
    def eh_laco(self) -> bool:
        return self.origem == self.destino

    @property
    def chave(self) -> tuple[str, str, str, str]:
        """Identifica a aresta (usado para impedir duplicatas exatas)."""
        return (self.origem, self.destino, self.sinal, self.rate)

    def constante_inibicao(self, inibidor: str) -> str:
        """Nome do parâmetro K usado no fator 1/(1 + K * inibidor)."""
        if inibidor not in self.neg:
            raise ErroGrafo(f"{inibidor!r} não é inibidor da aresta {self}.")
        return self.k_neg.get(inibidor, f"K_{inibidor}")

    @property
    def constantes_inibicao(self) -> dict[str, str]:
        return {n: self.constante_inibicao(n) for n in self.neg}

    @property
    def moduladores(self) -> tuple[str, ...]:
        return self.pos + self.neg

    def variaveis_envolvidas(self) -> set[str]:
        return {self.origem, self.destino, *self.pos, *self.neg}

    def termos_afetados(self) -> list[tuple[str, int]]:
        if self.tipo is TipoInteracao.DIFERENCIACAO:
            return [(self.destino, +1), (self.origem, -1)]
        sinal = +1 if self.sinal == "+" else -1
        return [(self.destino, sinal)]

    def to_dict(self) -> dict:
        d: dict = {
            "origem": self.origem,
            "destino": self.destino,
            "type": self.sinal,
            "rate": self.rate,
        }
        if self.pos:
            d["Pos"] = list(self.pos)
        if self.neg:
            d["Neg"] = list(self.neg)
        if self.k_neg:
            d["K_neg"] = dict(self.k_neg)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Aresta":
        try:
            origem, destino = d["origem"], d["destino"]
        except KeyError as e:
            raise ErroGrafo(f"Aresta sem campo obrigatório {e}: {d}") from None
        sinal = d.get("type", d.get("tipo"))
        if sinal is None:
            raise ErroGrafo(f"Aresta {origem}->{destino} sem 'type'.")
        if "rate" not in d:
            raise ErroGrafo(f"Aresta {origem}->{destino} sem 'rate'.")
        return cls(
            origem=origem,
            destino=destino,
            sinal=sinal,
            rate=d["rate"],
            pos=tuple(d.get("Pos", ())),
            neg=tuple(d.get("Neg", ())),
            k_neg=dict(d.get("K_neg", {})),
        )

    def __str__(self) -> str:
        extras = []
        if self.pos:
            extras.append(f"Pos={list(self.pos)}")
        if self.neg:
            extras.append(f"Neg={list(self.neg)}")
        attrs = ", ".join([f"rate={self.rate}", *extras])
        return f"{self.origem} {self.sinal}→ {self.destino} [{attrs}]"


class Influencia(NamedTuple):
    fonte: str
    alvo: str
    sinal: int         
    via: str
    aresta: Aresta

class GrafoBiologico:

    def __init__(self, nome: str = "") -> None:
        self.nome = nome
        self._vertices: dict[str, dict] = {}          
        self._saida: dict[str, list[Aresta]] = {}     
        self._entrada: dict[str, list[Aresta]] = {}   
        self._chaves: set[tuple] = set()
        self._ordem: list[Aresta] = []                
        self.parametros: dict[str, float] = {}       

    def adicionar_vertice(self, nome: str, valor_inicial: float | None = None,
                          descricao: str = "") -> None:
        if not isinstance(nome, str) or not nome.isidentifier():
            raise ErroGrafo(
                f"Nome de vértice inválido {nome!r}: use um identificador "
                "(letras, dígitos e '_'), pois ele vira variável nas EDOs."
            )
        if nome in self._vertices:
            raise ErroGrafo(f"Vértice {nome!r} já existe.")
        self._vertices[nome] = {"inicial": valor_inicial, "descricao": descricao}
        self._saida[nome] = []
        self._entrada[nome] = []

    def remover_vertice(self, nome: str) -> None:
        """
        Remove o vértice e TODAS as arestas em que ele aparece
        (como origem, destino, Pos ou Neg). Para nocaute, use `nocaute`,
        que trata Pos e Neg de forma matematicamente correta.
        """
        self._exigir_vertice(nome)
        for a in list(self.arestas()):
            if nome in a.variaveis_envolvidas():
                self.remover_aresta(a)
        del self._vertices[nome], self._saida[nome], self._entrada[nome]

    @property
    def vertices(self) -> list[str]:
        return list(self._vertices)

    def valor_inicial(self, nome: str) -> float | None:
        self._exigir_vertice(nome)
        return self._vertices[nome]["inicial"]

    def definir_valor_inicial(self, nome: str, valor: float) -> None:
        self._exigir_vertice(nome)
        self._vertices[nome]["inicial"] = valor

    def descricao(self, nome: str) -> str:
        self._exigir_vertice(nome)
        return self._vertices[nome]["descricao"]

    def adicionar_aresta(self, origem: str, destino: str, sinal: str, rate: str,
                         pos=(), neg=(), k_neg: dict | None = None) -> Aresta:
        a = Aresta(origem, destino, sinal, rate, tuple(pos), tuple(neg), dict(k_neg or {}))
        return self.inserir_aresta(a)

    def inserir_aresta(self, a: Aresta) -> Aresta:
        for v in a.variaveis_envolvidas():
            if v not in self._vertices:
                raise ErroGrafo(f"Aresta {a} usa o vértice {v!r}, que não existe.")
        if a.chave in self._chaves:
            raise ErroGrafo(f"Aresta duplicada: {a}")
        self._saida[a.origem].append(a)
        self._entrada[a.destino].append(a)
        self._chaves.add(a.chave)
        self._ordem.append(a)
        return a

    def remover_aresta(self, a: Aresta) -> None:
        if a.chave not in self._chaves:
            raise ErroGrafo(f"Aresta inexistente: {a}")
        self._saida[a.origem] = [x for x in self._saida[a.origem] if x.chave != a.chave]
        self._entrada[a.destino] = [x for x in self._entrada[a.destino] if x.chave != a.chave]
        self._chaves.discard(a.chave)
        self._ordem = [x for x in self._ordem if x.chave != a.chave]

    def arestas(self) -> Iterator[Aresta]:
        """Todas as arestas, na ordem em que foram inseridas."""
        return iter(list(self._ordem))

    def arestas_saida(self, v: str) -> list[Aresta]:
        self._exigir_vertice(v)
        return list(self._saida[v])

    def arestas_entrada(self, v: str) -> list[Aresta]:
        self._exigir_vertice(v)
        return list(self._entrada[v])

    def arestas_entre(self, u: str, v: str) -> list[Aresta]:
        return [a for a in self.arestas_saida(u) if a.destino == v]

    def arestas_por_tipo(self, tipo: TipoInteracao) -> list[Aresta]:
        return [a for a in self.arestas() if a.tipo is tipo]

    def lacos(self, v: str | None = None) -> list[Aresta]:
        """Arestas de auto-estímulo e morte (de todos ou de um vértice)."""
        fonte = self.arestas() if v is None else self.arestas_saida(v)
        return [a for a in fonte if a.eh_laco]

    def sucessores(self, v: str, incluir_lacos: bool = False) -> list[str]:
        vistos = dict.fromkeys(a.destino for a in self.arestas_saida(v)
                               if incluir_lacos or not a.eh_laco)
        return list(vistos)

    def predecessores(self, v: str, incluir_lacos: bool = False) -> list[str]:
        vistos = dict.fromkeys(a.origem for a in self.arestas_entrada(v)
                               if incluir_lacos or not a.eh_laco)
        return list(vistos)

    def arestas_moduladas_por(self, v: str) -> list[Aresta]:
        """Arestas em que v aparece em Pos ou Neg."""
        self._exigir_vertice(v)
        return [a for a in self.arestas() if v in a.moduladores]

    def arestas_que_afetam(self, v: str) -> list[Aresta]:
        self._exigir_vertice(v)
        return [a for a in self.arestas() if any(x == v for x, _ in a.termos_afetados())]


    def influencias(self) -> list[Influencia]:
        res: list[Influencia] = []
        for a in self.arestas():
            for alvo, s in a.termos_afetados():
                via = "consumo" if (a.tipo is TipoInteracao.DIFERENCIACAO
                                    and alvo == a.origem) else "direta"
                res.append(Influencia(a.origem, alvo, s, via, a))
                for p in a.pos:
                    res.append(Influencia(p, alvo, s, "Pos", a))
                for n in a.neg:
                    res.append(Influencia(n, alvo, -s, "Neg", a))
        return res

    def grafo_de_influencia(self) -> dict[str, list[tuple[str, int]]]:
        adj: dict[str, list[tuple[str, int]]] = {v: [] for v in self._vertices}
        for inf in self.influencias():
            par = (inf.alvo, inf.sinal)
            if par not in adj[inf.fonte]:
                adj[inf.fonte].append(par)
        return adj

    def nocaute(self, v: str) -> "GrafoBiologico":
        self._exigir_vertice(v)
        g = GrafoBiologico(f"{self.nome} (nocaute de {v})" if self.nome else f"nocaute de {v}")
        g.parametros = dict(self.parametros)
        for nome, attrs in self._vertices.items():
            if nome != v:
                g.adicionar_vertice(nome, attrs["inicial"], attrs["descricao"])
        for a in self.arestas():
            if v in (a.origem, a.destino) or v in a.pos:
                continue
            k_neg = {n: k for n, k in a.k_neg.items() if n != v}
            g.adicionar_aresta(a.origem, a.destino, a.sinal, a.rate, a.pos,
                               tuple(n for n in a.neg if n != v), k_neg)
        return g


    def nomes_parametros(self) -> list[str]:
        nomes: dict[str, None] = {}
        for a in self.arestas():
            nomes[a.rate] = None
            for k in a.constantes_inibicao.values():
                nomes[k] = None
        return list(nomes)


    def validar(self) -> list[str]:
        avisos = []
        for v in self._vertices:
            if not self.arestas_que_afetam(v):
                avisos.append(f"{v}: nenhuma aresta gera termo em d{v}/dt (fica constante).")
            if not any(s < 0 for _, s in self._termos_de(v)):
                avisos.append(f"{v}: não há nenhum termo negativo em d{v}/dt "
                              "(sem morte, inibição ou consumo).")
        if self.parametros:
            faltando = [p for p in self.nomes_parametros() if p not in self.parametros]
            if faltando:
                avisos.append(f"Parâmetros sem valor numérico: {faltando}")
            sobrando = [p for p in self.parametros if p not in self.nomes_parametros()]
            if sobrando:
                avisos.append(f"Parâmetros definidos mas não usados: {sobrando}")
        sem_inicial = [v for v, at in self._vertices.items() if at["inicial"] is None]
        if sem_inicial and len(sem_inicial) < len(self._vertices):
            avisos.append(f"Vértices sem valor inicial: {sem_inicial}")
        return avisos

    def _termos_de(self, v: str) -> list[tuple[Aresta, int]]:
        return [(a, s) for a in self.arestas() for x, s in a.termos_afetados() if x == v]

    def to_dict(self) -> dict:
        vertices = []
        for nome, at in self._vertices.items():
            item: dict = {"id": nome}
            if at["inicial"] is not None:
                item["inicial"] = at["inicial"]
            if at["descricao"]:
                item["descricao"] = at["descricao"]
            vertices.append(item if len(item) > 1 else nome)
        d: dict = {"nome": self.nome, "vertices": vertices,
                   "arestas": [a.to_dict() for a in self.arestas()]}
        if self.parametros:
            d["parametros"] = dict(self.parametros)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GrafoBiologico":
        g = cls(d.get("nome", ""))
        if "vertices" not in d or "arestas" not in d:
            raise ErroGrafo("O JSON precisa das chaves 'vertices' e 'arestas'.")
        for v in d["vertices"]:
            if isinstance(v, str):
                g.adicionar_vertice(v)
            elif isinstance(v, dict) and "id" in v:
                g.adicionar_vertice(v["id"], v.get("inicial"), v.get("descricao", ""))
            else:
                raise ErroGrafo(f"Vértice mal formado: {v!r}")
        for i, ad in enumerate(d["arestas"], 1):
            try:
                g.inserir_aresta(Aresta.from_dict(ad))
            except ErroGrafo as e:
                raise ErroGrafo(f"Aresta #{i}: {e}") from None
        g.parametros = {k: float(v) for k, v in d.get("parametros", {}).items()}
        return g

    @classmethod
    def carregar_json(cls, caminho: str | Path) -> "GrafoBiologico":
        with open(caminho, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def salvar_json(self, caminho: str | Path) -> None:
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def copiar(self) -> "GrafoBiologico":
        return copy.deepcopy(self)

    def para_networkx(self):
        import networkx as nx
        G = nx.MultiDiGraph(nome=self.nome)
        for nome, at in self._vertices.items():
            G.add_node(nome, **at)
        for a in self.arestas():
            G.add_edge(a.origem, a.destino, type=a.sinal, rate=a.rate,
                       Pos=list(a.pos), Neg=list(a.neg), tipo=a.tipo.value)
        return G

    def _exigir_vertice(self, v: str) -> None:
        if v not in self._vertices:
            raise ErroGrafo(f"Vértice {v!r} não existe.")

    def __contains__(self, v: object) -> bool:
        return v in self._vertices

    def __len__(self) -> int:
        return len(self._vertices)

    def num_arestas(self) -> int:
        return len(self._chaves)

    def resumo(self) -> str:
        linhas = [f"Grafo: {self.nome or '(sem nome)'}",
                  f"  |V| = {len(self)}  {self.vertices}",
                  f"  |E| = {self.num_arestas()}"]
        for a in self.arestas():
            linhas.append(f"    {str(a):<45} ({a.tipo.value})")
        return "\n".join(linhas)

    def __repr__(self) -> str:
        return f"GrafoBiologico({self.nome!r}, |V|={len(self)}, |E|={self.num_arestas()})"


if __name__ == "__main__":
    import sys
    for caminho in sys.argv[1:] or []:
        g = GrafoBiologico.carregar_json(caminho)
        print(g.resumo())
        for aviso in g.validar():
            print("  aviso:", aviso)
        print()
