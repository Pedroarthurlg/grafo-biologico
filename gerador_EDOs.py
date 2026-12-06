from grafo_biologico import *

def gerador_edos(grafo: GrafoBiologico) -> dict[str, str]:
    equacoes = {}
    vertices = grafo.vertices

    for vertice in vertices:
        equacoes[vertice] = []

    for aresta in grafo.arestas(): #percorremos cada aresta A->B

        fator = fator_moduladores(aresta)

        if(aresta.tipo == TipoInteracao.POSITIVA_DIRETA):
            equacoes[aresta.destino].append(f"+{aresta.rate}*{aresta.origem}{fator}") #inserimos na equacao de B(dB/dT)

        elif(aresta.tipo == TipoInteracao.NEGATIVA_DIRETA):
            equacoes[aresta.destino].append(f'-{aresta.rate}*{aresta.origem}*{aresta.destino}{fator}') #inserimos na equacao de B(dB/dT)

        elif(aresta.tipo == TipoInteracao.DIFERENCIACAO):
            equacoes[aresta.destino].append(f'+{aresta.rate}*{aresta.origem}{fator}') #inserimos na equacao de B(dB/dT)
            equacoes[aresta.origem].append(f'-{aresta.rate}*{aresta.origem}{fator}') #inserimos na equacao de A(dA/dT)

        elif(aresta.tipo == TipoInteracao.AUTO_ESTIMULO): #nesse caso B =A , logo temos A->A
            equacoes[aresta.origem].append(f'+{aresta.rate}*{aresta.origem}{fator}') #inserimos na equacao de A(dA/dT)

        elif(aresta.tipo == TipoInteracao.MORTE): #nesse caso B =A , logo temos A->A
            equacoes[aresta.origem].append(f'-{aresta.rate}*{aresta.origem}{fator}') #inserimos na equacao de A(dA/dT)

    for vertice in equacoes:
        if not equacoes[vertice]: #se tiver sem equacoes, colocamos o 0
            equacoes[vertice] = "0"
        else:
            equacoes[vertice] = "".join(equacoes[vertice]) #caso contrario a gente concatena todas as equacoes em uma só
                                                            #assim a lista de strings, psasa a ser uma string só, o dicionario vira dict(str, str)

    return equacoes


def fator_moduladores(aresta) -> str:
    fator = ""
    for positivo in aresta.pos:        
        fator += f"*{positivo}"
    for negativo in aresta.neg:
        k = aresta.constante_inibicao(negativo) 
        fator += f"/(1+{k}*{negativo})"

    return fator