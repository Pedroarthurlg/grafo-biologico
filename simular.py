#!/usr/bin/env python3
"""
simular.py - Simulação computacional e visualização (Integrante 4)

Pipeline:  JSON do grafo  ->  GrafoBiologico  ->  gerador_edos (strings das EDOs)
           ->  solve_ivp  ->  gráficos (PNG) + dados (CSV) + resumo (Markdown)

O script não contém nenhum grafo: tudo vem de arquivos externos.

  * grafo (.json): o formato do GrafoBiologico, exatamente como o grupo produz
    (vertices, arestas; "parametros" e "inicial" são opcionais ali dentro);
  * configuração de simulação (<nome>.sim.json, ao lado do grafo): valores dos
    parâmetros, condições iniciais, tempo final e cenários extras. Os valores
    daqui sobrescrevem os que o grafo trouxer.

Exemplo de <nome>.sim.json:
    {
      "tf": 60,
      "inicial":    {"S": 10, "P": 0, "R": 5},
      "parametros": {"r_S": 0.3, "k_diff": 0.05},
      "cenarios": [
        {"nome": "rR_baixo", "descricao": "texto livre",
         "params": {"r_R": 0.1}, "y0": {"S": 9}, "tf": 100}
      ]
    }

A integração é feita pelo codigo_solve_ivp.py fornecido pelo professor (arquivo ao lado
deste script). Para cada cenário, o simular.py gera uma cópia dele com o modelo do grafo
preenchido (system, variable_names, initial_values, constants_with_names) e executa o
simulate() dessa cópia. Cada cópia também roda sozinha: python <cenario>.py -o x.pdf --tf 50.

Para cada grafo são simulados: o cenário base; um nocaute de CADA vértice
(Questão 1, via GrafoBiologico.nocaute); e os cenários extras do .sim.json.

Uso:
    python simular.py grafo.json [outro.json ...]   # arquivos
    python simular.py pasta_com_jsons/              # todos os grafos da pasta
    python simular.py                               # padrão: ./entradas
    python simular.py grafo.json --gerar-config     # cria grafo.sim.json para editar
    python simular.py grafo.json --tf 80 --saida res --sem-nocaute
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate  # noqa: F401  (o codigo_solve_ivp.py usa scipy.integrate)

from gerador_EDOs import gerador_edos
from grafo_biologico import ErroGrafo, GrafoBiologico

LIMITE_EXPLOSAO = 1e9      # acima disso a população é marcada como 'explodiu' nos gráficos
TF_PADRAO = 50.0
N_PONTOS = 2000            # passos por simulação (dt = tf / N_PONTOS)
MODELO_BASE = Path(__file__).resolve().with_name("codigo_solve_ivp.py")
RESERVADOS = {"t", "y", "constants", "np", "scipy"}
XLABEL = "tempo (dias)"
YLABEL = "população / concentração (unid. arbitrárias)"

# ----------------------------------------------------------------------------
# Núcleo: monta o sistema a partir das strings do gerador e integra
# ----------------------------------------------------------------------------
def formatar_edo(expr: str) -> str:
    """'+k1*A-d_B*B' -> '+ k1 * A - d_B * B' (legível, no estilo da especificação)."""
    return re.sub(r"\s+", " ", re.sub(r"([+\-*/])", r" \1 ", expr)).strip()


def texto_edos(edos: dict[str, str]) -> str:
    return "\n".join(f"d{v}/dt = {formatar_edo(e)}" for v, e in edos.items())


def gerar_codigo_modelo(grafo: GrafoBiologico, edos: dict[str, str],
                        params: dict[str, float], y0: dict[str, float]) -> str:
    """Gera o código-fonte de um codigo_solve_ivp.py para este modelo.

    Parte do arquivo fornecido pelo professor e troca APENAS o bloco do modelo
    (initial_values, constants, constants_with_names, variable_names, system).
    Todo o resto (simulate, plot_simulation, CSV, linha de comando) fica igual.
    """
    if not MODELO_BASE.is_file():
        raise ErroGrafo(f"{MODELO_BASE.name} não encontrado ao lado do simular.py.")
    base = MODELO_BASE.read_text(encoding="utf-8")
    try:
        ini = base.index("def initial_values")
        fim = base.index('# includes! "ode-support.py"')
    except ValueError:
        raise ErroGrafo(f"{MODELO_BASE.name} não tem a estrutura esperada "
                        "(def initial_values ... # includes!).") from None

    nomes = grafo.vertices
    consts = grafo.nomes_parametros()
    ruins = [n for n in (*nomes, *consts) if n in RESERVADOS or not n.isidentifier()]
    if ruins:
        raise ErroGrafo(f"Nomes não permitidos no código gerado: {ruins}")

    linhas_y0 = "".join(f"        {y0[v]!r},  # {v}\n" for v in nomes)
    linhas_c = "".join(f"        {params[c]!r},  # {c}\n" for c in consts)
    linhas_cn = "".join(f"        ({c!r}, {params[c]!r}),\n" for c in consts)
    linhas_n = "".join(f"        {v!r},\n" for v in nomes)
    equacoes = "".join(f"    d{v}_dt = {formatar_edo(edos[v])}\n" for v in nomes)

    bloco = f"""def initial_values() -> np.ndarray:
    return np.array((
{linhas_y0}        ))


def constants() -> list:
    return [
{linhas_c}        ]


def constants_with_names() -> list:
    constants_list = [
{linhas_cn}        ]
    return constants_list


def variable_names() -> list[str]:
    return [
{linhas_n}        ]


def system(t: np.float64, y: np.ndarray, *constants) -> np.ndarray:
    # populations
    {", ".join(nomes)}, = y
""" + (f"""    # constants
    {", ".join(consts)}, = constants
""" if consts else "") + f"""
    # equações geradas a partir do grafo
{equacoes}
    return np.array([{", ".join(f"d{v}_dt" for v in nomes)}])

"""
    cabecalho = (f"# Gerado por simular.py a partir de: {grafo.nome}\n"
                 "# Fora do bloco do modelo, este arquivo é o codigo_solve_ivp.py original.\n")
    return cabecalho + base[:ini] + bloco + base[fim:]


def carregar_modulo(caminho: Path):
    sys.dont_write_bytecode = True   # não deixa __pycache__ dentro de resultados/
    spec = importlib.util.spec_from_file_location(f"modelo_{caminho.parent.name}_{caminho.stem}", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def executar_cenario(base: GrafoBiologico, nome: str, descricao: str, tf: float, pasta: Path,
                     params_extra: dict | None = None, y0_extra: dict | None = None,
                     nocaute: str | None = None) -> dict:
    """Gera o codigo_solve_ivp.py do cenário, executa o simulate() dele e guarda a solução.

    Saídas em `pasta`: <nome>.py (script gerado), <nome>.pdf (gráficos no formato da
    especificação) e <nome>.csv (formato do script original).
    """
    g = base.nocaute(nocaute) if nocaute else base
    params = {**base.parametros, **(params_extra or {})}
    y0 = {}
    for v in g.vertices:
        valor = (y0_extra or {}).get(v, g.valor_inicial(v))
        if valor is None:
            raise ErroGrafo(f"Vértice {v!r} sem valor inicial.")
        y0[v] = float(valor)
    faltando = [p for p in g.nomes_parametros() if p not in params]
    if faltando:
        raise ErroGrafo(f"Parâmetros sem valor numérico: {faltando}")

    edos = gerador_edos(g)
    caminho_py = pasta / f"{nome}.py"
    caminho_py.write_text(gerar_codigo_modelo(g, edos, params, y0), encoding="utf-8")
    modulo = carregar_modulo(caminho_py)

    # O simulate() do script original não devolve a solução. Para guardá-la (e gerar
    # PNG/resumo com precisão total), troca-se só o nome `scipy` DENTRO do módulo gerado
    # por um invólucro que chama o solve_ivp de verdade e registra o resultado.
    registro: dict = {}
    solve_real = scipy.integrate.solve_ivp

    def solve_registrando(*args, **kwargs):
        sol = solve_real(*args, **kwargs)
        registro["sol"], registro["t_eval"] = sol, kwargs["t_eval"]
        return sol
    modulo.scipy = SimpleNamespace(integrate=SimpleNamespace(solve_ivp=solve_registrando))

    dt = tf / N_PONTOS
    modulo.simulate(str(pasta / f"{nome}.pdf"), st=0, tf=tf, dt=dt, plot=True,
                    x_label=XLABEL, y_label=YLABEL)
    plt.close("all")  # o plot_simulation original deixa as figuras abertas
    sol, t_eval = registro["sol"], registro["t_eval"]
    if not sol.success:
        raise RuntimeError(f"solve_ivp falhou em {nome}: {sol.message}")
    with open(pasta / f"{nome}.csv", "w", encoding="utf-8") as f:
        modulo.simulation_output_to_csv(t_eval, sol, f)

    nomes = g.vertices
    todos = base.vertices
    Y = np.zeros((len(todos), sol.t.size))
    for i, v in enumerate(todos):
        if v in nomes:
            Y[i] = sol.y[nomes.index(v)]
    return {"nome": nome, "descricao": descricao, "tf": tf, "t": sol.t, "Y": Y,
            "vars": todos, "nocaute": nocaute, "explodiu": bool(np.max(np.abs(Y)) > LIMITE_EXPLOSAO),
            "edos": edos, "params": params, "params_extra": params_extra or {},
            "y0": {v: y0.get(v, 0.0) for v in todos}}


# ----------------------------------------------------------------------------
# Classificação numérica (heurística) do comportamento de cada população
# ----------------------------------------------------------------------------
def comportamento(y: np.ndarray, nocauteada: bool, explodiu: bool) -> str:
    if nocauteada:
        return "nocauteada (= 0)"
    ymax = float(np.max(np.abs(y)))
    if ymax < 1e-9:
        return "permanece em 0"
    yf = float(y[-1])
    cauda = float(y[int(0.9 * (len(y) - 1))])
    if (yf > 1e4 and yf > 1.2 * cauda) or (explodiu and yf > 1e6):
        return "cresce sem limite (→ ∞)"
    if abs(yf) <= max(1e-3, 1e-3 * ymax):
        return "extinta (→ 0)"
    if yf < 0.999 * cauda and yf <= 0.05 * ymax:
        return "decai (→ 0)"
    if abs(yf - cauda) <= 0.02 * max(abs(yf), 1e-9):
        return f"converge para ≈ {yf:.4g}"
    return "oscila / em transiente"


# ----------------------------------------------------------------------------
# Gráficos e arquivos
# ----------------------------------------------------------------------------
def cor(v: str, todos: list[str]):
    return plt.cm.tab10(todos.index(v) % 10)


def plotar_cenario(res: dict, exemplo: str, caminho: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, v in enumerate(res["vars"]):
        noc = v == res["nocaute"]
        y = res["Y"][i]
        ax1.plot(res["t"], y, color=cor(v, res["vars"]), lw=2,
                 ls="--" if noc else "-", label=f"{v} (nocaute)" if noc else v)
        if not noc:
            ax2.plot(res["t"], np.clip(y, 1e-10, None), color=cor(v, res["vars"]), lw=2, label=v)
    ax1.set(title="Escala linear", xlabel=XLABEL, ylabel=YLABEL)
    ax2.set(title="Escala logarítmica", xlabel=XLABEL)
    ax2.set_yscale("log")
    topo = ax2.get_ylim()[1]
    ax2.set_ylim(max(1e-6, topo * 1e-12), topo)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend(loc="best")
    aviso = "  [população passou de %.0e]" % LIMITE_EXPLOSAO if res["explodiu"] else ""
    fig.suptitle(f"{exemplo} - {res['nome']}\n{res['descricao']}{aviso}", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def plotar_painel(resultados: list[dict], exemplo: str, titulo: str, caminho: Path) -> None:
    n = len(resultados)
    cols = 3
    linhas = int(np.ceil(n / cols))
    fig, eixos = plt.subplots(linhas, cols, figsize=(5.2 * cols, 3.6 * linhas), squeeze=False)
    for ax, res in zip(eixos.ravel(), resultados):
        usar_log = np.max(res["Y"]) > 1e4
        for i, v in enumerate(res["vars"]):
            noc = v == res["nocaute"]
            y = np.clip(res["Y"][i], 1e-10, None) if usar_log else res["Y"][i]
            if noc and usar_log:
                continue
            ax.plot(res["t"], y, color=cor(v, res["vars"]), lw=1.8,
                    ls="--" if noc else "-", label=v + (" (x)" if noc else ""))
        if usar_log:
            ax.set_yscale("log")
            topo = ax.get_ylim()[1]
            ax.set_ylim(max(1e-6, topo * 1e-12), topo)
        ax.set_title(res["nome"] + (" (log)" if usar_log else ""), fontsize=10)
        ax.set_xlabel(XLABEL, fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    for ax in eixos.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def tabela_resumo(titulo: str, grafo: GrafoBiologico, resultados: list[dict]) -> str:
    linhas = [f"## {titulo}", "", "Equações do cenário base:", "", "```",
              texto_edos(resultados[0]["edos"]), "```", "",
              "Parâmetros base: " + ", ".join(f"{k}={v:g}" for k, v in grafo.parametros.items()), "",
              "| Cenário | Variável | Inicial | Máximo | Final | Comportamento |",
              "|---|---|---|---|---|---|"]
    for res in resultados:
        for i, v in enumerate(res["vars"]):
            y = res["Y"][i]
            noc = v == res["nocaute"]
            linhas.append(f"| {res['nome']} | {v} | {res['y0'][v]:.4g} | {np.max(y):.4g} | "
                          f"{y[-1]:.4g} | {comportamento(y, noc, res['explodiu'])} |")
    linhas += ["", "Descrição dos cenários:", ""]
    for res in resultados:
        extra = ""
        if res["params_extra"]:
            extra = " (parâmetros alterados: " + ", ".join(f"{k}={v:g}" for k, v in res["params_extra"].items()) + ")"
        linhas.append(f"- **{res['nome']}**: {res['descricao']}{extra}; tempo final = {res['tf']:g}"
                      + (f"; população passou de {LIMITE_EXPLOSAO:.0e}" if res["explodiu"] else ""))
    return "\n".join(linhas) + "\n"


# ----------------------------------------------------------------------------
def caminho_config(caminho_json: Path, explicito: str | None) -> Path | None:
    if explicito:
        return Path(explicito)
    c = caminho_json.with_name(caminho_json.stem + ".sim.json")
    return c if c.is_file() else None


def aplicar_config(base: GrafoBiologico, cfg_path: Path | None) -> dict:
    """Aplica parâmetros e condições iniciais do .sim.json ao grafo e valida tudo."""
    cfg: dict = {}
    if cfg_path is not None:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    usados = base.nomes_parametros()
    for nome, valor in (cfg.get("parametros") or {}).items():
        if nome not in usados:
            raise ErroGrafo(f"{cfg_path.name}: parâmetro {nome!r} não é usado pelo grafo ({usados}).")
        base.parametros[nome] = float(valor)
    for v, valor in (cfg.get("inicial") or {}).items():
        if v not in base:
            raise ErroGrafo(f"{cfg_path.name}: 'inicial' usa vértice inexistente {v!r}.")
        base.definir_valor_inicial(v, float(valor))

    sem_param = [p for p in usados if p not in base.parametros]
    sem_ini = [v for v in base.vertices if base.valor_inicial(v) is None]
    if sem_param or sem_ini:
        raise ErroGrafo(
            "faltam valores para simular"
            + (f" | parâmetros: {sem_param}" if sem_param else "")
            + (f" | condições iniciais: {sem_ini}" if sem_ini else "")
            + ". Rode com --gerar-config para criar um .sim.json e preencha-o.")

    nomes_vistos = {"base", *(f"nocaute_{v}" for v in base.vertices)}
    for c in cfg.get("cenarios", []):
        nome = c.get("nome")
        if not nome or not re.fullmatch(r"[\w.-]+", nome):
            raise ErroGrafo(f"Cenário sem 'nome' válido (letras, dígitos, _ . -): {c}")
        if nome in nomes_vistos:
            raise ErroGrafo(f"Nome de cenário repetido ou reservado: {nome!r}")
        nomes_vistos.add(nome)
        desconhecidos = [v for v in c.get("y0", {}) if v not in base]
        if desconhecidos:
            raise ErroGrafo(f"Cenário {nome!r}: y0 usa vértices inexistentes {desconhecidos}")
        novos = [p for p in c.get("params", {}) if p not in usados]
        if novos:
            raise ErroGrafo(f"Cenário {nome!r}: parâmetros que o grafo não usa: {novos}")
    return cfg


def gerar_config(caminho_json: Path) -> None:
    """Cria <nome>.sim.json com todos os parâmetros e vértices para o usuário preencher."""
    destino = caminho_json.with_name(caminho_json.stem + ".sim.json")
    if destino.exists():
        print(f"  {destino.name} já existe; não sobrescrevi.")
        return
    g = GrafoBiologico.carregar_json(caminho_json)
    modelo = {
        "tf": TF_PADRAO,
        "inicial": {v: g.valor_inicial(v) if g.valor_inicial(v) is not None else 1.0 for v in g.vertices},
        "parametros": {p: g.parametros.get(p, 0.1) for p in g.nomes_parametros()},
        "cenarios": [],
    }
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(modelo, f, ensure_ascii=False, indent=2)
    print(f"  criado {destino} (valores de partida genéricos: ajuste-os!)")


def processar(caminho_json: Path, saida: Path, tf_cli: float | None, com_nocaute: bool,
              config: str | None = None) -> str:
    base = GrafoBiologico.carregar_json(caminho_json)
    bloco = aplicar_config(base, caminho_config(caminho_json, config))
    exemplo = caminho_json.stem
    tf = tf_cli or float(bloco.get("tf", TF_PADRAO))
    pasta = saida / exemplo
    pasta.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {exemplo}: {base.nome}")
    for aviso in base.validar():
        print("  aviso:", aviso)

    resultados = [executar_cenario(base, "base", "Cenário base (sem alterações)", tf, pasta)]
    if com_nocaute:
        for v in base.vertices:
            resultados.append(executar_cenario(
                base, f"nocaute_{v}",
                f"Nocaute de {v}: {v}(0) = 0 e todas as influências de {v} removidas",
                tf, pasta, nocaute=v))
    for ex in bloco.get("cenarios", []):
        resultados.append(executar_cenario(
            base, ex["nome"], ex.get("descricao", ""), float(ex.get("tf", tf)), pasta,
            params_extra=ex.get("params"), y0_extra=ex.get("y0")))

    with open(pasta / "edos.txt", "w", encoding="utf-8") as f:
        for res in resultados:
            if res["nome"] == "base" or res["nome"].startswith("nocaute_"):
                f.write(f"# {res['nome']}\n{texto_edos(res['edos'])}\n\n")
    for res in resultados:
        plotar_cenario(res, exemplo, pasta / f"{res['nome']}.png")
        print(f"  {res['nome']:<26} ok" + ("  (passou de 1e9)" if res["explodiu"] else ""))
    plotar_painel(resultados, exemplo, base.nome, saida / f"painel_{exemplo}.png")
    return tabela_resumo(base.nome, base, resultados)


def coletar_arquivos(entradas: list[str], padrao: Path) -> list[Path]:
    """Aceita arquivos .json e pastas (todos os *.json dentro delas)."""
    if not entradas:
        entradas = [str(padrao)]
    arquivos: list[Path] = []
    for e in entradas:
        p = Path(e)
        if p.is_dir():
            arquivos += sorted(q for q in p.glob("*.json") if not q.name.endswith(".sim.json"))
        elif p.is_file() and not p.name.endswith(".sim.json"):
            arquivos.append(p)
        else:
            print(f"aviso: {e} não encontrado, ignorado.", file=sys.stderr)
    return arquivos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="*", help="JSONs de grafo ou pastas (padrão: ./entradas)")
    ap.add_argument("--saida", default="resultados", help="pasta de saída (padrão: resultados)")
    ap.add_argument("--tf", type=float, default=None, help="tempo final (sobrescreve o do JSON)")
    ap.add_argument("--sem-nocaute", action="store_true", help="não roda os nocautes automáticos")
    ap.add_argument("--config", default=None, help="usa este .sim.json (só com um grafo)")
    ap.add_argument("--gerar-config", action="store_true",
                    help="cria <grafo>.sim.json com todos os parâmetros e sai")
    args = ap.parse_args()

    aqui = Path(__file__).resolve().parent
    arquivos = coletar_arquivos(args.arquivos, aqui / "entradas")
    if not arquivos:
        sys.exit("Nenhum JSON de grafo encontrado. Passe arquivos ou uma pasta como argumento.")
    if args.gerar_config:
        for arq in arquivos:
            gerar_config(arq)
        return
    if args.config and len(arquivos) != 1:
        sys.exit("--config só pode ser usado com um único grafo.")
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    blocos = []
    for arq in arquivos:
        try:
            blocos.append(processar(arq, saida, args.tf, not args.sem_nocaute, args.config))
        except (ErroGrafo, RuntimeError, OSError, ValueError) as e:
            print(f"erro em {arq}: {e}", file=sys.stderr)
    if not blocos:
        sys.exit("Nenhuma simulação concluída.")
    (saida / "resumo.md").write_text(
        "# Resumo numérico das simulações\n\n"
        "Classificação do comportamento é heurística (valor final vs. 90% do tempo); "
        "confirme sempre olhando os gráficos.\n\n" + "\n".join(blocos), encoding="utf-8")
    print(f"\nPronto. Resultados em: {saida.resolve()}")


if __name__ == "__main__":
    main()
