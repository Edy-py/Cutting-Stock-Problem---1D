"""Cálculo do plano de corte 1D (Cutting Stock Problem), sem dependência da tela."""
from collections import Counter
from math import ceil

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.callback import Callback
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.optimize import minimize

TOLERANCIA = 1e-9


def ocupado(barra, disco=0.0):
    """Comprimento usado na barra: peças mais os cortes entre elas (n peças, n - 1 cortes)."""
    return sum(barra) + disco * max(len(barra) - 1, 0)


def alocar(pecas, tamanho_barra, disco=0.0):
    """Coloca cada peça, na ordem dada, na primeira barra em que ela cabe (First Fit)."""
    barras, usados = [], []
    for peca in pecas:
        for i, usado in enumerate(usados):
            if usado + disco + peca <= tamanho_barra + TOLERANCIA:
                barras[i].append(peca)
                usados[i] += disco + peca
                break
        else:
            barras.append([peca])
            usados.append(peca)
    return barras


def minimo_teorico(pecas, tamanho_barra, disco=0.0):
    """Nenhum plano usa menos barras do que este valor, mas nem sempre ele é alcançável."""
    return ceil((sum(pecas) + disco * len(pecas)) / (tamanho_barra + disco) - TOLERANCIA)


class ProblemaCorte(ElementwiseProblem):
    """Cada variável é a prioridade de uma peça; a ordem das prioridades define o plano."""

    def __init__(self, pecas, tamanho_barra, disco):
        self.pecas, self.tamanho_barra, self.disco = pecas, tamanho_barra, disco
        super().__init__(n_var=len(pecas), n_obj=1, xl=0, xu=1)

    def _evaluate(self, x, out, *args, **kwargs):
        ordem = [self.pecas[i] for i in np.argsort(x)]
        out["F"] = [len(alocar(ordem, self.tamanho_barra, self.disco))]


class PararNoMinimo(Callback):
    """Encerra a busca assim que o mínimo teórico é atingido."""

    def __init__(self, minimo):
        super().__init__()
        self.minimo = minimo

    def notify(self, algorithm):
        if algorithm.opt.get("F").min() <= self.minimo:
            algorithm.termination.terminate()


def otimizar(demandas, tamanho_barra, disco=0.0, geracoes=150, populacao=200, semente=42):
    """Recebe {medida: quantidade} e devolve o melhor plano encontrado."""
    pecas = sorted((m for m, q in demandas.items() for _ in range(q)), reverse=True)
    if not pecas:
        raise ValueError("Informe ao menos uma peça.")
    if pecas[0] > tamanho_barra:
        raise ValueError("Há peça maior que a barra.")

    minimo = minimo_teorico(pecas, tamanho_barra, disco)
    ffd = alocar(pecas, tamanho_barra, disco)
    barras = ffd

    if len(ffd) > minimo:
        n = len(pecas)
        inicial = np.random.default_rng(semente).random((populacao, n))
        inicial[0] = np.arange(n) / n  # a solução FFD entra na busca: nunca fica pior que ela
        resposta = minimize(
            ProblemaCorte(pecas, tamanho_barra, disco),
            GA(pop_size=populacao, sampling=inicial,
               crossover=SBX(prob=0.9, eta=15), mutation=PolynomialMutation(prob=0.1, eta=15)),
            ("n_gen", geracoes), seed=semente, callback=PararNoMinimo(minimo),
        )
        candidato = alocar([pecas[i] for i in np.argsort(resposta.X)], tamanho_barra, disco)
        if len(candidato) < len(ffd):
            barras = candidato

    barras = sorted((sorted(b, reverse=True) for b in barras), reverse=True)
    return {"barras": barras, "ffd": len(ffd), "minimo": minimo}


def agrupar(barras):
    """Junta barras com cortes iguais: [(peças da barra, quantas barras assim)]."""
    return [(list(b), q) for b, q in Counter(tuple(b) for b in barras).items()]
