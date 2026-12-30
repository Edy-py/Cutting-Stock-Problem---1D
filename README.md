# Plano de corte 1D

Aplicação que calcula como cortar barras metálicas gastando menos material. Informe o tamanho da barra, a espessura do disco e as peças: ela mostra quantas barras usar e o que cortar em cada uma.

A tela foi pensada para o uso em uma serralheria, sem exigir conhecimento técnico.

![Tela do plano de corte](docs/tela.png)

## O que faz

- Desconta o material consumido pelo disco em cada corte.
- Agrupa as barras com cortes iguais e informa a sobra de cada uma.
- Gera uma lista em texto para copiar, enviar ou imprimir.
- Recusa peças maiores que a barra.
- Informa quando o plano usa o menor número possível de barras.

## Como funciona

O problema é o *Cutting Stock Problem* unidimensional, resolvido em três etapas:

1. **Mínimo teórico:** calcula o número de barras abaixo do qual nenhum plano é possível.
2. **Heurística FFD (First Fit Decreasing):** ordena as peças da maior para a menor e coloca cada uma na primeira barra em que cabe. Se atingir o mínimo, o cálculo termina aqui.
3. **Algoritmo genético (Pymoo):** caso contrário, procura uma ordem de peças melhor. A solução FFD faz parte da população inicial, então o resultado nunca é pior que ela.

## Resultados

Barras de 6000 mm. A primeira linha é o exemplo do aplicativo, com disco de 3 mm; as demais são listas aleatórias, sem desconto do disco.

| Lista | FFD | Plano final | Mínimo teórico |
| --- | --- | --- | --- |
| Exemplo (47 peças) | 12 | **11** | 11 |
| Aleatória 1 | 39 | 39 | 36 |
| Aleatória 2 | 35 | 35 | 34 |
| Aleatória 3 | 29 | 29 | 28 |
| Aleatória 4 | 35 | **34** | 32 |
| Aleatória 5 | 37 | **36** | 36 |
| Aleatória 6 | 24 | 24 | 24 |

O algoritmo genético economizou uma barra em 3 das 7 listas. O mínimo teórico nem sempre é alcançável, e a busca não garante a solução ótima quando não chega a ele.

## Como executar

```bash
git clone https://github.com/Edy-py/Cutting-Stock-Problem---1D.git
cd Cutting-Stock-Problem---1D
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Testes

```bash
python -m unittest discover -s tests -v
```

| Arquivo | Conteúdo |
| --- | --- |
| `app.py` | Tela em Streamlit |
| `corte.py` | Cálculo do plano de corte |
| `tests/` | Testes do cálculo e da tela |

## Autor

**Edílson Alves da Silva**, Ciência da Computação, Universidade Federal de Catalão (UFCAT).
Projeto iniciado na disciplina de Inteligência Artificial, com base no artigo *A Genetic Algorithm for the 1D Cutting Stock Problem*.
