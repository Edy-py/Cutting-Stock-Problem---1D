import streamlit as st

from corte import agrupar, ocupado, otimizar

EXEMPLO = {1350: 15, 2100: 12, 850: 20}
CORES = ["#1f5f8b", "#c8501e", "#2e7d4f", "#7a4a9e", "#a8781a", "#a8325a", "#3b6f77", "#5a5f66"]

st.set_page_config(page_title="Plano de corte", page_icon="📐", layout="centered")
st.markdown("""<style>
.stButton button, .stFormSubmitButton button {min-height: 48px}
.barra {display:flex; height:44px; background:repeating-linear-gradient(45deg,#d5d8da 0 6px,#eceeef 6px 12px);
        border-radius:4px; overflow:hidden; margin:4px 0 6px}
.barra div {display:flex; align-items:center; justify-content:center; color:#fff; font-weight:600;
            font-size:15px; border-right:2px solid #111; overflow:hidden}
</style>""", unsafe_allow_html=True)


def plural(n, singular, varios):
    return f"{n} {singular if n == 1 else varios}"


def mm(valor):
    return f"{valor:g}".replace(".", ",")


def cortes_em_texto(barra):
    contagem = {m: barra.count(m) for m in dict.fromkeys(barra)}
    return " + ".join(f"{q} de {m} mm" for m, q in contagem.items())


pecas = st.session_state.setdefault("pecas", {})

st.title("Plano de corte")
st.write("Informe a barra e as peças. O programa mostra como cortar gastando menos barras.")

# --- 1. BARRA ---
st.subheader("1. Barra")
col_barra, col_disco = st.columns(2)
tamanho = col_barra.number_input("Tamanho da barra (mm)", min_value=1, value=6000, step=100,
                                 help="Uma barra de 6 metros tem 6000 mm.")
disco = col_disco.number_input("Espessura do disco (mm)", min_value=0.0, max_value=20.0,
                               value=3.0, step=0.1, format="%.1f",
                               help="Material que vira pó em cada corte. Veja a medida no disco.")

# --- 2. PEÇAS ---
st.subheader("2. Peças")
with st.form("nova_peca", clear_on_submit=True):
    col_medida, col_qtd = st.columns(2)
    medida = col_medida.number_input("Medida da peça (mm)", min_value=1, value=None, step=1,
                                     placeholder="Exemplo: 1350")
    qtd = col_qtd.number_input("Quantas peças", min_value=1, value=1, step=1)
    if st.form_submit_button("Adicionar peça", width="stretch"):
        if medida is None:
            st.error("Digite a medida da peça.")
        elif medida > tamanho:
            st.error(f"A peça de {medida} mm é maior que a barra de {tamanho} mm.")
        else:
            pecas[medida] = pecas.get(medida, 0) + qtd

if not pecas:
    st.info("Nenhuma peça ainda. Adicione a primeira ou veja um exemplo.")
    if st.button("Ver um exemplo"):
        pecas.update(EXEMPLO)
        st.rerun()

for m in sorted(pecas, reverse=True):
    col_texto, col_remover = st.columns([3, 1], vertical_alignment="center")
    col_texto.markdown(f"**{m} mm**: {plural(pecas[m], 'peça', 'peças')}")
    if col_remover.button("Remover", key=f"remover_{m}", width="stretch"):
        del pecas[m]
        st.rerun()

grandes = [m for m in pecas if m > tamanho]
if grandes:
    st.error(f"Maior que a barra de {tamanho} mm: " + ", ".join(f"{m} mm" for m in sorted(grandes))
             + ". Remova a peça ou aumente a barra.")

# --- 3. RESULTADO ---
entrada = (tamanho, disco, tuple(sorted(pecas.items())))
if pecas:
    if st.button("Calcular cortes", type="primary", width="stretch", disabled=bool(grandes)):
        with st.spinner("Procurando o melhor jeito de cortar..."):
            st.session_state.resultado = (entrada, otimizar(pecas, tamanho, disco))

salvo = st.session_state.get("resultado")
if pecas and salvo and salvo[0] != entrada:
    st.warning("Você mudou a barra ou as peças. Calcule de novo para ver o plano atualizado.")
elif pecas and salvo:
    resultado = salvo[1]
    barras = resultado["barras"]
    total = len(barras)

    st.subheader(f"3. Você precisa de {plural(total, 'barra', 'barras')}")
    if total == resultado["minimo"]:
        st.success("É o menor número possível para estas peças.")
    else:
        st.info(f"É o melhor plano encontrado. Pela conta do material, menos de "
                f"{plural(resultado['minimo'], 'barra', 'barras')} é impossível.")

    cor = {m: CORES[i % len(CORES)] for i, m in enumerate(sorted(pecas, reverse=True))}
    linhas = [f"PLANO DE CORTE: {plural(total, 'barra', 'barras')} de {tamanho} mm "
              f"(disco de {mm(disco)} mm)"]
    for barra, vezes in agrupar(barras):
        sobra = tamanho - ocupado(barra, disco)
        # o último corte, que separa a sobra, também gasta o disco
        sobra = max(sobra - disco, 0)
        texto = cortes_em_texto(barra)
        st.markdown(f"**{plural(vezes, 'barra', 'barras')} assim:** {texto}")
        st.markdown('<div class="barra">' + "".join(
            f'<div style="width:{p / tamanho * 100}%;background:{cor[p]}">{p}</div>' for p in barra
        ) + "</div>", unsafe_allow_html=True)
        st.caption(f"Sobra de {mm(round(sobra, 1))} mm em cada barra")
        linhas.append(f"{vezes}x: {texto} (sobra {mm(round(sobra, 1))} mm)")

    st.write("**Lista para copiar** e mandar no WhatsApp ou imprimir:")
    st.code("\n".join(linhas), language=None, wrap_lines=True)

    with st.expander("Detalhes do cálculo"):
        st.write(f"Heurística FFD (First Fit Decreasing): {resultado['ffd']} barras. "
                 f"Plano final: {total}. Mínimo teórico: {resultado['minimo']}. "
                 "Quando a heurística não atinge o mínimo, um algoritmo genético procura um plano melhor.")

with st.expander("Sobre o projeto"):
    st.write("Trabalho da disciplina de Inteligência Artificial, Universidade Federal de Catalão (UFCAT). "
             "Discente: Edílson Alves da Silva. Docente: Dr. Sérgio. "
             "Artigo base: A Genetic Algorithm for the 1D Cutting Stock Problem.")
