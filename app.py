import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from matplotlib import cm
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

# Modelo do experimento v2 (sem duplicatas, avaliado em teste independente).
# Se ele ainda não existir, usa o modelo antigo.
MODEL_PATH = "models/coral_cnn_v2.keras" if os.path.exists("models/coral_cnn_v2.keras") else "models/coral_model.h5"
V2_RESULTS = os.path.join("results", "experimento_v2", "resultados.json")
RESULTS_DIR = "results"
EXAMPLES_DIR = "src"
TEST_IMAGES_DIR = "imagens_teste"

CLASS_INDICES = {"bleaching": 0, "healthy": 1}
INDEX_TO_LABEL = {v: k for k, v in CLASS_INDICES.items()}
LABEL_PT = {"bleaching": "Coral Branqueado", "healthy": "Coral Saudável"}
LABEL_INFO = {
    "healthy": (
        "O coral apresenta coloração e estrutura típicas de um organismo saudável, "
        "com as algas simbiontes (zooxantelas) presentes nos tecidos."
    ),
    "bleaching": (
        "O coral perdeu total ou parcialmente as zooxantelas responsáveis por sua cor, "
        "expondo o esqueleto calcário esbranquiçado — sinal de estresse ambiental "
        "(aumento de temperatura, poluição ou acidificação da água)."
    ),
}
EXAMPLE_IMAGES = [
    "coral.jpg",
    "coral branqueado.jpg",
    "g1.jpg",
    "g4.jpeg",
    "g6.jpg",
    "teste.jpg",
]

st.set_page_config(
    page_title="Detector de Branqueamento de Corais",
    page_icon="🪸",
    layout="centered",
)


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_metrics_text():
    path = os.path.join(RESULTS_DIR, "metrics.txt")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def parse_accuracy(metrics_text):
    if not metrics_text:
        return None
    match = re.search(r"accuracy\s+([\d.]+)", metrics_text)
    return float(match.group(1)) if match else None


def predict(img: Image.Image, model):
    img_resized = img.convert("RGB").resize((224, 224))
    arr = keras_image.img_to_array(img_resized) / 255.0
    arr = np.expand_dims(arr, axis=0)
    score = float(model.predict(arr, verbose=0)[0][0])
    label = INDEX_TO_LABEL[int(score > 0.5)]
    prob_healthy = score
    prob_bleaching = 1 - score
    return label, prob_healthy, prob_bleaching


# ---------------------------------------------------------------------------
# Grad-CAM: mostra em quais partes da imagem o modelo "olhou" para decidir.
#
# Ideia simples: pegamos a última camada convolucional (a que ainda enxerga
# posições da imagem, antes do Flatten) e medimos o quanto cada posição dela
# influenciou o resultado final. Quanto maior a influência, mais "quente"
# (vermelho) fica aquele ponto no mapa.
# ---------------------------------------------------------------------------

def encontrar_ultima_camada_conv(model):
    for layer in reversed(model.layers):
        if "Conv2D" in layer.__class__.__name__:
            return layer.name
    raise ValueError("O modelo não possui nenhuma camada Conv2D.")


def gerar_mapa_de_calor(img_array, model, camada_conv, classe_prevista):
    # Reconstrói o modelo camada por camada a partir de uma entrada nova,
    # reaproveitando os pesos já treinados. Assim conseguimos capturar, ao
    # mesmo tempo, a saída da camada convolucional escolhida e a previsão
    # final — sem precisar mexer no modelo original.
    entrada = tf.keras.Input(shape=(224, 224, 3))
    saida_conv_camada = None
    x = entrada
    for layer in model.layers[:-1]:
        x = layer(x)
        if layer.name == camada_conv:
            saida_conv_camada = x

    modelo_gradiente = tf.keras.models.Model(entrada, [saida_conv_camada, x])
    camada_saida = model.layers[-1]

    with tf.GradientTape() as tape:
        saida_conv, penultima = modelo_gradiente(img_array)
        # Usamos o valor ANTES da sigmoide (logit). Com a probabilidade, uma
        # previsão muito confiante (ex.: 100%) satura a sigmoide, os gradientes
        # zeram e o mapa fica vazio. O logit positivo favorece "saudável";
        # para uma imagem classificada como branqueada, usamos o logit negativo.
        logit = tf.matmul(penultima, camada_saida.kernel) + camada_saida.bias
        perda = logit[:, 0] if classe_prevista == "healthy" else -logit[:, 0]

    # Gradiente da previsão em relação à saída da camada convolucional:
    # diz "se esse ponto da imagem mudasse, o quanto a previsão mudaria?"
    gradientes = tape.gradient(perda, saida_conv)
    peso_por_canal = tf.reduce_mean(gradientes, axis=(0, 1, 2))

    saida_conv = saida_conv[0]
    mapa_calor = saida_conv @ peso_por_canal[..., tf.newaxis]
    mapa_calor = tf.squeeze(mapa_calor)

    # Mantém só influência positiva e normaliza entre 0 e 1.
    mapa_calor = tf.maximum(mapa_calor, 0) / (tf.math.reduce_max(mapa_calor) + 1e-8)
    return mapa_calor.numpy()


def sobrepor_mapa_de_calor(imagem_original, mapa_calor, opacidade=0.4):
    mapa_redimensionado = Image.fromarray(np.uint8(mapa_calor * 255)).resize(imagem_original.size)

    # Aplica uma paleta de cores (azul = pouca influência, vermelho = muita).
    mapa_colorido = cm.jet(np.array(mapa_redimensionado))[:, :, :3]
    mapa_colorido = Image.fromarray(np.uint8(mapa_colorido * 255))

    base = imagem_original.convert("RGB")
    return Image.blend(base, mapa_colorido, opacidade)


if "history" not in st.session_state:
    st.session_state.history = []

st.title("🪸 Detector de Branqueamento de Corais")
st.caption("TCC — Classificação de imagens de corais com Deep Learning (CNN) · Caio Henrique e Gabryel Upton")

with st.sidebar:
    st.header("Sobre o modelo")
    st.write(
        "Rede neural convolucional (CNN) treinada para distinguir corais "
        "**saudáveis** de corais **branqueados** a partir de fotografias."
    )

    if os.path.exists(V2_RESULTS):
        with open(V2_RESULTS, encoding="utf-8") as f:
            v2 = json.load(f)
        cv = v2.get("cv", {}).get("cnn", {}).get("summary", {})
        test = v2.get("test", {}).get("cnn", {})
        if cv:
            m, d = cv["accuracy"]
            st.metric("Acurácia na validação cruzada (5 partes)", f"{m * 100:.1f}% ± {d * 100:.1f}")
        if test:
            st.metric(f"Acurácia no teste independente ({test['n']} imagens)", f"{test['accuracy'] * 100:.1f}%")
        cm_path = os.path.join("results", "experimento_v2", "matriz_teste_cnn.png")
        if os.path.exists(cm_path):
            with st.expander("Matriz de confusão (teste)"):
                st.image(cm_path, width="stretch")
        st.caption("Base pequena: os valores acima são estimativas com grande incerteza.")
    else:
        metrics_text = get_metrics_text()
        if metrics_text:
            with st.expander("Relatório de classificação (versão antiga)"):
                st.code(metrics_text)

    st.divider()
    st.caption(
        "⚠️ Projeto acadêmico. O resultado é uma classificação preliminar e "
        "não substitui a avaliação de biólogos marinhos."
    )

tab_classify, tab_about = st.tabs(["🔍 Classificar imagem", "📖 Sobre o branqueamento"])

with tab_classify:
    st.subheader("Envie uma foto de coral")

    source = st.radio(
        "Fonte da imagem",
        ["Enviar arquivo", "Usar exemplo do dataset"],
        horizontal=True,
    )

    img = None
    img_name = None

    if source == "Enviar arquivo":
        uploaded = st.file_uploader(
            "Formatos aceitos: JPG, JPEG, PNG, WEBP", type=["jpg", "jpeg", "png", "webp"]
        )
        if uploaded:
            img = Image.open(uploaded)
            img_name = uploaded.name
    else:
        # Se existir a pasta imagens_teste (pacote da defesa), as 18 imagens do
        # conjunto de teste independente aparecem primeiro na lista.
        opcoes = {}
        if os.path.isdir(TEST_IMAGES_DIR):
            for nome in sorted(os.listdir(TEST_IMAGES_DIR)):
                if nome.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    opcoes[f"Teste: {nome}"] = os.path.join(TEST_IMAGES_DIR, nome)
        for nome in EXAMPLE_IMAGES:
            opcoes[nome] = os.path.join(EXAMPLES_DIR, nome)
        choice = st.selectbox("Escolha uma imagem de exemplo", list(opcoes))
        example_path = opcoes[choice]
        if os.path.exists(example_path):
            img = Image.open(example_path)
            img_name = choice

    if img is not None:
        model = get_model()
        label, prob_healthy, prob_bleaching = predict(img, model)
        confidence = max(prob_healthy, prob_bleaching)

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption=img_name, width="stretch")

        with col2:
            if label == "healthy":
                st.success(f"Classificação preliminar: **{LABEL_PT[label]}**")
            else:
                st.error(f"Classificação preliminar: **{LABEL_PT[label]}**")

            st.metric("Confiança", f"{confidence * 100:.1f}%")
            st.progress(confidence)

            st.write("**Probabilidades por classe:**")
            st.write(f"🟢 Saudável — {prob_healthy * 100:.1f}%")
            st.progress(prob_healthy)
            st.write(f"🔴 Branqueado — {prob_bleaching * 100:.1f}%")
            st.progress(prob_bleaching)

        st.info(LABEL_INFO[label])

        st.caption(
            "A confiança indica o quanto o modelo está certo da classe atribuída, "
            "e não a gravidade do branqueamento."
        )

        # --- Grad-CAM: mapa de calor mostrando onde o modelo "olhou" ---
        if st.checkbox("🔥 Mostrar mapa de calor (Grad-CAM)"):
            arr = keras_image.img_to_array(img.convert("RGB").resize((224, 224))) / 255.0
            arr = np.expand_dims(arr, axis=0)

            camada_conv = encontrar_ultima_camada_conv(model)
            mapa_calor = gerar_mapa_de_calor(arr, model, camada_conv, label)
            imagem_sobreposta = sobrepor_mapa_de_calor(img, mapa_calor)

            st.image(
                imagem_sobreposta,
                caption="Áreas em vermelho/amarelo pesaram mais na decisão do modelo",
                width="stretch",
            )

        # --- Local da coleta (simula um sistema de monitoramento em campo) ---
        local_nome = ""
        with st.expander("📍 Adicionar local da coleta (opcional)"):
            local_nome = st.text_input("Nome do local (ex: Recife de Fernando de Noronha)")
            col_lat, col_lon = st.columns(2)
            with col_lat:
                latitude = st.number_input(
                    "Latitude", value=None, format="%.6f", placeholder="Ex: -8.7619"
                )
            with col_lon:
                longitude = st.number_input(
                    "Longitude", value=None, format="%.6f", placeholder="Ex: -34.8729"
                )

            if latitude is not None and longitude is not None:
                st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=4)

        # Registra no histórico só quando a imagem ou o local mudam
        # (cada clique na tela recarrega o script e criava linhas repetidas).
        assinatura = (img_name, round(prob_healthy, 4), local_nome)
        if assinatura != st.session_state.get("ultima_assinatura"):
            if st.session_state.history and st.session_state.history[0]["Imagem"] == img_name:
                st.session_state.history.pop(0)
            st.session_state.history.insert(
                0,
                {
                    "Horário": datetime.now().strftime("%H:%M:%S"),
                    "Imagem": img_name,
                    "Resultado": LABEL_PT[label],
                    "Confiança": f"{confidence * 100:.1f}%",
                    "Local": local_nome or "-",
                },
            )
            st.session_state.ultima_assinatura = assinatura

    if st.session_state.history:
        st.divider()
        st.subheader("Histórico da sessão")
        st.dataframe(st.session_state.history, width="stretch", hide_index=True)

with tab_about:
    st.subheader("O que é o branqueamento de corais?")
    st.write(
        """
        O branqueamento ocorre quando corais expulsam as **zooxantelas**, algas
        microscópicas que vivem em seus tecidos e fornecem grande parte de sua
        cor e energia. Sem elas, o coral fica esbranquiçado e mais vulnerável a
        doenças e morte.

        **Principais causas:**
        - Aumento da temperatura da água do mar
        - Poluição e sedimentação costeira
        - Acidificação dos oceanos
        - Exposição excessiva à radiação solar

        **Por que monitorar importa:** recifes de coral sustentam cerca de 25%
        da biodiversidade marinha e protegem litorais da erosão. Ferramentas de
        classificação automática ajudam pesquisadores a acompanhar grandes
        volumes de imagens de forma mais rápida.
        """
    )
