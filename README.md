# 🪸 Detecção de Branqueamento de Corais com Redes Neurais Convolucionais

Trabalho de Conclusão de Curso em **Ciência da Computação** na **FAM – Faculdade de Americana**.

Este projeto usa uma **Rede Neural Convolucional (CNN)** para classificar fotos de corais como **saudáveis** ou **branqueados**. Ele inclui uma aplicação web em **Streamlit** que mostra a previsão e um **mapa de calor (Grad-CAM)** com as regiões da imagem que mais pesaram na decisão do modelo.

**Autores:** Caio Henrique Bortoleto e Gabryel Upton

---

## 📌 Sobre o problema

O branqueamento de corais acontece quando o coral, sob estresse (principalmente pelo aumento da temperatura da água), expulsa as algas simbiontes que vivem nos seus tecidos. Com isso ele perde a cor e a principal fonte de energia. Hoje o monitoramento costuma ser feito por análise visual de especialistas, o que é lento e difícil de escalar.

Este trabalho investiga se uma CNN treinada com uma base pequena de imagens consegue apoiar essa triagem de forma automática, com uma avaliação metodologicamente cuidadosa.

## ✨ Funcionalidades do app

- Envio de uma foto de coral ou escolha de uma imagem de exemplo
- Classificação **saudável x branqueado** com o nível de confiança
- **Mapa de calor Grad-CAM**, que mostra onde o modelo "olhou" para decidir
- Registro do **local da coleta** com visualização no mapa
- Histórico das análises feitas na sessão
- Barra lateral com as métricas do modelo
- Funciona **offline** (só o mapa do local da coleta precisa de internet)

## 🧠 Metodologia

### Base de dados
- 103 imagens (53 branqueadas e 50 saudáveis)
- Detecção de **duplicatas e quase-duplicatas**: foram encontrados 15 pares duplicados, que podiam vazar do treino para a validação
- Depois da limpeza ficaram **88 imagens únicas** (46 branqueadas e 42 saudáveis). Fotos da mesma cena foram mantidas no mesmo grupo na hora da divisão
- Divisão: **70 imagens para desenvolvimento** e **18 imagens para teste independente** (9 de cada classe), separadas antes de qualquer treino

### Modelos comparados
| Modelo | Descrição |
|---|---|
| **CNN própria** | 3 blocos Conv2D (32, 64 e 128 filtros) + MaxPooling, Dropout(0,4), Dense(128) e saída sigmoide |
| **MobileNetV2** | Transfer learning com a base pré-treinada no ImageNet congelada, GlobalAveragePooling, Dropout(0,2) e saída sigmoide |

### Treinamento
- Imagens em 224×224, normalizadas para [0, 1]
- *Data augmentation*: rotação, deslocamento, cisalhamento, zoom e espelhamento horizontal
- Adam (lr = 0,001), até 30 épocas com *EarlyStopping* (paciência 5)
- **Validação cruzada estratificada com 5 folds** no conjunto de desenvolvimento
- Seed fixa (42) para garantir a reprodutibilidade

## 📊 Resultados

### Validação cruzada (5 folds, base sem duplicatas)
| Modelo | Acurácia | F1 macro |
|---|---|---|
| CNN própria | 0,843 ± 0,060 | 0,840 ± 0,062 |
| MobileNetV2 | 0,800 ± 0,106 | 0,789 ± 0,126 |

### Conjunto de teste independente (18 imagens nunca vistas no treino)
| Modelo | Acurácia | F1 macro | AUC |
|---|---|---|---|
| **CNN própria** | **0,944** | **0,944** | **1,000** |
| MobileNetV2 | 0,833 | 0,833 | 0,877 |

A CNN própria errou só 1 das 18 imagens de teste (um coral saudável classificado como branqueado).

### Por que remover as duplicatas importa
Na base original, com duplicatas, a validação cruzada da CNN chegava a **0,914** de acurácia média, com um fold de 100%. Esse número era inflado, porque cópias da mesma foto acabavam ao mesmo tempo no treino e na validação. Depois da limpeza a média caiu para **0,843**, que é uma estimativa mais honesta do desempenho real.

> ⚠️ **Limitações:** a base é pequena (88 imagens únicas) e o teste tem 18 imagens. Os resultados são promissores, mas precisam ser confirmados com bases maiores e mais variadas antes de qualquer uso em campo.

## 🛠️ Tecnologias

Python 3.11 · TensorFlow / Keras · Streamlit · scikit-learn · NumPy · Pandas · Pillow · Matplotlib

## 🚀 Como executar

O código do app e os scripts de instalação estão na raiz deste repositório. O **pacote completo** (app, modelo treinado de 127 MB, resultados, imagens de teste e artigo) está no arquivo **`TCC_Corais_Defesa.zip`**, disponível na página de [Releases](../../releases/latest). O modelo passa do limite de 100 MB por arquivo do GitHub, por isso o pacote fica na Release.

### No Windows (jeito mais fácil)
1. Baixe o `TCC_Corais_Defesa.zip` em [Releases](../../releases/latest) e **descompacte**. Não rode de dentro do .zip
2. Instale o [Python 3.11](https://www.python.org/downloads/), marcando a opção **"Add python.exe to PATH"**
3. Dê dois cliques em **`instalar.bat`** e espere aparecer `TUDO OK`. Leva de 5 a 15 minutos e precisa de internet
4. Dê dois cliques em **`iniciar_app.bat`**. O navegador abre em `http://localhost:8501`

### Manualmente (qualquer sistema)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Para testar com imagens que o modelo nunca viu, use a opção **"Enviar arquivo"** e escolha uma foto da pasta `imagens_teste`. O nome de cada arquivo indica o rótulo correto.

## 📁 Conteúdo do pacote

```
TCC_Corais_Defesa/
├── app.py              # Aplicação Streamlit (previsão + Grad-CAM)
├── requirements.txt    # Dependências com versões fixadas
├── instalar.bat        # Cria o ambiente virtual e instala tudo (Windows)
├── iniciar_app.bat     # Abre o app (Windows)
├── LEIA-ME.txt         # Instruções rápidas
├── models/             # Modelo treinado (CNN, experimento v2)
├── results/            # Métricas exibidas no app
├── src/                # Imagens de exemplo do app
├── imagens_teste/      # 18 imagens do conjunto de teste independente
└── artigo/             # Versão final do artigo (PDF e Word)
```

## 📄 Artigo

A versão final do artigo científico (PDF e Word) está na pasta `artigo/`, dentro do `TCC_Corais_Defesa.zip` da [Release](../../releases/latest).

---

Desenvolvido por **Caio Henrique Bortoleto** e **Gabryel Upton** · Ciência da Computação · FAM – Faculdade de Americana
