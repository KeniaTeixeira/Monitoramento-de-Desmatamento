# Monitoramento de Vegetação por Imagens de Satélite 

Aplicação desenvolvida em Python e Streamlit para análise de alterações na cobertura vegetal utilizando imagens de satélite Sentinel-2.

O sistema permite comparar imagens de diferentes datas, identificar regiões com indícios de perda de vegetação e visualizar os resultados por meio de mapas e métricas de validação.

## Funcionalidades

- Upload de imagens de satélite no formato GeoTIFF.
- Comparação entre imagens de datas diferentes.
- Cálculo do NDVI e da diferença entre os índices (ΔNDVI).
- Identificação de possíveis áreas com redução da vegetação.
- Visualização dos resultados em mapas.
- Validação utilizando dados de referência do PRODES.
- Cálculo de métricas como precisão, recall, F1-score e IoU.

## Tecnologias utilizadas

- **Python**
- **Streamlit** — interface web.
- **Rasterio** — leitura e manipulação de imagens geoespaciais.
- **NumPy** — operações matriciais.
- **GeoPandas** — manipulação de dados geográficos.
- **SciPy** — processamento de imagens.

## Como executar

### 1. Clone o repositório

```bash
git clone https://github.com/KeniaTeixeira/Monitoramento-de-Desmatamento.git
cd Monitoramento-de-Desmatamento
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Execute a aplicação

```bash
streamlit run app.py
```

A aplicação será aberta no navegador, geralmente no endereço `http://localhost:8501`.

## Como utilizar

**1. Envie as imagens**

Na interface, selecione uma imagem antiga e uma imagem recente, ambas no formato GeoTIFF.

**2. Configure as bandas**

Para imagens Sentinel-2 com as bandas organizadas na ordem B02, B03, B04 e B08, utilize:

- Vermelho (Red): banda 3 — B04.
- Infravermelho próximo (NIR): banda 4 — B08.

**3. Configure os parâmetros**

Ajuste os limiares e demais parâmetros de processamento conforme a análise desejada.

**4. Execute a análise**

Inicie o processamento para calcular o NDVI, comparar as datas e identificar possíveis alterações na vegetação.

**5. Consulte os resultados**

Visualize os mapas gerados e, quando disponível, utilize um arquivo de referência do PRODES no formato GeoPackage para realizar a validação e consultar as métricas de desempenho.

------

**Sobre o projeto acadêmico**

Este repositório apresenta uma parte da solução desenvolvida em equipe no Trabalho Interdisciplinar VI (TI6), do curso de Ciência da Computação da PUC Minas, com foco na interface da aplicação, no processamento das imagens e na visualização e validação dos resultados.
