import os
import numpy as np
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt

def carregar_imagem_raster(caminho_arquivo):
    """
    Realiza a leitura do arquivo .TIF geoespacial multiespectral.
    Retorna a matriz de bandas normalizada e os metadados do arquivo.
    """
    if not os.path.exists(caminho_arquivo):
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho_arquivo}")

    with rasterio.open(caminho_arquivo) as src:
        # Lê todas as bandas para uma matriz NumPy: shape (bandas, altura, largura)
        dados = src.read()
        metadados = src.meta.copy()

    # Conversão para ponto flutuante para evitar overflow em cálculos matemáticos
    dados = dados.astype(np.float32)

    return dados, metadados


def calcular_ndvi(banda_red, banda_nir):
    """
    Calcula o Normalized Difference Vegetation Index (NDVI):
    NDVI = (NIR - Red) / (NIR + Red)
    Trata divisões por zero e valores nodata.
    """
    numerador = banda_nir - banda_red
    denominador = banda_nir + banda_red

    # Evita divisão por zero atribuindo NaN onde o denominador for nulo
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where(denominador != 0, numerador / denominador, np.nan)

    # Restringe matematicamente o NDVI ao intervalo válido [-1.0, 1.0]
    ndvi = np.clip(ndvi, -1.0, 1.0)
    return ndvi


def identificar_pixels_desmatamento(ndvi, banda_red, limiar_ndvi=0.3, limiar_red=0.15):
    """
    Identifica pixels com características de desmatamento/solo exposto.
    Vegetação densa/saudável apresenta alto NDVI.
    Áreas desmatadas/solo exposto apresentam queda no NDVI e maior reflectância no Red[cite: 34, 42].
    """
    # Condição: NDVI abaixo do limiar de cobertura vegetal densa e resposta alta no espectro vermelho
    mascara_desmatamento = (ndvi < limiar_ndvi) & (banda_red > limiar_red)
    
    total_pixels_validos = np.count_nonzero(~np.isnan(ndvi))
    total_pixels_desmatamento = np.count_nonzero(mascara_desmatamento)
    
    porcentagem_area = (total_pixels_desmatamento / total_pixels_validos) * 100 if total_pixels_validos > 0 else 0
    
    return mascara_desmatamento, total_pixels_desmatamento, porcentagem_area


def visualizar_resultados(composicao_rgb, ndvi, mascara_desmatamento):
    """
    Gera gráficos comparativos para validação visual dos resultados.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Composição Cor Real (RGB)
    axes[0].imshow(composicao_rgb)
    axes[0].set_title("Composição Cor Real (RGB)")
    axes[0].axis("off")

    # 2. Mapa de NDVI
    im_ndvi = axes[1].imshow(ndvi, cmap='RdYlGn', vmin=-0.2, vmax=0.9)
    axes[1].set_title("NDVI Calculado")
    axes[1].axis("off")
    fig.colorbar(im_ndvi, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Máscara Binária de Desmatamento
    axes[2].imshow(mascara_desmatamento, cmap='Reds')
    axes[2].set_title("Pixels Detectados: Desmatamento / Solo Exposto")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()


# =====================================================================
# SCRIPT DE TESTE LOCAL
# =====================================================================
def criar_imagem_sintetica_para_teste(nome_arquivo="teste_multiespectral.tif"):
    """
    Cria localmente uma imagem .TIF sintética com 4 bandas (Blue, Green, Red, NIR)[cite: 59, 122],
    simulando uma área de floresta preservada com uma clareira de solo exposto/desmatamento.
    """
    altura, largura = 250, 250
    transform = rasterio.transform.from_origin(500000, 9000000, 10, 10)  # Resolução espacial de 10m

    # Criar 4 bandas com base 0
    # Banda 1: Blue, Banda 2: Green, Banda 3: Red, Banda 4: NIR[cite: 59]
    dados = np.zeros((4, altura, largura), dtype=np.float32)

    # Padrão Floresta Preservada:
    # Absorve Red (clorofila) e reflete fortemente NIR[cite: 34]
    dados[0, :, :] = 0.05  # Blue
    dados[1, :, :] = 0.08  # Green
    dados[2, :, :] = 0.04  # Red (baixo)[cite: 34]
    dados[3, :, :] = 0.65  # NIR (alto)[cite: 34]

    # Padrão Clareira / Solo Exposto (Quadrante central simulando desmatamento):
    # Alta reflectância no visível e no solo, sem o pico clássico de absorção/espalhamento da vegetação[cite: 34]
    dados[0, 80:170, 80:170] = 0.15  # Blue
    dados[1, 80:170, 80:170] = 0.20  # Green
    dados[2, 80:170, 80:170] = 0.28  # Red (elevado)[cite: 34]
    dados[3, 80:170, 80:170] = 0.32  # NIR moderado

    metadados = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'nodata': None,
        'width': largura,
        'height': altura,
        'count': 4,
        'crs': 'EPSG:32720',  # Exemplo UTM
        'transform': transform
    }

    with rasterio.open(nome_arquivo, 'w', **metadados) as dst:
        dst.write(dados)

    print(f"[TESTE] Imagem sintética gerada com sucesso: {nome_arquivo}")


if __name__ == "__main__":
    caminho_teste = "teste_multiespectral.tif"

    # 1. Gera o arquivo TIFF sintético para validar o ambiente local
    criar_imagem_sintetica_para_teste(caminho_teste)

    # 2. Leitura da imagem
    dados_raster, metadados = carregar_imagem_raster(caminho_teste)
    print(f"\nDimensões da imagem lida (Bandas, Altura, Largura): {dados_raster.shape}")
    print(f"Sistema de Coordenadas de Referência (CRS): {metadados['crs']}")

    # 3. Mapeamento das bandas espectrais:
    # Banda 3: Red (índice 2) | Banda 4: NIR (índice 3)[cite: 41, 59]
    banda_red = dados_raster[2]
    banda_nir = dados_raster[3]

    # 4. Cálculo do NDVI
    matriz_ndvi = calcular_ndvi(banda_red, banda_nir)
    print(f"NDVI Médio: {np.nanmean(matriz_ndvi):.4f}")
    print(f"NDVI Máximo: {np.nanmax(matriz_ndvi):.4f} | NDVI Mínimo: {np.nanmin(matriz_ndvi):.4f}")

    # 5. Segmentação e contagem dos pixels de desmatamento
    mascara_desmatamento, total_pixels, pct_area = identificar_pixels_desmatamento(
        matriz_ndvi, banda_red, limiar_ndvi=0.3, limiar_red=0.15
    )
    print(f"Total de Pixels Detectados como Desmatamento: {total_pixels}")
    print(f"Extensão do Desmatamento na Cena: {pct_area:.2f}%")

    # 6. Preparação da Composição Cor Real (RGB: bandas 3, 2, 1)[cite: 39, 41]
    # Normalização de 0 a 1 para renderização do matplotlib
    rgb = np.stack([dados_raster[2], dados_raster[1], dados_raster[0]], axis=-1)
    rgb_normalizado = np.clip(rgb / np.max(rgb), 0, 1)

    # 7. Exibição gráfica dos testes
    visualizar_resultados(rgb_normalizado, matriz_ndvi, mascara_desmatamento)