import os
import sys
import numpy as np
import rasterio
import matplotlib.pyplot as plt

# Garante a importação do módulo pre_processamento_ndvi.py dentro da pasta Codigo
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from Codigo.pre_processamento_ndvi import carregar_imagem_raster
except ModuleNotFoundError:
    from pre_processamento_ndvi import carregar_imagem_raster


def calcular_ndvi(banda_red: np.ndarray, banda_nir: np.ndarray) -> np.ndarray:
    """
    NDVI = (NIR - RED) / (NIR + RED).  ATENÇÃO À ORDEM DOS ARGUMENTOS: (RED, NIR).
    Pixels sem dado (NaN) ou com NIR+RED <= 0 viram NaN (e NÃO 0.0, para não
    serem confundidos com "solo exposto" nas etapas seguintes).
    """
    red = banda_red.astype(np.float64)
    nir = banda_nir.astype(np.float64)

    numerador = nir - red
    denominador = nir + red

    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denominador > 0, numerador / denominador, np.nan)

    return np.clip(ndvi, -1.0, 1.0).astype(np.float32)

def calcular_delta_ndvi(ndvi_antes: np.ndarray, ndvi_depois: np.ndarray) -> np.ndarray:
    """
    Calcula a variação bitemporal do NDVI (NDVI_antes - NDVI_depois).
    Valores positivos altos indicam perda de vegetação (desmatamento / solo exposto).
    """
    return ndvi_antes - ndvi_depois


def salvar_geotiff(caminho_saida: str, matriz_dados: np.ndarray, metadados: dict):
    """
    Salva o resultado do Delta NDVI em formato GeoTIFF para ser consumido
    pelo Item 3 (Pós-processamento e vetorização dos pixels desmatados).
    """
    meta = metadados.copy()
    meta.update({
        'dtype': 'float32',
        'count': 1,
        'nodata': np.nan
    })

    # Garante a criação da pasta de saída
    os.makedirs(os.path.dirname(caminho_saida), exist_ok=True)

    with rasterio.open(caminho_saida, 'w', **meta) as dst:
        dst.write(matriz_dados.astype(np.float32), 1)

    print(f"[OK] Arquivo GeoTIFF gerado com sucesso em: {caminho_saida}")


def visualizar_comparativo_ndvi(ndvi_t1: np.ndarray, ndvi_t2: np.ndarray, delta_ndvi: np.ndarray, rotulo_t1: str, rotulo_t2: str):
    """
    Gera e salva os gráficos comparativos dos mapas de NDVI e da diferença bitemporal
    na pasta imagens/resultados/ para inclusão no relatório.
    """
    pasta_resultados = "imagens/resultados"
    os.makedirs(pasta_resultados, exist_ok=True)
    caminho_grafico = os.path.join(pasta_resultados, f"comparativo_ndvi_{rotulo_t1}_vs_{rotulo_t2}.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. NDVI Imagem Antiga
    im0 = axes[0].imshow(ndvi_t1, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[0].set_title(f"NDVI - Lábrea ({rotulo_t1})")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. NDVI Imagem Recente
    im1 = axes[1].imshow(ndvi_t2, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[1].set_title(f"NDVI - Lábrea ({rotulo_t2})")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Delta NDVI (Queda de Vegetação)
    im2 = axes[2].imshow(delta_ndvi, cmap='seismic', vmin=-1, vmax=1)
    axes[2].set_title("Diferença (\u0394 NDVI: Perda de Cobertura)")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    # Salva o gráfico antes de fechar a figura do matplotlib
    plt.savefig(caminho_grafico, dpi=300, bbox_inches='tight')
    print(f"[OK] Gráfico comparativo salvo com sucesso em: {caminho_grafico}")

    plt.close(fig)


def executar_pipeline_ndvi(caminho_antiga: str, caminho_recente: str, rotulo_antiga: str = "Antiga", rotulo_recente: str = "Recente"):
    """
    Função modular principal que executa o cálculo do NDVI bitemporal e gera as saídas.
    Pode ser chamada por qualquer outro script ou diretamente no terminal.
    """
    if not os.path.exists(caminho_antiga) or not os.path.exists(caminho_recente):
        print(f"[ERRO] Uma ou ambas as imagens não foram encontradas:\n- {caminho_antiga}\n- {caminho_recente}")
        sys.exit(1)

    print("--- Lendo imagens de satélite ---")
    dados_antiga, meta_antiga = carregar_imagem_raster(caminho_antiga)
    dados_recente, meta_recente = carregar_imagem_raster(caminho_recente)

    print(f"Dimensões Imagem {rotulo_antiga}: {dados_antiga.shape}")
    print(f"Dimensões Imagem {rotulo_recente}: {dados_recente.shape}")

    # Extração das bandas espectrais: Red (Banda 4 / índice 2) e NIR (Banda 8 / índice 3)
    try:
        red_antiga, nir_antiga = dados_antiga[2], dados_antiga[3]
        red_recente, nir_recente = dados_recente[2], dados_recente[3]
    except IndexError:
        print("\n[ERRO] A imagem lida possui menos de 4 bandas. É necessária a presença da banda NIR (B08).")
        sys.exit(1)

    print("\n--- Calculando NDVI bitemporal ---")
    ndvi_antiga = calcular_ndvi(red_antiga, nir_antiga)
    ndvi_recente = calcular_ndvi(red_recente, nir_recente)

    print("\n--- Calculando variação (\u0394 NDVI) ---")
    delta_ndvi = calcular_delta_ndvi(ndvi_antiga, ndvi_recente)

    print(f"NDVI Médio ({rotulo_antiga}): {np.nanmean(ndvi_antiga):.4f}")
    print(f"NDVI Médio ({rotulo_recente}): {np.nanmean(ndvi_recente):.4f}")
    print(f"Maior queda de NDVI (\u0394 Max): {np.nanmax(delta_ndvi):.4f}")

    # 1. Salva o GeoTIFF dinâmico para a etapa 3 (Pós-processamento e vetorização)
    caminho_saida_geotiff = f"imagens/resultados/delta_ndvi_{rotulo_antiga}_vs_{rotulo_recente}.tif"
    salvar_geotiff(caminho_saida_geotiff, delta_ndvi, meta_antiga)

    # 2. Gera e salva a imagem PNG comparativa dinâmica
    visualizar_comparativo_ndvi(ndvi_antiga, ndvi_recente, delta_ndvi, rotulo_antiga, rotulo_recente)




# =====================================================================
# SCRIPT PRINCIPAL
# =====================================================================
if __name__ == "__main__":
    # Definir caminhos e os rótulos (podem ser anos, datas...)
    rotulo_t1 = "2022"
    rotulo_t2 = "2026"
# PEGAR IMAGENS SEM NUVENS DE PREFERÊNCIA
    caminho_t1 = r"imagens/2022/2022-10-05_B04,B03,B02_M_[-64.81917962906812,-7.286239000776212,-64.77389717114136,-7.241321077349492].tiff"
    caminho_t2 = r"imagens/2026/2026-08-22_B04,B03,B02_M_[-64.81917962906812,-7.286239000776212,-64.77389717114136,-7.241321077349492].tiff"

    executar_pipeline_ndvi(caminho_t1, caminho_t2, rotulo_t1, rotulo_t2)
