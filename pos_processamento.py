"""
Etapa 3 — Pós-processamento.

Transforma o ΔNDVI gerado pela Etapa 2 em um mapa limpo de desmatamento e
produz os arquivos consumidos pela Etapa 4 (métricas) e pela Etapa 5 (relatório).

Pipeline (detalhes em Documentacao/03-arquitetura-pipeline.md, seção 5):

    1. Máscara de válidos  -> exclui nodata e pixels que não eram vegetação em t1
    2. Limiarização        -> ΔNDVI > limiar (fixo ou Otsu)
    3. Morfologia          -> abertura (remove ruído) + fechamento (preenche buracos)
    4. Filtro por área     -> remove manchas menores que a área mínima
    5. Saídas              -> máscara GeoTIFF, overlay PNG, estatísticas JSON, polígonos GeoJSON

Contratos (Documentacao/03-arquitetura-pipeline.md, seção 2):

    Entrada: delta_ndvi_<t1>_vs_<t2>.tif  (float32, 1 banda, NaN = nodata)
             ndvi_<t1>.tif                 (opcional, float32, 1 banda, NaN = nodata)
             imagem RGB de fundo           (opcional, apenas para o overlay)
    Saída:   mascara_desmatamento_<t1>_vs_<t2>.tif  (uint8: 1 = desmatamento, 0 = sem alteração, 255 = nodata)
             overlay_<t1>_vs_<t2>.png
             estatisticas_<t1>_vs_<t2>.json
             poligonos_<t1>_vs_<t2>.geojson

As funções de cálculo (seção "Funções puras") recebem e devolvem arrays NumPy,
sem leitura/escrita de arquivos (RNF-004), para facilitar a paralelização futura.

Uso pela linha de comando (a partir da pasta Codigo/):

    python pos_processamento.py imagens/resultados/delta_ndvi_2022_vs_2026.tif \
        --ndvi-t1 imagens/resultados/ndvi_2022.tif \
        --rgb "imagens/2026/<imagem natural color>.tiff"

    python pos_processamento.py --help   # lista todos os parâmetros
"""

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

# Garante codificação UTF-8 ou fallback no console Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import rasterio
from rasterio import features
from rasterio.warp import Resampling, reproject, transform_geom
from scipy import ndimage

# Valores da máscara de saída (contrato DT-08)
DESMATAMENTO = 1
SEM_ALTERACAO = 0
NODATA_MASCARA = 255

RAIO_TERRA_WEB_MERCATOR = 6378137.0


@dataclass
class ParametrosPosProcessamento:
    """Parâmetros calibráveis da Etapa 3 (valores iniciais definidos na DT-04 e DT-09)."""

    metodo_limiar: str = "fixo"   # "fixo" ou "otsu"
    limiar: float = 0.2           # usado quando metodo_limiar == "fixo"
    limiar_veg: float = 0.4       # NDVI_t1 mínimo para o pixel ser considerado vegetação
    raio_abertura: int = 1        # em pixels; 0 desativa
    raio_fechamento: int = 1      # em pixels; 0 desativa
    area_min_ha: float = 0.5      # manchas menores que isso são descartadas; 0 desativa


# =====================================================================
# FUNÇÕES PURAS (arrays NumPy -> arrays NumPy)
# =====================================================================

def mascara_validos(delta, ndvi_t1=None, limiar_veg=0.4):
    """
    Define quais pixels entram na análise.

    Retorna duas máscaras booleanas:
      - com_dado:   pixels com ΔNDVI válido (não NaN). Fora dela, a saída é NODATA.
      - analisavel: pixels com dado E que eram vegetação em t1 (NDVI_t1 >= limiar_veg).
                    Pixels com dado mas fora daqui (rio, cidade, solo já exposto) recebem 0.
    """
    com_dado = np.isfinite(delta)
    analisavel = com_dado.copy()

    if ndvi_t1 is not None:
        if ndvi_t1.shape != delta.shape:
            raise ValueError(f"ndvi_t1 {ndvi_t1.shape} e delta {delta.shape} têm dimensões diferentes.")
        com_dado &= np.isfinite(ndvi_t1)
        with np.errstate(invalid="ignore"):
            analisavel = com_dado & (ndvi_t1 >= limiar_veg)

    return com_dado, analisavel


def limiar_otsu(valores, n_bins=256):
    """
    Calcula o limiar de Otsu: o valor que maximiza a variância entre as duas classes
    do histograma. Implementado em NumPy puro.

    Observação: quando a classe "desmatamento" é muito pequena em relação ao total,
    o Otsu tende a separar ruído em vez de mudança real; por isso ele é usado como
    comparação ao limiar fixo (DT-04).
    """
    valores = np.asarray(valores, dtype=np.float64)
    valores = valores[np.isfinite(valores)]
    if valores.size == 0:
        raise ValueError("Não há valores válidos para calcular o limiar de Otsu.")
    if valores.min() == valores.max():
        return float(valores.min())

    hist, bordas = np.histogram(valores, bins=n_bins)
    centros = (bordas[:-1] + bordas[1:]) / 2.0

    peso_1 = np.cumsum(hist).astype(np.float64)        # pixels na classe "abaixo"
    peso_2 = peso_1[-1] - peso_1                        # pixels na classe "acima"
    soma_1 = np.cumsum(hist * centros)
    media_1 = soma_1 / np.maximum(peso_1, 1)
    media_2 = (soma_1[-1] - soma_1) / np.maximum(peso_2, 1)

    variancia_entre = peso_1 * peso_2 * (media_1 - media_2) ** 2
    indice = int(np.argmax(variancia_entre[:-1]))
    return float(bordas[indice + 1])


def limiarizar(delta, analisavel, metodo="fixo", limiar=0.2):
    """
    Segmenta o ΔNDVI: pixel analisável com ΔNDVI > limiar vira desmatamento.

    Retorna (mascara_bool, limiar_usado).
    """
    if metodo == "otsu":
        limiar = limiar_otsu(delta[analisavel])
    elif metodo != "fixo":
        raise ValueError(f"Método de limiar desconhecido: {metodo!r} (use 'fixo' ou 'otsu').")

    with np.errstate(invalid="ignore"):
        mascara = analisavel & (delta > limiar)
    return mascara, float(limiar)


def elemento_disco(raio):
    """Elemento estruturante circular de raio `raio` pixels (para morfologia)."""
    if raio <= 0:
        return None
    y, x = np.ogrid[-raio:raio + 1, -raio:raio + 1]
    return (x * x + y * y) <= raio * raio


def limpar_morfologia(mascara, raio_abertura=1, raio_fechamento=1, restringir_a=None):
    """
    Limpeza por morfologia matemática:
      - Abertura (erosão -> dilatação): remove pixels isolados e manchas finas (ruído).
      - Fechamento (dilatação -> erosão): preenche buracos e une partes de uma mesma mancha.

    A imagem é estendida com uma margem antes do fechamento para que as bordas
    não sejam corroídas. Se `restringir_a` for informado, o resultado é limitado
    a essa máscara (evita que o fechamento "invada" rio, cidade ou nodata).
    """
    resultado = mascara.astype(bool)

    disco = elemento_disco(raio_abertura)
    if disco is not None:
        resultado = ndimage.binary_opening(resultado, structure=disco)

    disco = elemento_disco(raio_fechamento)
    if disco is not None:
        r = raio_fechamento
        estendida = np.pad(resultado, r, mode="edge")
        estendida = ndimage.binary_closing(estendida, structure=disco)
        resultado = estendida[r:-r, r:-r]

    if restringir_a is not None:
        resultado &= restringir_a
    return resultado


def filtrar_por_area(mascara, area_min_ha, area_pixel_m2):
    """
    Rotula os componentes conexos (vizinhança 8) e remove as manchas menores que
    `area_min_ha`.

    Retorna (mascara_filtrada, rotulos, n_manchas), onde `rotulos` tem 0 no fundo
    e 1..n_manchas em cada mancha restante.
    """
    vizinhanca_8 = np.ones((3, 3), dtype=bool)
    rotulos, n = ndimage.label(mascara, structure=vizinhanca_8)

    if n > 0 and area_min_ha > 0:
        pixels_minimos = math.ceil(area_min_ha * 10_000 / area_pixel_m2)
        tamanhos = np.bincount(rotulos.ravel())
        manter = tamanhos >= pixels_minimos
        manter[0] = False  # fundo
        mascara = manter[rotulos]
        rotulos, n = ndimage.label(mascara, structure=vizinhanca_8)

    return rotulos > 0, rotulos, int(n)


def montar_mascara_saida(mascara, com_dado):
    """Converte a máscara booleana para o formato do contrato: 1 / 0 / 255."""
    saida = np.full(mascara.shape, NODATA_MASCARA, dtype=np.uint8)
    saida[com_dado] = SEM_ALTERACAO
    saida[mascara & com_dado] = DESMATAMENTO
    return saida


def calcular_estatisticas(rotulos, n_manchas, com_dado, analisavel, area_pixel_m2):
    """Números de área e manchas para o relatório (hectares)."""
    ha_por_pixel = area_pixel_m2 / 10_000
    pixels_desmatados = int(np.count_nonzero(rotulos))
    pixels_analisados = int(np.count_nonzero(analisavel))

    tamanhos_ha = np.bincount(rotulos.ravel())[1:] * ha_por_pixel if n_manchas else np.array([])

    return {
        "area_pixel_m2": round(float(area_pixel_m2), 4),
        "pixels_com_dado": int(np.count_nonzero(com_dado)),
        "pixels_analisados": pixels_analisados,
        "pixels_desmatados": pixels_desmatados,
        "area_analisada_ha": round(pixels_analisados * ha_por_pixel, 4),
        "area_desmatada_ha": round(pixels_desmatados * ha_por_pixel, 4),
        "percentual_da_area_analisada": round(100 * pixels_desmatados / pixels_analisados, 4) if pixels_analisados else 0.0,
        "n_manchas": n_manchas,
        "maior_mancha_ha": round(float(tamanhos_ha.max()), 4) if n_manchas else 0.0,
        "menor_mancha_ha": round(float(tamanhos_ha.min()), 4) if n_manchas else 0.0,
        "media_mancha_ha": round(float(tamanhos_ha.mean()), 4) if n_manchas else 0.0,
    }


def pos_processar(delta, area_pixel_m2, ndvi_t1=None, parametros=None):
    """
    Executa as etapas 1 a 4 do pós-processamento sobre arrays em memória.

    Retorna um dicionário com:
      mascara (uint8 1/0/255), rotulos (int), limiar_usado, estatisticas (dict),
      e as máscaras intermediárias (para inspeção/figuras).
    """
    p = parametros or ParametrosPosProcessamento()
    delta = np.asarray(delta, dtype=np.float32)

    com_dado, analisavel = mascara_validos(delta, ndvi_t1, p.limiar_veg)
    bruta, limiar_usado = limiarizar(delta, analisavel, p.metodo_limiar, p.limiar)
    limpa = limpar_morfologia(bruta, p.raio_abertura, p.raio_fechamento, restringir_a=analisavel)
    final, rotulos, n_manchas = filtrar_por_area(limpa, p.area_min_ha, area_pixel_m2)

    estatisticas = calcular_estatisticas(rotulos, n_manchas, com_dado, analisavel, area_pixel_m2)
    estatisticas["pixels_apos_limiar"] = int(np.count_nonzero(bruta))
    estatisticas["pixels_apos_morfologia"] = int(np.count_nonzero(limpa))

    return {
        "mascara": montar_mascara_saida(final, com_dado),
        "rotulos": rotulos,
        "limiar_usado": limiar_usado,
        "estatisticas": estatisticas,
        "intermediarias": {"analisavel": analisavel, "limiar": bruta, "morfologia": limpa, "final": final},
    }


# =====================================================================
# GEORREFERENCIAMENTO
# =====================================================================

def calcular_area_pixel_m2(meta):
    """
    Área real (m²) de um pixel no centro da imagem.

    - EPSG:3857 (Web Mercator) superestima áreas em 1/cos²(lat); corrige pelo
      cosseno da latitude do centro (~1,6% em Lábrea — problema P-10).
    - CRS geográfico (graus): converte graus para metros na latitude do centro.
    - Demais CRS projetados (ex.: UTM): usa o tamanho nominal do pixel.
    """
    t = meta["transform"]
    crs = meta.get("crs")
    area_nominal = abs(t.a * t.e)

    if crs is None:
        return area_nominal

    y_centro = t.f + t.e * meta["height"] / 2.0

    if crs.to_epsg() == 3857:
        lat = 2 * math.atan(math.exp(y_centro / RAIO_TERRA_WEB_MERCATOR)) - math.pi / 2
        return area_nominal * math.cos(lat) ** 2

    if crs.is_geographic:
        lat = math.radians(y_centro)
        return abs(t.a) * 111_320 * math.cos(lat) * abs(t.e) * 110_574

    return area_nominal


def mesma_grade(meta_a, meta_b, tolerancia=1e-6):
    """Verifica se dois rasters têm mesmo CRS, dimensões e transform."""
    if (meta_a["width"], meta_a["height"]) != (meta_b["width"], meta_b["height"]):
        return False
    if meta_a.get("crs") != meta_b.get("crs"):
        return False
    return meta_a["transform"].almost_equals(meta_b["transform"], precision=tolerancia)


# =====================================================================
# LEITURA E ESCRITA
# =====================================================================

def ler_banda(caminho):
    """Lê a banda 1 de um GeoTIFF como float32, convertendo o valor de nodata em NaN."""
    with rasterio.open(caminho) as src:
        dados = src.read(1).astype(np.float32)
        meta = src.meta.copy()
        if src.nodata is not None and not np.isnan(src.nodata):
            dados[dados == src.nodata] = np.nan
    return dados, meta


def ler_rgb_na_grade(caminho, meta_ref):
    """
    Lê as 3 primeiras bandas de uma imagem (ex.: "Natural Color" B04, B03, B02) e,
    se necessário, reprojeta para a grade de referência. Retorna array (H, W, 3) uint8.
    """
    with rasterio.open(caminho) as src:
        if src.count < 3:
            raise ValueError(f"A imagem de fundo precisa de pelo menos 3 bandas: {caminho}")
        meta_src = src.meta.copy()
        if mesma_grade(meta_src, meta_ref):
            rgb = src.read([1, 2, 3])
        else:
            rgb = np.zeros((3, meta_ref["height"], meta_ref["width"]), dtype=src.dtypes[0])
            for i in range(3):
                reproject(
                    source=rasterio.band(src, i + 1),
                    destination=rgb[i],
                    dst_transform=meta_ref["transform"],
                    dst_crs=meta_ref["crs"],
                    resampling=Resampling.bilinear,
                )

    rgb = np.transpose(rgb, (1, 2, 0))
    if rgb.dtype != np.uint8:  # ex.: refletância float -> realce simples para exibição
        rgb = rgb.astype(np.float32)
        p2, p98 = np.nanpercentile(rgb, [2, 98])
        rgb = np.clip((rgb - p2) / max(p98 - p2, 1e-6) * 255, 0, 255).astype(np.uint8)
    return rgb


def salvar_mascara_geotiff(caminho, mascara, meta_ref):
    """Grava a máscara uint8 (1/0/255) na mesma grade da entrada."""
    meta = meta_ref.copy()
    meta.update(driver="GTiff", dtype="uint8", count=1, nodata=NODATA_MASCARA, compress="lzw")
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    with rasterio.open(caminho, "w", **meta) as dst:
        dst.write(mascara, 1)


def vetorizar(rotulos, area_pixel_m2, transform, crs):
    """
    Converte cada mancha em um polígono GeoJSON (coordenadas em WGS84 / EPSG:4326,
    para abrir direto no QGIS ou no geojson.io). Propriedades: id e área em hectares.
    """
    tamanhos = np.bincount(rotulos.ravel())
    poligonos = []
    for geometria, valor in features.shapes(rotulos.astype(np.int32), mask=rotulos > 0, transform=transform):
        if crs is not None:
            geometria = transform_geom(crs, "EPSG:4326", geometria)
        poligonos.append({
            "type": "Feature",
            "properties": {
                "id": int(valor),
                "area_ha": round(float(tamanhos[int(valor)] * area_pixel_m2 / 10_000), 4),
            },
            "geometry": geometria,
        })
    return {"type": "FeatureCollection", "features": poligonos}


def gerar_overlay(caminho, mascara, rgb=None, delta=None, titulo=""):
    """
    Figura para o relatório: à esquerda o fundo (RGB de t2 ou ΔNDVI), à direita o
    mesmo fundo com as áreas detectadas em vermelho.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    desmatado = mascara == DESMATAMENTO
    camada = np.zeros((*mascara.shape, 4), dtype=np.float32)
    camada[desmatado] = (1.0, 0.0, 0.0, 0.55)

    fig, eixos = plt.subplots(1, 2, figsize=(14, 7))
    for eixo in eixos:
        if rgb is not None:
            eixo.imshow(rgb)
        elif delta is not None:
            eixo.imshow(delta, cmap="gray", vmin=-1, vmax=1)
        eixo.axis("off")

    eixos[0].set_title("Imagem t2" if rgb is not None else "ΔNDVI")
    eixos[1].imshow(camada)
    eixos[1].set_title("Desmatamento detectado")
    if titulo:
        fig.suptitle(titulo)

    plt.tight_layout()
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)


def salvar_json(caminho, conteudo):
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(conteudo, f, ensure_ascii=False, indent=2)


def rotulo_do_arquivo(caminho_delta):
    """Extrai '<t1>_vs_<t2>' de 'delta_ndvi_<t1>_vs_<t2>.tif'."""
    nome = os.path.splitext(os.path.basename(caminho_delta))[0]
    encontrado = re.match(r"delta_ndvi_(.+)$", nome)
    return encontrado.group(1) if encontrado else nome


# =====================================================================
# ORQUESTRAÇÃO
# =====================================================================

def executar_pos_processamento(caminho_delta, caminho_ndvi_t1=None, caminho_rgb=None,
                               pasta_saida="imagens/resultados", parametros=None,
                               rotulo=None, gerar_geojson=True):
    """
    Executa a Etapa 3 completa a partir de arquivos e grava as quatro saídas.
    Retorna o dicionário de estatísticas (o mesmo gravado no JSON).
    """
    p = parametros or ParametrosPosProcessamento()
    rotulo = rotulo or rotulo_do_arquivo(caminho_delta)

    delta, meta = ler_banda(caminho_delta)

    ndvi_t1 = None
    if caminho_ndvi_t1:
        ndvi_t1, meta_ndvi = ler_banda(caminho_ndvi_t1)
        if not mesma_grade(meta, meta_ndvi):
            raise ValueError("ndvi_t1 e delta não estão na mesma grade (contrato DT-08).")

    area_pixel_m2 = calcular_area_pixel_m2(meta)
    resultado = pos_processar(delta, area_pixel_m2, ndvi_t1, p)
    mascara = resultado["mascara"]

    caminhos = {
        "mascara": os.path.join(pasta_saida, f"mascara_desmatamento_{rotulo}.tif"),
        "overlay": os.path.join(pasta_saida, f"overlay_{rotulo}.png"),
        "estatisticas": os.path.join(pasta_saida, f"estatisticas_{rotulo}.json"),
    }
    if gerar_geojson:
        caminhos["poligonos"] = os.path.join(pasta_saida, f"poligonos_{rotulo}.geojson")

    salvar_mascara_geotiff(caminhos["mascara"], mascara, meta)

    rgb = ler_rgb_na_grade(caminho_rgb, meta) if caminho_rgb else None
    gerar_overlay(caminhos["overlay"], mascara, rgb=rgb, delta=delta, titulo=f"Desmatamento — {rotulo}")

    if gerar_geojson:
        salvar_json(caminhos["poligonos"], vetorizar(resultado["rotulos"], area_pixel_m2, meta["transform"], meta.get("crs")))

    estatisticas = {
        "rotulo": rotulo,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "entradas": {"delta": caminho_delta, "ndvi_t1": caminho_ndvi_t1, "rgb": caminho_rgb},
        "parametros": asdict(p),
        "restricao_vegetacao_aplicada": ndvi_t1 is not None,
        "limiar_usado": round(resultado["limiar_usado"], 6),
        "crs": str(meta.get("crs")),
        **resultado["estatisticas"],
        "saidas": caminhos,
    }
    salvar_json(caminhos["estatisticas"], estatisticas)
    return estatisticas


def _argumentos():
    padrao = ParametrosPosProcessamento()
    parser = argparse.ArgumentParser(
        description="Etapa 3 - Pos-processamento: Delta NDVI -> mascara de desmatamento + produtos.")
    parser.add_argument("delta", help="Caminho do delta_ndvi_<t1>_vs_<t2>.tif (saida da Etapa 2)")
    parser.add_argument("--ndvi-t1", help="ndvi_<t1>.tif, para restringir a pixels que eram vegetacao (recomendado)")
    parser.add_argument("--rgb", help="Imagem de fundo para o overlay (ex.: Natural Color de t2)")
    parser.add_argument("--saida", default="imagens/resultados", help="Pasta de saida (padrao: %(default)s)")
    parser.add_argument("--rotulo", help="Rotulo das saidas (padrao: extraido do nome do arquivo delta)")
    parser.add_argument("--metodo", choices=["fixo", "otsu"], default=padrao.metodo_limiar, help="Metodo de limiarizacao (padrao: %(default)s)")
    parser.add_argument("--limiar", type=float, default=padrao.limiar, help="Limiar do Delta NDVI para o metodo fixo (padrao: %(default)s)")
    parser.add_argument("--limiar-veg", type=float, default=padrao.limiar_veg, help="NDVI_t1 minimo para ser vegetacao (padrao: %(default)s)")
    parser.add_argument("--raio-abertura", type=int, default=padrao.raio_abertura, help="Raio da abertura em px; 0 desativa (padrao: %(default)s)")
    parser.add_argument("--raio-fechamento", type=int, default=padrao.raio_fechamento, help="Raio do fechamento em px; 0 desativa (padrao: %(default)s)")
    parser.add_argument("--area-min-ha", type=float, default=padrao.area_min_ha, help="Area minima da mancha em ha; 0 desativa (padrao: %(default)s)")
    parser.add_argument("--sem-geojson", action="store_true", help="Nao gerar o arquivo de poligonos")
    return parser.parse_args()


if __name__ == "__main__":
    args = _argumentos()
    parametros = ParametrosPosProcessamento(
        metodo_limiar=args.metodo,
        limiar=args.limiar,
        limiar_veg=args.limiar_veg,
        raio_abertura=args.raio_abertura,
        raio_fechamento=args.raio_fechamento,
        area_min_ha=args.area_min_ha,
    )
    stats = executar_pos_processamento(
        args.delta, args.ndvi_t1, args.rgb, args.saida, parametros, args.rotulo, not args.sem_geojson)

    print(f"--- Pós-processamento: {stats['rotulo']} ---")
    print(f"Limiar usado ({parametros.metodo_limiar}): {stats['limiar_usado']:.4f}")
    print(f"Área analisada: {stats['area_analisada_ha']:.2f} ha")
    print(f"Área desmatada: {stats['area_desmatada_ha']:.2f} ha ({stats['percentual_da_area_analisada']:.2f}%)")
    print(f"Manchas: {stats['n_manchas']} (maior: {stats['maior_mancha_ha']:.2f} ha)")
    for nome, caminho in stats["saidas"].items():
        print(f"[OK] {nome}: {caminho}")
