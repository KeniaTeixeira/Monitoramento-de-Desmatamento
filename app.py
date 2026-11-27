import io
import tempfile
import zipfile
import re
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from sklearn.metrics import confusion_matrix

import ndvi
import pos_processamento as pp

st.set_page_config(page_title="Monitoramento de Desmatamento", page_icon="🌳", layout="wide")

PRESETS = {
    "B02, B03, B04, B08  (Azul, Verde, Vermelho, NIR)": dict(red=3, nir=4, rgb=(3, 2, 1)),
    "B04, B03, B02, B08  (Vermelho, Verde, Azul, NIR)": dict(red=1, nir=4, rgb=(1, 2, 3)),
    "Personalizado": None,
}

# Funções auxiliares
def info_raster(upload):
    with MemoryFile(upload.getvalue()) as mf, mf.open() as src:
        res = abs(src.transform.a)
        return dict(bandas=src.count, dtype=src.dtypes[0], crs=str(src.crs), res=res,
                    tam=f"{src.width}×{src.height}", nodata=src.nodata)


def ler_banda(caminho, idx, meta_destino=None):
    """Lê uma banda como float32 (NaN = sem dado) e, se preciso, reprojeta para a grade de t1."""
    with rasterio.open(caminho) as src:
        if not 1 <= idx <= src.count:
            raise ValueError(f"Banda {idx} não existe: o arquivo tem {src.count} banda(s).")
        dados = src.read(idx, masked=True).astype("float32").filled(np.nan)
        if src.nodata is None:       
            dados[dados == 0] = np.nan
        meta = src.meta.copy()
        if meta_destino is None:
            return dados, meta
        destino = np.full((meta_destino["height"], meta_destino["width"]), np.nan, dtype=np.float32)
        reproject(source=dados, destination=destino, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=np.nan, dst_transform=meta_destino["transform"], dst_crs=meta_destino["crs"],
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
        return destino, meta_destino


def normalizar_rgb(canais):
    pilha = np.stack(canais, axis=-1).astype(np.float32)
    rgb = np.zeros_like(pilha)
    for i in range(3):
        c = pilha[..., i]
        v = c[np.isfinite(c)]
        if v.size == 0:
            continue
        p2, p98 = np.percentile(v, [2, 98])
        if p98 <= p2:
            p98 = p2 + 1e-6
        rgb[..., i] = np.clip((c - p2) / (p98 - p2), 0, 1)
    rgb[~np.isfinite(rgb)] = 0
    return rgb


def figura_mapas(rgb1, rgb2, delta, mascara, limiar):
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    ax[0, 0].imshow(rgb1); ax[0, 0].set_title("Imagem antiga (RGB)")
    ax[0, 1].imshow(rgb2); ax[0, 1].set_title("Imagem recente (RGB)")
    im = ax[1, 0].imshow(delta, cmap="RdYlGn_r", vmin=-0.6, vmax=0.6)
    ax[1, 0].set_title("ΔNDVI = antes − depois (vermelho = perda de vegetação)")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046, pad=0.02)
    ax[1, 1].imshow(rgb2)
    det = np.ma.masked_where(mascara != pp.DESMATAMENTO, np.ones(mascara.shape))
    ax[1, 1].imshow(det, cmap="autumn", alpha=0.7, vmin=0, vmax=1)
    ax[1, 1].set_title("Detecção (vermelho) sobre a imagem recente")
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    return fig


def figura_histograma(delta, limiar):
    fig, ax = plt.subplots(figsize=(7, 3))
    v = delta[np.isfinite(delta)]
    ax.hist(v, bins=120, range=(-1, 1), color="#4a7c59")
    ax.axvline(limiar, color="red", ls="--", label=f"limiar = {limiar:.2f}")
    ax.set_yscale("log"); ax.set_xlabel("ΔNDVI"); ax.set_ylabel("pixels (log)"); ax.legend()
    fig.tight_layout()
    return fig


def figura_erros(rgb2, mascara, gt, grandes, px_m2):
    pred = mascara == pp.DESMATAMENTO
    if grandes:
        pred = pp.filtrar_por_area(pred, 6.25, px_m2)[0]
    ref = gt == 1
    cam = np.zeros((*pred.shape, 4), np.float32)
    cam[pred & ref] = (0.1, 0.8, 0.1, 0.75)     # acerto
    cam[pred & ~ref] = (1.0, 0.1, 0.1, 0.75)    # falso positivo
    cam[~pred & ref] = (0.1, 0.3, 1.0, 0.75)    # omissão
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(rgb2); ax.imshow(cam); ax.axis("off")
    ax.legend(handles=[Patch(color=(0.1, 0.8, 0.1), label="Acerto"),
                       Patch(color=(1, 0.1, 0.1), label="Falso positivo (detectou, PRODES não tem)"),
                       Patch(color=(0.1, 0.3, 1), label="Omissão (PRODES tem, não detectou)")],
              loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
    fig.tight_layout()
    return fig


def processar(up1, up2, red, nir, rgb, params, ndvi2_max=1.0):
    """Roda NDVI + pós-processamento e devolve tudo em memória (sobrevive aos reruns do Streamlit)."""
    with tempfile.TemporaryDirectory(prefix="desmat_") as tmp:
        p1, p2 = Path(tmp) / "t1.tif", Path(tmp) / "t2.tif"
        p1.write_bytes(up1.getvalue()); p2.write_bytes(up2.getvalue())

        r1, meta = ler_banda(str(p1), red)
        n1, _ = ler_banda(str(p1), nir)
        r2, _ = ler_banda(str(p2), red, meta)
        n2, _ = ler_banda(str(p2), nir, meta)
        rgb1 = normalizar_rgb([ler_banda(str(p1), b)[0] for b in rgb])
        rgb2 = normalizar_rgb([ler_banda(str(p2), b, meta)[0] for b in rgb])

        nd1 = ndvi.calcular_ndvi(r1, n1)          # ordem: (RED, NIR)
        nd2 = ndvi.calcular_ndvi(r2, n2)
        delta = ndvi.calcular_delta_ndvi(nd1, nd2)

        # Só conta como perda se, depois, a área deixou de ter vegetação densa (NDVI_t2 baixo).
        delta_det = delta
        if ndvi2_max < 1.0:
            delta_det = np.where(nd2 <= ndvi2_max, delta, np.where(np.isfinite(delta), 0.0, np.nan)).astype(np.float32)

        d_tif, n_tif = str(Path(tmp) / "delta_ndvi.tif"), str(Path(tmp) / "ndvi_t1.tif")
        ndvi.salvar_geotiff(d_tif, delta_det, meta)
        ndvi.salvar_geotiff(n_tif, nd1, meta)

        stats = pp.executar_pos_processamento(d_tif, n_tif, None, tmp, params, "analise", True)
        with rasterio.open(stats["saidas"]["mascara"]) as s:
            mascara = s.read(1).astype(np.uint8)

        buf = io.BytesIO()
        arquivos = {**stats["saidas"], "delta": d_tif, "ndvi_t1": n_tif}
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for caminho in arquivos.values():
                zf.write(caminho, arcname=Path(caminho).name)

    return dict(rgb1=rgb1, rgb2=rgb2, delta=delta, delta_det=delta_det, nd1=nd1, params=params,
                mascara=mascara, stats=stats, meta=meta,
                zip=buf.getvalue(), ndvi_medio=(float(np.nanmean(nd1)), float(np.nanmean(nd2))))


@st.cache_data(show_spinner="Lendo camada de referência...")
def ler_referencia(nome, dados):
    with tempfile.TemporaryDirectory() as tmp:
        caminho = Path(tmp) / ("ref" + (Path(nome).suffix.lower() or ".zip"))
        caminho.write_bytes(dados)
        gdf = gpd.read_file(caminho)
    if gdf.empty:
        raise ValueError("A camada de referência está vazia.")
    if gdf.crs is None:
        raise ValueError("A camada de referência não tem CRS definido.")
    return gdf


def filtrar_referencia_por_area(gdf, area_min_ha=6.25):
    """
    Filtra polígonos da referência pela área mínima, em hectares.
    A área é calculada em uma projeção UTM estimada para a região,
    nunca diretamente em graus (EPSG:4326).
    Multipartes são separadas para que cada mancha seja avaliada individualmente.
    """
    if gdf.empty:
        return gdf.copy(), 0

    crs_metrico = gdf.estimate_utm_crs()
    if crs_metrico is None:
        raise ValueError("Não foi possível estimar um CRS métrico para calcular a área da referência.")

    gdf_m = gdf.to_crs(crs_metrico).explode(index_parts=False)
    quantidade_original = len(gdf_m)
    gdf_m = gdf_m[gdf_m.geometry.area >= area_min_ha * 10_000].copy()
    removidos = quantidade_original - len(gdf_m)
    return gdf_m, removidos


def rasterizar(gdf, meta):
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(meta["crs"].to_wkt())
    formas = [(g, 1) for g in gdf.geometry]
    if not formas:
        return np.zeros((meta["height"], meta["width"]), np.uint8)
    return rasterize(formas, out_shape=(meta["height"], meta["width"]), transform=meta["transform"],
                     fill=0, dtype="uint8")


def validar(mascara, gt, px_m2, tol, so_grandes):
    valido = mascara != pp.NODATA_MASCARA
    pred = mascara == pp.DESMATAMENTO
    if so_grandes:
        pred = pp.filtrar_por_area(pred, 6.25, px_m2)[0]
    ref = gt == 1
    cm = confusion_matrix(ref[valido], pred[valido], labels=[False, True])
    tn, fp, fn, tp = cm.ravel()
    uniao = tp + fp + fn
    res = dict(cm=cm, iou=tp / uniao if uniao else 0.0, acc=(tp + tn) / cm.sum(),
               prec=tp / (tp + fp) if tp + fp else 0.0, rec=tp / (tp + fn) if tp + fn else 0.0)
    if tol > 0:
        disco = pp.elemento_disco(tol)
        ref_d = ndimage.binary_dilation(ref, structure=disco)
        pred_d = ndimage.binary_dilation(pred, structure=disco)
        res["prec_tol"] = (pred & ref_d & valido).sum() / max((pred & valido).sum(), 1)
        res["rec_tol"] = (ref & pred_d & valido).sum() / max((ref & valido).sum(), 1)
    f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    res["f1"] = f(res["prec"], res["rec"])
    res["ha_pred"] = pred[valido].sum() * px_m2 / 1e4
    res["ha_ref"] = ref[valido].sum() * px_m2 / 1e4
    return res

# ----------------------  Visual
# ------------------------------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.4rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0f3d26 0%,#2f7d4f 60%,#7bb661 100%); color:#fff;
       padding: 22px 28px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {margin:0; font-size: 1.9rem; color:#fff;}
.hero p {margin:4px 0 0; opacity:.85; font-size:.95rem;}
.card {border-radius: 14px; padding: 14px 18px; background: rgba(127,127,127,.09);
       border: 1px solid rgba(127,127,127,.18); border-left: 6px solid var(--c,#2f7d4f);}
.card .v {font-size: 1.85rem; font-weight: 700; line-height: 1.15;}
.card .l {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
.card .s {font-size: .78rem; opacity: .75; margin-top: 2px;}
.passos {display:flex; gap:14px; margin-top:10px; flex-wrap:wrap;}
.passo {flex:1; min-width:180px; text-align:center; padding:26px 12px; border-radius:16px;
        background: rgba(127,127,127,.09); border:1px dashed rgba(127,127,127,.35);}
.passo .n {font-size:2.2rem;} .passo .t {font-weight:600; margin-top:6px;}
.chips {display:flex; flex-wrap:wrap; gap:12px; margin:14px 0 18px;}
.chip {display:inline-block; padding:6px 16px; border-radius:999px; font-size:.85rem;
       background: rgba(47,125,79,.15); border:1px solid rgba(47,125,79,.35);}
section[data-testid="stSidebar"] .stButton button {width:100%; border-radius:14px; font-weight:700;
  font-size:1.15rem; min-height:3.4rem; padding:.9rem 0; margin-top:10px;}
button[data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
</style>
"""


def card(rotulo, valor, sub="", cor="#2f7d4f"):
    return (f'<div class="card" style="--c:{cor}"><div class="l">{rotulo}</div>'
            f'<div class="v">{valor}</div><div class="s">{sub or "&nbsp;"}</div></div>')


def cartoes(itens):
    for col, (rot, val, sub, cor) in zip(st.columns(len(itens)), itens):
        col.markdown(card(rot, val, sub, cor), unsafe_allow_html=True)


def chip(*textos):
    return '<div class="chips">' + "".join(f'<span class="chip">{t}</span>' for t in textos) + '</div>'


def figura_validacao(cm, v, px):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    a.imshow(cm, cmap="Greens")
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center", fontsize=13,
                   fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "#222")
    rot = ["Sem alteração", "Desmatamento"]
    a.set_xticks([0, 1], rot); a.set_yticks([0, 1], rot)
    a.set_xlabel("Detectado"); a.set_ylabel("Referência (PRODES)"); a.set_title("Matriz de confusão (pixels)")
    ha_tp = cm[1, 1] * px / 1e4
    nomes, vals, cores = ["Referência", "Detectado", "Em comum"], [v["ha_ref"], v["ha_pred"], ha_tp], ["#3b6ea5", "#d9534f", "#2f7d4f"]
    barras = b.barh(nomes[::-1], vals[::-1], color=cores[::-1], height=0.55)
    for r_, val in zip(barras, vals[::-1]):
        b.text(r_.get_width(), r_.get_y() + r_.get_height() / 2, f"  {val:,.1f} ha".replace(",", " "), va="center")
    b.set_xlim(0, max(vals) * 1.25 if max(vals) else 1); b.set_title("Área (hectares)")
    for s_ in ("top", "right"):
        b.spines[s_].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------ Interface
# ----------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🌳 Monitor de Desmatamento</h1>'
            '<p>Sentinel-2 · NDVI bitemporal · validação com PRODES</p></div>', unsafe_allow_html=True)


def ano_do_arquivo(up, padrao):
    m = re.search(r"(20\d{2})-\d{2}-\d{2}", up.name) if up is not None else None
    return int(m.group(1)) if m else padrao


with st.sidebar:
    st.markdown("### 🛰 Imagens")
    up1 = st.file_uploader("Antiga (GeoTIFF)", type=["tif", "tiff"], key="t1")
    up2 = st.file_uploader("Recente (GeoTIFF)", type=["tif", "tiff"], key="t2")
    for rotulo, up in (("antiga", up1), ("recente", up2)):
        if up is not None:
            try:
                i = info_raster(up)
                if i["bandas"] < 4:
                    st.error(f"{rotulo.capitalize()}: só {i['bandas']} bandas, falta o NIR (B08).")
                else:
                    st.markdown(chip(f"{rotulo}: {i['bandas']} bandas · {i['dtype']} · {i['crs']}"), unsafe_allow_html=True)
                if i["dtype"] == "uint8":
                    st.warning(f"{rotulo.capitalize()} é 8 bits; prefira reflectância.")
            except Exception as e:
                st.error(f"Não consegui ler a imagem {rotulo}: {e}")
    c1, c2 = st.columns(2)
    ano1 = c1.number_input("Ano antiga", 2015, 2030, ano_do_arquivo(up1, 2020), key=f"a1_{getattr(up1, 'name', '')}")
    ano2 = c2.number_input("Ano recente", 2015, 2030, ano_do_arquivo(up2, 2026), key=f"a2_{getattr(up2, 'name', '')}")

    preset = st.selectbox("Ordem das bandas", list(PRESETS))
    if PRESETS[preset]:
        cfg = PRESETS[preset]
        red, nir, rgb = cfg["red"], cfg["nir"], cfg["rgb"]
    else:
        red = st.number_input("Red (B04)", 1, 20, 3)
        nir = st.number_input("NIR (B08)", 1, 20, 4)
        rgb = (st.number_input("RGB: R", 1, 20, 3), st.number_input("RGB: G", 1, 20, 2), st.number_input("RGB: B", 1, 20, 1))

    st.markdown("### 🎚 Detecção")
    metodo = st.radio("Limiar", ["fixo", "otsu"], horizontal=True)
    limiar = st.slider("ΔNDVI mínimo", 0.0, 0.8, 0.25, 0.01, disabled=(metodo == "otsu"),
                       help="Menor = mais detecções (e mais falsos positivos).")
    with st.expander("⚙ Ajustes finos"):
        limiar_veg = st.slider("NDVI mín. antes (floresta)", 0.0, 0.95, 0.60, 0.01)
        ndvi2_max = st.slider("NDVI máx. depois", 0.2, 1.0, 0.60, 0.05, help="1,0 desativa.")
        r_ab = st.slider("Abertura (px)", 0, 5, 1)
        r_fe = st.slider("Fechamento (px)", 0, 5, 1)
        area_min = st.number_input("Área mínima (ha)", 0.0, 100.0, 0.5, 0.25)

    st.markdown("### 📚 Referência")
    ref_up = st.file_uploader("PRODES / MapBiomas Alerta", type=["zip", "gpkg", "geojson", "json", "shp"])

    executar = st.button("▶  Executar análise", type="primary")

if executar:
    if up1 is None or up2 is None:
        st.error("Envie as duas imagens antes de executar.")
    else:
        try:
            params = pp.ParametrosPosProcessamento(metodo, float(limiar), float(limiar_veg),
                                                   int(r_ab), int(r_fe), float(area_min))
            with st.spinner("Processando..."):
                st.session_state["res"] = processar(up1, up2, int(red), int(nir),
                                                    tuple(int(b) for b in rgb), params, float(ndvi2_max))
        except Exception as exc:
            st.session_state.pop("res", None)
            st.error(f"Falha no processamento: {exc}")

res = st.session_state.get("res")
if res is None:
    st.markdown('<div class="passos"><div class="passo"><div class="n">🛰</div><div class="t">Envie as 2 imagens</div></div>'
                '<div class="passo"><div class="n">🎚</div><div class="t">Ajuste a detecção</div></div>'
                '<div class="passo"><div class="n">▶</div><div class="t">Execute</div></div>'
                '<div class="passo"><div class="n">✅</div><div class="t">Valide com o PRODES</div></div></div>',
                unsafe_allow_html=True)
    st.stop()

stats, meta = res["stats"], res["meta"]
tab_res, tab_val, tab_dl = st.tabs(["📍 Resultado", "✅ Validação", "⬇ Downloads"])

with tab_res:
    cartoes([("Área analisada", f"{stats['area_analisada_ha']:,.0f} ha".replace(",", "."), "", "#3b6ea5"),
             ("Com indícios", f"{stats['area_desmatada_ha']:,.1f} ha".replace(",", "."), "", "#d9534f"),
             ("Da área analisada", f"{stats['percentual_da_area_analisada']:.2f}%", "", "#e0a030"),
             ("Manchas", f"{stats['n_manchas']}", "", "#2f7d4f")])
    st.markdown(chip(f"NDVI médio {res['ndvi_medio'][0]:.2f} → {res['ndvi_medio'][1]:.2f}",
                     f"limiar {stats['limiar_usado']:.2f}", f"{stats['crs']}"), unsafe_allow_html=True)
    if stats["area_analisada_ha"] == 0:
        st.error("Nenhum pixel de floresta em t1: confira a ordem das bandas.")
    fig = figura_mapas(res["rgb1"], res["rgb2"], res["delta"], res["mascara"], stats["limiar_usado"])
    st.pyplot(fig); plt.close(fig)
    with st.expander("Distribuição do ΔNDVI"):
        fig = figura_histograma(res["delta"], stats["limiar_usado"])
        st.pyplot(fig); plt.close(fig)

with tab_val:
    if ref_up is None:
        st.markdown('<div class="passos"><div class="passo"><div class="n">📚</div>'
                    '<div class="t">Envie o PRODES na barra lateral</div></div></div>', unsafe_allow_html=True)
    else:
        try:
            gdf = ler_referencia(ref_up.name, ref_up.getvalue())
            campos = [c for c in gdf.columns if c.lower() in ("year", "ano", "ano_desmat", "anodetec", "ano_detec")]
            c1, c2, c3 = st.columns([2, 2, 2])
            if campos:
                valores = sorted(gdf[campos[0]].dropna().astype(str).unique())
                sugeridos = [str(a) for a in range(int(ano1) + 1, int(ano2) + 1) if str(a) in valores] or valores[-1:]
                anos = c1.multiselect("Anos a comparar", valores, default=sugeridos,
                                      key=f"anos_{ref_up.name}_{ano1}_{ano2}")
                gdf = gdf[gdf[campos[0]].astype(str).isin(anos)]
            tol = c2.slider("Tolerância (px)", 0, 5, 1)
            grandes = c3.checkbox("Só manchas ≥ 6,25 ha", value=True)
            if grandes and not gdf.empty:
                gdf, _ = filtrar_referencia_por_area(gdf, 6.25)
            if gdf.empty:
                st.warning("Nenhum polígono depois dos filtros.")
            else:
                gt = rasterizar(gdf, meta)
                px = pp.calcular_area_pixel_m2(meta)
                v = validar(res["mascara"], gt, px, tol, grandes)
                if v["ha_ref"] == 0:
                    st.warning("A referência não cobre esta cena: confira os anos.")
                sub = lambda k: f"com tolerância: {v[k]*100:.1f}%" if tol > 0 else ""
                cartoes([("Precisão", f"{v['prec']*100:.1f}%", sub("prec_tol"), "#3b6ea5"),
                         ("Recall", f"{v['rec']*100:.1f}%", sub("rec_tol"), "#d9534f"),
                         ("F1", f"{v['f1']*100:.1f}%", "", "#2f7d4f"),
                         ("IoU", f"{v['iou']*100:.1f}%", "", "#e0a030")])
                st.markdown(chip(f"{len(gdf)} polígonos de referência"), unsafe_allow_html=True)
                fig = figura_validacao(v["cm"], v, px)
                st.pyplot(fig); plt.close(fig)
                fig = figura_erros(res["rgb2"], res["mascara"], gt, grandes, px)
                st.pyplot(fig); plt.close(fig)
        except Exception as exc:
            st.error(f"Não foi possível validar: {exc}")

with tab_dl:
    st.download_button("⬇ Baixar tudo (.zip)", res["zip"], "resultados_desmatamento.zip",
                       "application/zip", type="primary")