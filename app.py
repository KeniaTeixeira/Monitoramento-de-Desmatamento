import io
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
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

# Ordem das bandas no GeoTIFF (índices começam em 1). Confira com o seu arquivo!
PRESETS = {
    "B02, B03, B04, B08  (Azul, Verde, Vermelho, NIR)": dict(red=3, nir=4, rgb=(3, 2, 1)),
    "B04, B03, B02, B08  (Vermelho, Verde, Azul, NIR)": dict(red=1, nir=4, rgb=(1, 2, 3)),
    "Personalizado": None,
}


# ----------------------------------------------------------------------------
# Funções auxiliares
# ----------------------------------------------------------------------------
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
        if src.nodata is None:           # Sentinel Hub costuma gravar 0 como "sem dado"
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


def processar(up1, up2, red, nir, rgb, params):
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

        d_tif, n_tif = str(Path(tmp) / "delta_ndvi.tif"), str(Path(tmp) / "ndvi_t1.tif")
        ndvi.salvar_geotiff(d_tif, delta, meta)
        ndvi.salvar_geotiff(n_tif, nd1, meta)

        stats = pp.executar_pos_processamento(d_tif, n_tif, None, tmp, params, "analise", True)
        with rasterio.open(stats["saidas"]["mascara"]) as s:
            mascara = s.read(1).astype(np.uint8)

        buf = io.BytesIO()
        arquivos = {**stats["saidas"], "delta": d_tif, "ndvi_t1": n_tif}
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for caminho in arquivos.values():
                zf.write(caminho, arcname=Path(caminho).name)

    return dict(rgb1=rgb1, rgb2=rgb2, delta=delta, mascara=mascara, stats=stats, meta=meta,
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


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
st.title("🌳 Análise de indícios de desmatamento")
st.caption("Pipeline bitemporal Sentinel-2 | NDVI → ΔNDVI → pós-processamento → validação")

with st.sidebar:
    st.header("1. Imagens")
    up1 = st.file_uploader("Imagem antiga (GeoTIFF)", type=["tif", "tiff"], key="t1")
    up2 = st.file_uploader("Imagem recente (GeoTIFF)", type=["tif", "tiff"], key="t2")
    for rotulo, up in (("antiga", up1), ("recente", up2)):
        if up is not None:
            try:
                i = info_raster(up)
                msg = f"**{rotulo}**: {i['bandas']} banda(s), {i['dtype']}, {i['tam']}px, {i['res']:.5g} (unid. do CRS), {i['crs']}"
                (st.error if i["bandas"] < 4 else st.caption)(
                    msg + (" — **sem banda NIR: não dá para calcular NDVI.**" if i["bandas"] < 4 else ""))
                if i["dtype"] == "uint8":
                    st.warning(f"A imagem {rotulo} é 8 bits (imagem 'visual'). Prefira reflectância (16 bits/float).")
            except Exception as e:
                st.error(f"Não consegui ler a imagem {rotulo}: {e}")

    st.header("2. Ordem das bandas")
    preset = st.selectbox("Ordem das bandas no arquivo", list(PRESETS))
    if PRESETS[preset]:
        cfg = PRESETS[preset]
        red, nir, rgb = cfg["red"], cfg["nir"], cfg["rgb"]
    else:
        red = st.number_input("Banda Red (B04)", 1, 20, 3)
        nir = st.number_input("Banda NIR (B08)", 1, 20, 4)
        rgb = (st.number_input("RGB: vermelho", 1, 20, 3), st.number_input("RGB: verde", 1, 20, 2),
               st.number_input("RGB: azul", 1, 20, 1))

    st.header("3. Pós-processamento")
    metodo = st.selectbox("Método de limiar", ["fixo", "otsu"])
    limiar = st.slider("Limiar ΔNDVI", 0.0, 0.8, 0.25, 0.01, disabled=(metodo == "otsu"))
    limiar_veg = st.slider("NDVI mínimo em t1 (era vegetação)", 0.0, 0.9, 0.35, 0.01)
    r_ab = st.slider("Raio de abertura (px)", 0, 5, 2)
    r_fe = st.slider("Raio de fechamento (px)", 0, 5, 2)
    area_min = st.number_input("Área mínima da mancha (ha)", 0.0, 100.0, 0.5, 0.25)

    st.header("4. Referência (opcional)")
    ref_up = st.file_uploader("PRODES / MapBiomas Alerta", type=["zip", "gpkg", "geojson", "json", "shp"],
                              help="Prefira ZIP com o shapefile completo, GeoPackage ou GeoJSON.")

    executar = st.button("▶ Executar análise", type="primary")

if executar:
    if up1 is None or up2 is None:
        st.error("Envie as duas imagens antes de executar.")
    else:
        try:
            params = pp.ParametrosPosProcessamento(metodo, float(limiar), float(limiar_veg),
                                                   int(r_ab), int(r_fe), float(area_min))
            with st.spinner("Calculando NDVI, ΔNDVI e pós-processamento..."):
                st.session_state["res"] = processar(up1, up2, int(red), int(nir),
                                                    tuple(int(b) for b in rgb), params)
        except Exception as exc:
            st.session_state.pop("res", None)
            st.error(f"Falha no processamento: {exc}")

res = st.session_state.get("res")
if res is None:
    st.info("Envie as duas imagens na barra lateral e clique em **Executar análise**.")
    st.stop()

stats, meta = res["stats"], res["meta"]
tab_res, tab_val, tab_dl = st.tabs(["📍 Resultado", "✅ Validação", "⬇ Downloads"])

with tab_res:
    c = st.columns(4)
    c[0].metric("Área analisada", f"{stats['area_analisada_ha']:.1f} ha")
    c[1].metric("Área com indícios", f"{stats['area_desmatada_ha']:.1f} ha")
    c[2].metric("% da área analisada", f"{stats['percentual_da_area_analisada']:.2f}%")
    c[3].metric("Manchas", stats["n_manchas"])
    st.caption(f"NDVI médio: antiga {res['ndvi_medio'][0]:.3f} | recente {res['ndvi_medio'][1]:.3f} "
               f"| limiar usado {stats['limiar_usado']:.3f} | CRS {stats['crs']}")
    if stats["area_analisada_ha"] == 0:
        st.error("Nenhum pixel foi considerado vegetação em t1. Confira a ordem das bandas e o NDVI mínimo.")
    fig = figura_mapas(res["rgb1"], res["rgb2"], res["delta"], res["mascara"], stats["limiar_usado"])
    st.pyplot(fig); plt.close(fig)
    with st.expander("Distribuição do ΔNDVI (ajuda a escolher o limiar)"):
        fig = figura_histograma(res["delta"], stats["limiar_usado"])
        st.pyplot(fig); plt.close(fig)
    st.info("São **indícios** de perda de vegetação: nuvens, sombras, sazonalidade e queimadas também reduzem o NDVI.")

with tab_val:
    if ref_up is None:
        st.warning("Envie a camada de referência (PRODES, MapBiomas Alerta...) na barra lateral.")
    else:
        try:
            gdf = ler_referencia(ref_up.name, ref_up.getvalue())
            campos = [c for c in gdf.columns if c.lower() in ("year", "ano", "ano_desmat", "anodetec", "ano_detec")]
            if campos:
                campo = st.selectbox("Campo de ano", campos)
                valores = sorted(gdf[campo].dropna().astype(str).unique())
                anos = st.multiselect("Anos a comparar (PRODES: ano = ago→jul)", valores, default=valores[-3:])
                gdf = gdf[gdf[campo].astype(str).isin(anos)]
            c1, c2 = st.columns(2)
            tol = c1.slider("Tolerância espacial (pixels)", 0, 5, 1,
                            help="Aceita acertos a até N pixels da referência (erro de registro/borda).")
            grandes = c2.checkbox("Comparar só manchas ≥ 6,25 ha (critério do PRODES)", value=True)
            if gdf.empty:
                st.warning("Nenhum polígono depois do filtro de anos.")
            else:
                gt = rasterizar(gdf, meta)
                px = pp.calcular_area_pixel_m2(meta)
                v = validar(res["mascara"], gt, px, tol, grandes)
                st.caption(f"{len(gdf)} polígonos de referência | referência: {v['ha_ref']:.1f} ha | "
                           f"detectado: {v['ha_pred']:.1f} ha")
                m = st.columns(5)
                m[0].metric("Acurácia*", f"{v['acc']*100:.2f}%")
                m[1].metric("Precisão", f"{v['prec']*100:.1f}%")
                m[2].metric("Recall", f"{v['rec']*100:.1f}%")
                m[3].metric("F1", f"{v['f1']*100:.1f}%")
                m[4].metric("IoU", f"{v['iou']*100:.1f}%")
                if tol > 0:
                    st.caption(f"Com tolerância de {tol}px → precisão {v['prec_tol']*100:.1f}% | recall {v['rec_tol']*100:.1f}%")
                st.dataframe(pd.DataFrame(v["cm"], index=["Ref: sem alteração", "Ref: desmatamento"],
                                          columns=["Pred: sem alteração", "Pred: desmatamento"]))
                st.caption("*A acurácia global é inflada pelo desbalanceamento (quase tudo é 'sem alteração'). "
                           "Olhe precisão, recall, F1 e IoU. Sem polígono ≠ área verificada sem desmatamento.")
                if v["ha_ref"] == 0:
                    st.warning("A referência não cobre esta cena/período: confira o recorte e os anos.")
        except Exception as exc:
            st.error(f"Não foi possível validar: {exc}")

with tab_dl:
    st.download_button("⬇ Baixar tudo (.zip)", res["zip"], "resultados_desmatamento.zip",
                       "application/zip", type="primary")
    st.caption("Contém máscara GeoTIFF, polígonos GeoJSON, estatísticas JSON, overlay PNG, ΔNDVI e NDVI de t1.")
