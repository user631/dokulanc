import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dokulanc import config
from dokulanc.config import CLASS_LABELS
from dokulanc.document import Check
from dokulanc.extractor import LlmError, OllamaClient
from dokulanc.pipeline import Pipeline
from dokulanc.preprocess import IMAGE_EXTS, decode_bytes
from dokulanc.report import summary_row
from dokulanc.schemas import FREE_TEXT_FIELDS, LIST_FIELDS
from dokulanc.validation import Validator

st.set_page_config(page_title="DokuLánc", page_icon="📄", layout="wide")

LEVEL_ICON = {Check.OK: "✅", Check.WARNING: "⚠️", Check.ERROR: "❌"}
LEVEL_RANK = {Check.OK: 0, Check.WARNING: 1, Check.ERROR: 2}
STEP_LABELS = {
    "betoltes": "Betöltés", "elofeldolgozas": "Előfeldolgozás", "M1_tipus": "M1 típusfelismerés",
    "M2_ocr": "M2 OCR", "M3_tipus_ellenorzes": "M3 típus-visszacsatolás", "M3_kinyeres": "M3 adatkinyerés",
    "ellenorzes": "Ellenőrzés",
}


@st.cache_resource(show_spinner="Modellek betöltése…")
def get_pipeline(ocr: str, model: str | None, fallback: bool, profiles: bool, threshold: float,
                 rapidocr_backend: str, disable_thinking: bool) -> Pipeline:
    return Pipeline(ocr_engine=ocr, llm_model=model or config.LLM_MODEL, use_llm=model is not None,
                    llm_fallback=fallback, use_profiles=profiles, threshold=threshold, rapidocr_backend=rapidocr_backend,
                    disable_thinking=disable_thinking)


def gpu_memory() -> tuple[list[tuple[str, float, float]], str | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        rows = []
        for line in result.stdout.splitlines():
            name, used, total = line.rsplit(",", 2)
            rows.append((name.strip(), float(used), float(total)))
        if not rows:
            raise ValueError("nem érkezett GPU-adat")
        return rows, None
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return [], str(e)


def show_resource_status(slot, client: OllamaClient, model: str):
    with slot.container():
        gpus, error = gpu_memory()
        if error:
            st.caption(f"Helyi GPU-memória nem érhető el: {error}")
        for name, used, total in gpus:
            st.write(f"VRAM ({name}): {used / 1024:.2f} / {total / 1024:.2f} GiB")
        try:
            running = client.running_models()
        except LlmError as e:
            st.caption(f"Ollama memóriaállapot nem érhető el: {e}")
            return
        selected = next((m for m in running if m.get("name") == model or m.get("model") == model), None)
        if selected is None:
            st.caption("A kiválasztott Ollama-modell jelenleg nincs betöltve.")
            return
        size, vram, context = selected.get("size"), selected.get("size_vram"), selected.get("context_length")
        if isinstance(size, (int, float)) and isinstance(vram, (int, float)) and size > 0 and vram >= 0:
            st.write(f"Ollama memória: {vram / 1024**3:.2f} / {size / 1024**3:.2f} GiB VRAM-on")
            if vram < size:
                st.warning("Az Ollama adatai szerint a modell/környezet nem teljesen VRAM-ban van; "
                           "a fennmaradó rész rendszermemóriát használhat. A feldolgozás folytatódik.")
        else:
            st.caption("Az Ollama nem közölt modellmemória-adatot.")
        if isinstance(context, int) and context > 0:
            st.write(f"Betöltött kontextus: {context:,} token".replace(",", " "))
        else:
            st.caption("Az Ollama nem közölt kontextusméretet.")


def process_upload(pipe: Pipeline, name: str, data: bytes):
    return pipe.process_image(decode_bytes(data, name), name)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def draw_boxes(doc) -> np.ndarray:
    img = doc.image.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    thick = max(2, img.shape[1] // 600)
    for line in doc.ocr_lines:
        c = line.confidence
        color = (60, 170, 60) if c >= 0.8 else (0, 160, 255) if c >= config.LOW_OCR_CONFIDENCE else (40, 40, 220)
        x1, y1, x2, y2 = line.bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        cv2.putText(img, str(line.id), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * thick, color, thick)
    return to_rgb(img)


def field_rows(doc) -> pd.DataFrame:
    by_field = {}
    for c in doc.checks:
        key = c.field
        cur = by_field.get(key)
        if cur is None or LEVEL_RANK[c.level] > LEVEL_RANK[cur.level]:
            by_field[key] = c
    rows = []
    for name, raw in doc.fields.items():
        if name in LIST_FIELDS:
            continue
        if isinstance(raw, dict):
            value, line = raw.get("ertek"), raw.get("sor")
        else:
            value, line = raw, None
        chk = by_field.get(name)
        status = LEVEL_ICON[chk.level] if chk else ("" if name in FREE_TEXT_FIELDS or value is None else "✅")
        rows.append({"mező": name, "érték": value or "", "forrássor": line, "állapot": status,
                     "megjegyzés": chk.message if chk and chk.level != Check.OK else ""})
    return pd.DataFrame(rows)


def apply_edits(doc, edited: pd.DataFrame):
    for _, r in edited.iterrows():
        name = r["mező"]
        raw = doc.fields.get(name)
        new = r["érték"] if r["érték"] != "" else None
        if isinstance(raw, dict):
            raw["ertek"] = new
        else:
            doc.fields[name] = new
    doc.parsed, doc.checks = Validator().validate(doc)


def show_document(doc, key: str):
    probs = doc.type_probs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dokumentumtípus", CLASS_LABELS.get(doc.doc_type or "", "—"), doc.type_source or None, delta_color="off")
    c2.metric("M1 valószínűség", f"{doc.top_probability:.0%}")
    n_err = sum(1 for c in doc.checks if c.level == Check.ERROR)
    n_warn = sum(1 for c in doc.checks if c.level == Check.WARNING)
    c3.metric("Ellenőrzés", f"{LEVEL_ICON[doc.status()]} {n_err} hiba / {n_warn} figy.")
    c4.metric("Teljes idő", f"{sum(doc.timings.values()):.1f} s")
    for e in doc.errors:
        st.error(e)

    tabs = st.tabs(["1 · Típus (M1)", "2 · Szöveg (M2)", "3 · Adatok (M3)", "4 · Ellenőrzés", "Folyamat", "JSON"])
    with tabs[0]:
        a, b = st.columns([1, 1])
        with a:
            st.caption("Eredeti kép")
            st.image(to_rgb(doc.original_image), width="stretch")
        with b:
            st.caption(f"Előfeldolgozott kép · perspektíva javítva: {'igen' if doc.preprocessing.get('perspektiva_javitva') else 'nem'}"
                       f" · dőlésszög: {doc.preprocessing.get('dolesszog', 0)}°")
            st.image(to_rgb(doc.image), width="stretch")
        if probs:
            dfp = pd.DataFrame({"típus": [CLASS_LABELS.get(k, k) for k in probs], "valószínűség": list(probs.values())})
            st.bar_chart(dfp, x="típus", y="valószínűség", horizontal=True, height=220)
        if doc.llm_type:
            st.info(f"Az M1 bizonytalan volt, az LLM a szöveg alapján: **{CLASS_LABELS.get(doc.llm_type)}** — "
                    f"{doc.preprocessing.get('llm_tipus_indoklas', '')}")
    with tabs[1]:
        st.caption(f"OCR-motor: {doc.ocr_engine} · típusfüggő profil: {doc.ocr_profile} · {len(doc.ocr_lines)} sor "
                   "· zöld ≥ 0,8, narancs ≥ 0,5, piros < 0,5 konfidencia")
        a, b = st.columns([3, 2])
        with a:
            st.image(draw_boxes(doc), width="stretch")
        with b:
            st.dataframe(pd.DataFrame([{"sor": l.id, "szöveg": l.text, "konf.": round(l.confidence, 2)} for l in doc.ocr_lines]),
                         hide_index=True, width="stretch", height=600)
    with tabs[2]:
        if not doc.fields:
            st.warning("Nincs kinyert adat.")
        else:
            st.caption("Az érték oszlop szerkeszthető; a módosítás után az ellenőrzés újrafut.")
            df = field_rows(doc)
            edited = st.data_editor(df, hide_index=True, width="stretch", disabled=["mező", "forrássor", "állapot", "megjegyzés"],
                                    key=f"edit_{key}")
            if st.button("Újraellenőrzés a javított értékekkel", key=f"recheck_{key}"):
                apply_edits(doc, edited)
                st.rerun()
            for name in LIST_FIELDS:
                items = doc.fields.get(name)
                if items:
                    st.markdown(f"**{name}**")
                    if isinstance(items[0], dict):
                        st.dataframe(pd.DataFrame(items), hide_index=True, width="stretch")
                    else:
                        st.write(", ".join(map(str, items)))
    with tabs[3]:
        if not doc.checks:
            st.info("Nincs ellenőrzési eredmény.")
        for level, fn in ((Check.ERROR, st.error), (Check.WARNING, st.warning), (Check.OK, st.success)):
            for c in [c for c in doc.checks if c.level == level]:
                fn(f"**{c.field}** — {c.message}")
    with tabs[4]:
        t = pd.DataFrame({"lépés": [STEP_LABELS.get(k, k) for k in doc.timings], "idő (s)": list(doc.timings.values())})
        st.bar_chart(t, x="lépés", y="idő (s)", horizontal=True, height=260)
        st.markdown(
            "**Lánc:** előfeldolgozás → **M1** képi típusfelismerő → a típus választja ki az OCR-profilt → **M2** OCR "
            "(sorok + pozíció + konfidencia) → ha M1 bizonytalan, **M3** a szöveg alapján újra dönt → **M3** típusfüggő "
            "JSON-kinyerés forrássorokkal → szabályalapú ellenőrzés.")
    with tabs[5]:
        st.json(doc.to_dict(), expanded=False)


def main():
    st.title("📄 DokuLánc")
    st.caption("Fotózott vagy szkennelt dokumentumok feldolgozása: típusfelismerés → OCR → LLM-alapú adatkinyerés → ellenőrzés")
    with st.sidebar:
        st.header("Beállítások")
        ocr = st.selectbox("OCR-motor (M2)", ["easyocr", "rapidocr", "tesseract"])
        rapidocr_backend = "onnxruntime"
        if ocr == "rapidocr":
            rapidocr_backend = st.selectbox("RapidOCR backend", ["onnxruntime", "openvino"])
        client = OllamaClient()
        try:
            models = client.list_models()
            model_error = None
        except LlmError as e:
            models, model_error = [], str(e)
        default = config.LLM_MODEL if config.LLM_MODEL in models else f"{config.LLM_MODEL}:latest"
        model = st.selectbox("LLM (M3, Ollama)", models, index=models.index(default) if default in models else 0,
                             placeholder="Nincs elérhető modell")
        disable_thinking = st.checkbox(
            "Gondolkodás kikapcsolása",
            help="A támogatás modellenként eltér. Egyes modellek nem tudják teljesen kikapcsolni a gondolkodást.",
        )
        if model_error:
            st.error(model_error)
        elif not models:
            st.warning("Nincs letöltött Ollama-modell. Tölts le egy modellt, majd frissítsd az állapotot.")
        st.button("Állapot és modellista frissítése")
        fallback = st.toggle("LLM-visszacsatolás bizonytalan típusnál", True)
        profiles = st.toggle("Típusfüggő OCR-előfeldolgozás", True)
        threshold = st.slider("M1 bizonytalansági küszöb", 0.3, 0.95, config.CLASSIFIER_THRESHOLD, 0.05)
        st.divider()
        st.subheader("Állapot")
        import torch
        st.write(("✅ PyTorch GPU: " + torch.cuda.get_device_name(0)) if torch.cuda.is_available()
                 else "⚠️ A PyTorch CPU-n fut")
        st.write("✅ M1 modell betanítva" if config.CLASSIFIER_PATH.exists() else "❌ Nincs M1 modell")
        st.write(f"✅ LLM: {model}" if model else "⚠️ Nincs kiválasztott LLM; adatkinyerés nem lesz.")
        st.caption("A GPU-adatok a helyi gépre, az Ollama-adatok a beállított szerverre vonatkoznak.")
        resource_slot = st.empty()
        show_resource_status(resource_slot, client, model or config.LLM_MODEL)

    uploads = st.file_uploader("Dokumentum(ok) feltöltése", type=[e.strip(".") for e in IMAGE_EXTS] + ["pdf"],
                               accept_multiple_files=True)
    samples = sorted(p for p in config.SAMPLES_DIR.glob("*") if p.suffix.lower() in IMAGE_EXTS | {".pdf"}) if config.SAMPLES_DIR.exists() else []
    chosen = st.multiselect("…vagy válassz mintadokumentumot", [p.name for p in samples])
    inputs = [(u.name, u.getvalue()) for u in uploads or []]
    inputs += [(p.name, p.read_bytes()) for p in samples if p.name in chosen]
    if not inputs:
        st.info("Tölts fel egy képet vagy PDF-et, vagy válassz a mintákból.")
    if st.button("Feldolgozás indítása", type="primary", disabled=not inputs):
        pipe = get_pipeline(ocr, model, fallback, profiles, threshold, rapidocr_backend, disable_thinking)
        docs = []
        st.session_state["completed_documents"] = docs
        with ThreadPoolExecutor(max_workers=1) as executor:
            for index, (name, data) in enumerate(inputs, 1):
                with st.spinner(f"Feldolgozás ({index}/{len(inputs)}): {name}"):
                    future = executor.submit(process_upload, pipe, name, data)
                    while not wait([future], timeout=2).done:
                        show_resource_status(resource_slot, client, model or config.LLM_MODEL)
                    try:
                        docs.append((uuid4().hex, future.result()))
                    except Exception as e:
                        st.error(f"A(z) {name} feldolgozása sikertelen.")
                        st.exception(e)
                    show_resource_status(resource_slot, client, model or config.LLM_MODEL)
    docs = st.session_state.get("completed_documents", [])
    if not docs:
        return
    st.caption("Az alábbiak a legutóbbi indítás eredményei; az új kiválasztások és beállítások csak új indításkor érvényesek.")
    if len(docs) > 1:
        st.subheader("Összesítés")
        st.dataframe(pd.DataFrame([summary_row(d) for _, d in docs]), hide_index=True, width="stretch")
    for key, doc in docs:
        with st.expander(f"{LEVEL_ICON[doc.status()]} {doc.name} — {CLASS_LABELS.get(doc.doc_type or '', '?')}", expanded=len(docs) == 1):
            show_document(doc, key)
    all_docs = [d for _, d in docs]
    c1, c2 = st.columns(2)
    c1.download_button("Eredmények letöltése (JSON)", json.dumps([d.to_dict() for d in all_docs], ensure_ascii=False, indent=2),
                       "dokulanc_eredmenyek.json", "application/json")
    c2.download_button("Összesítő letöltése (CSV)", pd.DataFrame([summary_row(d) for d in all_docs]).to_csv(sep=";", index=False).encode("utf-8-sig"),
                       "dokulanc_eredmenyek.csv", "text/csv")


main()
