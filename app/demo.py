"""Streamlit demo: each answer is shown beside the scan it cites."""

import io
import os

import httpx
import streamlit as st
from PIL import Image, ImageDraw

API = os.environ.get("LEGALRAG_API_URL", "http://localhost:8000")
EXAMPLES = [
    "Berapa lama batas waktu penyelenggara menyelesaikan pengaduan?",
    "Gambar apa yang terlihat pada stempel di halaman terakhir?",
    "Apa saja yang dilarang bagi pengelola?",
    "How many days does a provider have to resolve a complaint?",
    "Berapa denda bagi penyelenggara yang terlambat menyelesaikan pengaduan?",
]

st.set_page_config(page_title="Legal RAG", layout="wide")


class ApiError(Exception):
    pass


def request(method: str, path: str, **kwargs):
    try:
        response = httpx.request(method, API + path, timeout=900, **kwargs)
    except httpx.TransportError as error:
        raise ApiError(
            f"The API at {API} is not reachable. Start it with `uv run legalrag serve`."
        ) from error
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(str(detail))
    return response


def call(method: str, path: str, **kwargs):
    try:
        return request(method, path, **kwargs)
    except ApiError as error:
        st.error(str(error))
        st.stop()


def use_example():
    st.session_state.question = st.session_state.example or ""


def start():
    st.session_state.busy = True


@st.cache_data
def page_image(doc_id: str, page: int) -> bytes:
    return call("GET", f"/pages/{doc_id}/{page}").content


def highlighted(doc_id: str, page: int, boxes: list) -> Image.Image:
    image = Image.open(io.BytesIO(page_image(doc_id, page))).convert("RGBA")
    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle(
            (x0 - 6, y0 - 6, x1 + 6, y1 + 6),
            fill=(17, 142, 234, 45),
            outline=(17, 142, 234, 255),
            width=3,
        )
    return Image.alpha_composite(image, layer).convert("RGB")


state = st.session_state
busy = state.setdefault("busy", False)  # a question is being answered: block a second click
documents = call("GET", "/documents").json()
ready = {d["doc_id"]: d["title"] for d in documents if d["status"] == "ready"}

with st.sidebar:
    st.header("Dokumen")
    if not ready:
        st.info("Belum ada dokumen. Unggah PDF hasil pindaian di bawah ini.")
    doc_id = (
        st.selectbox("Pilih dokumen", list(ready), format_func=ready.get, disabled=busy)
        if ready
        else None
    )
    upload = st.file_uploader("Tambah PDF", type="pdf", disabled=busy)
    if upload and st.button("Proses PDF"):
        call(
            "POST",
            "/documents",
            files={"file": (upload.name, upload.getvalue(), "application/pdf")},
        )
        st.rerun()
    for d in documents:
        if d["status"] != "ready":
            st.caption(f"{d['doc_id']}: {d['status']}")
    if any(d["status"] == "processing" for d in documents):
        st.button("Periksa status")

st.title("Tanya jawab peraturan hasil pindaian")
if not doc_id:
    st.stop()

st.selectbox(
    "Contoh pertanyaan",
    EXAMPLES,
    index=None,
    placeholder="Pilih contoh, atau tulis sendiri",
    key="example",
    on_change=use_example,
    disabled=busy,
)
with st.form("ask"):
    question = st.text_input("Pertanyaan", key="question", disabled=busy)
    label = "Sedang diproses..." if busy else "Tanya"
    st.form_submit_button(label, type="primary", on_click=start, disabled=busy)

if busy:
    state.error = None
    try:
        if len(question.strip()) < 3:
            raise ApiError("Tulis pertanyaan terlebih dahulu.")
        with st.spinner(
            "Mencari pasal dan menyusun jawaban. Tanpa GPU, pertanyaan teks biasanya selesai "
            "dalam satu menit, pertanyaan gambar bisa sampai tiga menit."
        ):
            body = {"question": question, "doc_id": doc_id}
            state.result = request("POST", "/ask", json=body).json()
            state.result_doc = doc_id
    except ApiError as error:
        state.error = str(error)
    state.busy = False
    st.rerun()

if state.get("error"):
    st.error(state.error)

result = state.get("result")
if result and state.result_doc == doc_id:
    left, right = st.columns([5, 4], gap="large")
    cited = [s for s in result["sources"] if s["cited"]]
    with left:
        st.caption(result["question"])
        (st.markdown if result["found"] else st.info)(result["answer"])
        for warning in result["warnings"]:
            st.warning(warning)
        if cited:
            st.subheader("Sumber")
        for source in cited:
            with st.expander(
                f"{source['citation']} (hal. {', '.join(map(str, source['pages']))})", expanded=True
            ):
                st.write(source["chunk"]["text"])
        with st.expander("Rincian pencarian"):
            for source in result["sources"]:
                st.write(
                    f"{source['number']}. {source['citation']}{' (dikutip)' if source['cited'] else ''}"
                )
            st.caption(
                f"Pencarian {result['seconds']['retrieval']} dtk, jawaban {result['seconds']['generation']} dtk"
            )
    with right:
        boxes: dict[int, list] = {}
        for source in cited:
            for region in source["chunk"]["regions"]:
                boxes.setdefault(region["page"], []).append(region["bbox"])
        if boxes:
            page = st.radio("Halaman yang dikutip", sorted(boxes), horizontal=True)
            st.image(highlighted(doc_id, page, boxes[page]), width="stretch")
