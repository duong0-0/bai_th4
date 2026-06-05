import os
from pathlib import Path

import pandas as pd
import streamlit as st
from google import genai

BASE_DIR = Path(__file__).parent
EXCEL_CANDIDATES = [
    BASE_DIR / "ResultTestDataOfSurveyVN.xlsx",
    BASE_DIR / "ResultTestDataOilSurveyVN.xlsx",
]
CLUSTER_COL = "Cluster"
TEXT_COL = "Content"
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_RESPONSES = 80


def resolve_excel_path() -> Path:
    for path in EXCEL_CANDIDATES:
        if path.exists():
            return path
    names = ", ".join(p.name for p in EXCEL_CANDIDATES)
    raise FileNotFoundError(
        f"Không tìm thấy file Excel. Hãy đặt một trong các file sau cùng thư mục app.py: {names}"
    )


@st.cache_data(show_spinner="Đang đọc file Excel...")
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_excel(file_path, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in [CLUSTER_COL, TEXT_COL] if c not in df.columns]
    if missing:
        raise ValueError(
            f"File thiếu cột {missing}. Các cột hiện có: {list(df.columns)}"
        )

    df = df[[CLUSTER_COL, TEXT_COL]].copy()
    df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).str.strip()
    return df


def sort_clusters(clusters: list) -> list:
    def key(x):
        s = str(x)
        for part in s.replace("Cluster", "").strip().split():
            if part.isdigit():
                return int(part)
        return s

    return sorted(clusters, key=key)


def get_cluster_responses(
    df: pd.DataFrame, cluster_value: str, max_items: int
) -> list[str]:
    mask = df[CLUSTER_COL] == cluster_value
    texts = df.loc[mask, TEXT_COL]
    texts = texts[texts != ""]
    return texts.head(max_items).tolist()


def summarize_cluster(
    client: genai.Client,
    cluster_value: str,
    responses: list[str],
    model: str,
) -> str:
    joined = "\n".join(f"- {r}" for r in responses)

    prompt = f"""Bạn là chuyên gia phân tích khảo sát tiếng Việt trong lĩnh vực năng lượng/dầu khí.

Dưới đây là các câu trả lời thuộc **{cluster_value}** từ một khảo sát.

Hãy tóm tắt bằng tiếng Việt theo cấu trúc:

**Chủ đề chính:** (1–2 câu, đặt tên chủ đề rõ ràng)

**Ý kiến phổ biến:**
- (3–5 gạch đầu dòng)

**Thái độ / mức độ quan tâm:** (nếu suy ra được từ dữ liệu)

**Từ khóa nổi bật:** (5–8 từ/cụm từ)

Chỉ dựa trên dữ liệu được cung cấp, không bịa thêm.

Dữ liệu:
{joined}
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "system_instruction": "Bạn phân tích và tóm tắt dữ liệu khảo sát một cách khách quan, súc tích.",
            "temperature": 0.3,
        }
    )
    return response.text.strip()


st.set_page_config(
    page_title="Phân tích Nhóm khảo sát",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Phân tích chủ đề theo Nhóm (Cluster)")
st.caption("Đọc dữ liệu khảo sát và tóm tắt chủ đề bằng Google Gemini AI")

with st.sidebar:
    st.header("⚙️ Cấu hình")

    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Lấy key miễn phí tại Google AI Studio.",
    )

    model = st.selectbox(
        "Model Gemini",
        ["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )

    max_responses = st.slider(
        "Số câu gửi cho AI",
        min_value=10,
        max_value=150,
        value=MAX_RESPONSES,
        step=10,
    )

try:
    excel_path = resolve_excel_path()
    df = load_data(str(excel_path))
except (FileNotFoundError, ValueError) as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Không đọc được file Excel: {e}")
    st.stop()

st.success(f"Đã tải **{excel_path.name}** — **{len(df):,}** dòng.")

cluster_stats = (
    df.groupby(CLUSTER_COL)
    .agg(
        so_cau=(TEXT_COL, "count"),
        co_noi_dung=(TEXT_COL, lambda s: (s != "").sum()),
    )
    .reset_index()
    .rename(columns={CLUSTER_COL: "Nhóm (Cluster)"})
)

st.subheader("Thống kê các nhóm")
st.dataframe(cluster_stats, use_container_width=True, hide_index=True)

clusters = sort_clusters(df[CLUSTER_COL].dropna().unique().tolist())
selected_cluster = st.selectbox(
    "Chọn Nhóm (Cluster)",
    options=clusters,
)

cluster_df = df[df[CLUSTER_COL] == selected_cluster]
responses = get_cluster_responses(df, selected_cluster, max_responses)

c1, c2, c3 = st.columns(3)
c1.metric("Tổng dòng trong nhóm", len(cluster_df))
c2.metric("Có nội dung", int((cluster_df[TEXT_COL] != "").sum()))
c3.metric("Gửi cho AI", len(responses))

with st.expander("Xem trước nội dung trong nhóm", expanded=False):
    preview = responses[:15]
    if preview:
        for i, text in enumerate(preview, 1):
            st.markdown(f"**{i}.** {text}")
        if len(responses) > 15:
            st.caption(f"... và {len(responses) - 15} câu khác.")
    else:
        st.info("Nhóm này không có nội dung văn bản.")

st.subheader(f"Tóm tắt chủ đề — {selected_cluster}")

if st.button("🤖 Tóm tắt chủ đề bằng Gemini", type="primary", use_container_width=True):
    if not api_key:
        st.warning("Vui lòng nhập Gemini API Key ở sidebar.")
    elif not responses:
        st.warning("Nhóm đã chọn không có nội dung để phân tích.")
    else:
        try:
            # Khởi tạo client dùng thư viện google-genai mới
            client = genai.Client(api_key=api_key)
            with st.spinner("Đang phân tích..."):
                summary = summarize_cluster(client, selected_cluster, responses, model)
            st.markdown("### Kết quả")
            st.markdown(summary)
        except Exception as e:
            st.error(f"Lỗi Gemini API: {e}")

with st.expander("Toàn bộ dữ liệu nhóm đã chọn"):
    st.dataframe(cluster_df, use_container_width=True, hide_index=True)

