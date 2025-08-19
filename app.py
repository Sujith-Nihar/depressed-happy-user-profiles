# app.py — Vertical Review UI (images auto-fit inside the card)
import glob
from pathlib import Path
from PIL import Image
import streamlit as st

# -----------------------------
# CONFIG
# -----------------------------
ROOT_DIR = Path(".")  # set to your root if different
CLASS_DIRS = {
    "Depressed profiles": ROOT_DIR / "depressed_user_viz",
    "Happy profiles": ROOT_DIR / "happy_user_viz",
}
VALID_EXTS = (".png",)  # add ".jpg", ".jpeg" if needed


# -----------------------------
# Helpers
# -----------------------------
@st.cache_data(show_spinner=False)
def list_profiles(base_dir: Path):
    if not base_dir.exists():
        return []
    return sorted([p.name for p in base_dir.iterdir() if p.is_dir()])

@st.cache_data(show_spinner=False)
def list_images(profile_dir: Path):
    files = []
    for ext in VALID_EXTS:
        files.extend(glob.glob(str(profile_dir / f"*{ext}")))
    return [Path(p) for p in sorted(files)]

def humanize(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip()

def read_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def img_size(path: Path):
    try:
        with Image.open(path) as im:
            return im.size  # (w, h)
    except Exception:
        return None


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Profile Visualizations — Vertical Review", layout="wide")

st.markdown(
    "<h2 style='margin-bottom:0'>Profile Visualizations</h2>"
    "<p style='color: var(--text-color-secondary, #8a8a8a); margin-top:4px;'>"
    "Professional vertical review — one chart per section"
    "</p>",
    unsafe_allow_html=True,
)

# Sidebar controls
st.sidebar.header("Select")
profile_class = st.sidebar.radio("Class", list(CLASS_DIRS.keys()), index=0)
base_dir = CLASS_DIRS[profile_class]

profiles = list_profiles(base_dir)
if not profiles:
    st.warning(f"No profiles found in: `{base_dir}`")
    st.stop()

q = st.sidebar.text_input("Search profiles", placeholder="type to filter…").strip().lower()
if q:
    profiles = [p for p in profiles if q in p.lower()]
    if not profiles:
        st.info("No profiles match your search.")
        st.stop()

default_idx = 0
if "selected_profile" in st.session_state:
    try:
        default_idx = max(0, profiles.index(st.session_state["selected_profile"]))
    except ValueError:
        default_idx = 0

selected_profile = st.sidebar.selectbox(
    "Profile",
    profiles,
    index=default_idx,
    format_func=humanize,
)
st.session_state["selected_profile"] = selected_profile

st.sidebar.header("Display")
show_filenames = st.sidebar.toggle("Show file names", value=True)
sort_order = st.sidebar.radio("Order", ["By name (A→Z)", "By name (Z→A)"], index=0)
tight_spacing = st.sidebar.toggle("Compact spacing", value=False)

# Data
profile_dir = base_dir / selected_profile
images = list_images(profile_dir)
if not images:
    st.warning("No visualizations found for this profile.")
    st.stop()

if sort_order.endswith("Z→A"):
    images = list(reversed(images))

# Header
st.markdown("---")
st.markdown(
    f"**Class:** {profile_class} &nbsp;&nbsp;•&nbsp;&nbsp; "
    f"**Profile:** `{selected_profile}`  &nbsp;&nbsp;•&nbsp;&nbsp; "
    f"**Folder:** `{profile_dir}`"
)

# Vertical sections — images **fit inside card** using use_column_width=True
for i, img_path in enumerate(images, start=1):
    dims = img_size(img_path)
    with st.container(border=True):
        st.markdown(f"### {i}. {humanize(img_path.stem)}")
        # 🔧 Fit to container width for older Streamlit versions:
        st.image(str(img_path), use_column_width=True)

        col1, col2, col3 = st.columns([3, 2, 1])
        with col1:
            if dims:
                st.caption(f"Original: {dims[0]}×{dims[1]} px")
        with col2:
            if show_filenames:
                st.caption(img_path.name)
        with col3:
            st.download_button(
                "Download",
                data=read_bytes(img_path),
                file_name=img_path.name,
                mime="image/png",
                use_container_width=True,
                key=f"dl_{i}",
            )

    gap = 6 if tight_spacing else 12
    st.markdown(f"<div style='height: {gap}px'></div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("Images are auto-fitted to the card (use_column_width). Toggle compact spacing in the sidebar if needed.")
