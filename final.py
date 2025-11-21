import os
import uuid
import shutil
import tempfile
import trimesh
import meshio
import numpy as np
from scipy.spatial import cKDTree
import streamlit as st
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from datetime import datetime

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader


st.set_page_config(
    page_title="AI CAD QC – Engineering Edition A3.1",
    layout="wide",
    initial_sidebar_state="collapsed"
)


st.markdown("""
<style>
    body {
        background-color: #f4f7fb;
        font-family: 'Segoe UI', sans-serif;
    }
    .navbar {
        background: #0b63ce;
        padding: 14px 30px;
        color: white;
        font-size: 20px;
        font-weight: 600;
        border-radius: 6px;
        margin-bottom: 25px;
    }
    .navbar span {
        margin-right: 35px;
        cursor: pointer;
        font-size: 17px;
    }
    .navbar span:hover {
        text-decoration: underline;
    }
    .section-title {
        font-size: 22px;
        font-weight: 600;
        color: #0b63ce;
        border-left: 4px solid #0b63ce;
        padding-left: 10px;
        margin-top: 30px;
        margin-bottom: 10px;
    }
    .qc-item {
        padding: 8px 12px;
        background: #eef4ff;
        border-left: 4px solid #0b63ce;
        border-radius: 5px;
        margin-bottom: 6px;
        font-size: 15px;
    }
    .feedback-box {
        background: #fff4d9;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #f0d098;
        white-space: pre-wrap;
    }
</style>
""", unsafe_allow_html=True)




st.markdown("""
<div class='navbar'>
    <span>AI CAD QC</span>
    <span>Model Upload</span>
    <span>Analysis</span>
    <span>Reports</span>
    <span>Script Generator</span>
</div>
""", unsafe_allow_html=True)


def save_uploaded_file(uploaded):
    ext = uploaded.name.split(".")[-1]
    fname = f"model_{uuid.uuid4()}.{ext}"

    os.makedirs("uploaded_models", exist_ok=True)
    path = os.path.join("uploaded_models", fname)

    with open(path, "wb") as f:
        f.write(uploaded.read())
    return path


SUPPORTED_FORMATS = ["off", "obj", "stl", "ply", "glb", "gltf", "3mf"]

def load_mesh(path):
    ext = path.split(".")[-1].lower()

    try:
        mesh = trimesh.load(path, force="mesh", process=False)
        if mesh and not mesh.is_empty:
            return mesh
    except:
        pass

    try:
        m = meshio.read(path)
        verts = m.points
        faces = []

        for cell_type, cell_data in m.cells_dict.items():
            if cell_type in ["triangle", "tri", "face"]:
                faces.extend(cell_data)
            else:
                for p in cell_data:
                    for j in range(1, len(p) - 1):
                        faces.append([p[0], p[j], p[j + 1]])

        if len(faces) > 0:
            return trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
    except:
        return None

    return None

def detect_boundary_edges_manual(mesh):
    v = mesh.vertices
    f = mesh.faces

    edge_count = {}

    for face in f:
        e1 = tuple(sorted([face[0], face[1]]))
        e2 = tuple(sorted([face[1], face[2]]))
        e3 = tuple(sorted([face[2], face[0]]))
        for e in (e1, e2, e3):
            edge_count[e] = edge_count.get(e, 0) + 1

    return [list(e) for e, c in edge_count.items() if c == 1]

def analyze_mesh(mesh):
    rpt = {}

    v = mesh.vertices
    f = mesh.faces

    def to_py(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        return x

    rpt["vertex_count"] = to_py(len(v))
    rpt["face_count"] = to_py(len(f))
    rpt["is_watertight"] = bool(mesh.is_watertight)

    rpt["duplicate_vertices"] = to_py(
        len(v) - len(np.unique(v, axis=0))
    )

    try:
        rpt["degenerate_faces"] = to_py(
            int(np.sum(mesh.area_faces < 1e-12))
        )
    except:
        rpt["degenerate_faces"] = 0

    try:
        rpt["isolated_vertices"] = to_py(
            np.sum(mesh.vertex_degree == 0)
        )
    except:
        rpt["isolated_vertices"] = 0


    try:
        boundary = mesh.edges_boundary
        if boundary is None or len(boundary) == 0:
            boundary = detect_boundary_edges_manual(mesh)
        else:
            boundary = boundary.tolist()
    except:
        boundary = detect_boundary_edges_manual(mesh)

    rpt["gap_edges"] = boundary
    rpt["gap_edge_count"] = to_py(len(boundary))

    if len(boundary) > 0:
        lengths = [float(np.linalg.norm(v[e[0]] - v[e[1]])) for e in boundary]
        rpt["gap_total_length"] = float(np.sum(lengths))
        rpt["gap_max_length"] = float(np.max(lengths))
    else:
        rpt["gap_total_length"] = 0.0
        rpt["gap_max_length"] = 0.0
    try:
        si = mesh.self_intersecting_faces
        rpt["self_intersections"] = to_py(len(si))
        rpt["self_intersection_faces"] = si.tolist()
    except:
        rpt["self_intersections"] = 0
        rpt["self_intersection_faces"] = []

    try:
        rpt["non_manifold_edges"] = to_py(
            len(mesh.edges_non_manifold)
        )
    except:
        rpt["non_manifold_edges"] = 0

    try:
        comp = mesh.split(only_watertight=False)
        rpt["component_count"] = to_py(len(comp))
    except:
        rpt["component_count"] = 1

    try:
        inv = np.sum(mesh.face_normals[:, 2] < 0)
        rpt["inverted_faces"] = to_py(inv)
    except:
        rpt["inverted_faces"] = 0

    try:
        from trimesh.collision import CollisionManager
        cm = CollisionManager()
        cm.add_object("mesh", mesh)
        rpt["overlaps_present"] = bool(cm.in_collision_internal())
    except:
        rpt["overlaps_present"] = False

    try:
        tree = cKDTree(v)
        dist, _ = tree.query(v, k=12)
        avg = np.mean(dist, axis=1)
        thin = avg < np.percentile(avg, 5)
        thick = avg > np.percentile(avg, 95)

        rpt["thin_region_count"] = to_py(np.sum(thin))
        rpt["thick_region_count"] = to_py(np.sum(thick))
    except:
        rpt["thin_region_count"] = 0
        rpt["thick_region_count"] = 0

    try:
        normals = mesh.vertex_normals
        dev = np.linalg.norm(normals - normals.mean(axis=0), axis=1)
        mask = dev > np.percentile(dev, 95)
        rpt["sharp_vertices"] = to_py(np.sum(mask))
    except:
        rpt["sharp_vertices"] = 0

    return rpt

def plot_clean_mesh(mesh):
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111, projection="3d")
    v = mesh.vertices
    f = mesh.faces

    poly = Poly3DCollection(v[f], alpha=0.95)
    poly.set_facecolor((0.88, 0.92, 0.97))
    poly.set_edgecolor((0.35, 0.35, 0.35))
    ax.add_collection3d(poly)

    ax.set_axis_off()
    ax.auto_scale_xyz(v[:,0], v[:,1], v[:,2])
    return fig


def plot_flaw_mesh(mesh, rpt):
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111, projection="3d")
    v = mesh.vertices
    f = mesh.faces

    base = Poly3DCollection(v[f], alpha=0.25)
    base.set_facecolor((0.72, 0.72, 0.72))
    base.set_edgecolor((0.32, 0.32, 0.32))
    ax.add_collection3d(base)

    for e in rpt["gap_edges"]:
        p1, p2 = v[e[0]], v[e[1]]
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color="red",
            linewidth=2
        )

    try:
        inter = rpt["self_intersection_faces"]
        if len(inter) > 0:
            poly2 = Poly3DCollection(v[f[inter]], alpha=0.65)
            poly2.set_facecolor((0.55, 0.30, 0.75))
            poly2.set_edgecolor((0.3, 0.1, 0.4))
            ax.add_collection3d(poly2)
    except:
        pass

    try:
        tree = cKDTree(v)
        dist, _ = tree.query(v, k=12)
        avg = np.mean(dist, axis=1)

        thin = avg < np.percentile(avg, 5)
        thick = avg > np.percentile(avg, 95)

        ax.scatter(v[thin,0], v[thin,1], v[thin,2],
                   color="orange", s=12)

        ax.scatter(v[thick,0], v[thick,1], v[thick,2],
                   color="blue", s=12)
    except:
        pass

    try:
        normals = mesh.vertex_normals
        dev = np.linalg.norm(normals - normals.mean(axis=0), axis=1)
        mask = dev > np.percentile(dev, 95)
        ax.scatter(v[mask,0], v[mask,1], v[mask,2],
                   color="green", s=15)
    except:
        pass

    ax.set_axis_off()
    ax.auto_scale_xyz(v[:,0], v[:,1], v[:,2])
    return fig

import numpy as np

def json_safe(x):
    """Recursively convert numpy data types to Python native types for JSON."""
    if isinstance(x, dict):
        return {json_safe(k): json_safe(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [json_safe(i) for i in x]
    elif isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    elif isinstance(x, (np.integer,)):
        return int(x)
    elif isinstance(x, (np.floating,)):
        return float(x)
    elif isinstance(x, (np.bool_,)):
        return bool(x)
    else:
        return x

def generate_feedback(r):
    fb = "Model Quality Assessment:\n\n"

    if r["gap_edge_count"] > 0:
        fb += f"- {r['gap_edge_count']} surface gaps detected. Model contains open boundaries.\n"
    if r["self_intersections"] > 0:
        fb += "- Self-intersecting faces detected. Boolean operations appear invalid.\n"
    if r["non_manifold_edges"] > 0:
        fb += "- Non-manifold edges detected. Mesh topology requires correction.\n"
    if r["overlaps_present"]:
        fb += "- Overlapping geometry detected. Remove duplicate shells.\n"
    if r["component_count"] > 1:
        fb += f"- {r['component_count']} disconnected components detected.\n"
    if r["degenerate_faces"] > 0:
        fb += "- Degenerate / zero-area faces detected. Remeshing recommended.\n"
    if r["isolated_vertices"] > 0:
        fb += "- Isolated vertices detected. Cleanup required.\n"

    if r["thin_region_count"] > 0:
        fb += f"- {r['thin_region_count']} thin regions detected. May cause structural weakness.\n"
    if r["thick_region_count"] > 0:
        fb += f"- {r['thick_region_count']} thick regions detected. Unnecessary material detected.\n"
    if r["sharp_vertices"] > 0:
        fb += f"- {r['sharp_vertices']} sharp vertices detected. Consider adding fillets.\n"
    if r["inverted_faces"] > 0:
        fb += f"- {r['inverted_faces']} inverted faces detected. Surface orientation inconsistent.\n"

    if fb.strip() == "Model Quality Assessment:":
        fb += "- No significant issues detected. Model appears manufacturing-ready.\n"

    return fb


def generate_pdf(rpt, clean_img, flaw_img):
    pdf_path = f"QC_Report_{uuid.uuid4()}.pdf"
    c = canvas.Canvas(pdf_path, pagesize=letter)

  
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, 750, "AI-Assisted CAD Model Quality Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, 730, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 700, "1. Model Visualization")

    c.drawImage(ImageReader(clean_img), 50, 480, width=250, height=200)
    c.drawImage(ImageReader(flaw_img), 320, 480, width=250, height=200)

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 450, "2. Quality Metrics Summary")
    y = 430
    c.setFont("Helvetica", 12)
    for k, v in rpt.items():
        c.drawString(50, y, f"- {k}: {v}")
        y -= 15
        if y < 80:
            c.showPage()
            y = 750
    c.setFont("Helvetica-Oblique", 12)
    c.drawString(50, 60, "Prepared by:")
    c.drawString(50, 45, "Mahalakshmi S")
    c.drawString(50, 30, "AI & DS Department")
    c.drawString(50, 15, "Rajalakshmi Engineering College")

    c.save()
    return pdf_path


def generate_cad_script(cmd):
    cmd = cmd.lower().strip()
    import re
    nums = re.findall(r"\d+", cmd)
    script = ""

    if "cube" in cmd or "box" in cmd:
        if len(nums) >= 3:
            script = f"cube([{nums[0]}, {nums[1]}, {nums[2]}], center=true);"
        elif len(nums) == 1:
            script = f"cube([{nums[0]}, {nums[0]}, {nums[0]}], center=true);"
        else:
            script = "cube([20,20,20], center=true);"

    elif "sphere" in cmd:
        r = nums[0] if nums else 10
        script = f"sphere(r={r});"

    elif "cylinder" in cmd and "hollow" not in cmd:
        if len(nums) >= 2:
            script = f"cylinder(r={nums[0]}, h={nums[1]}, center=true);"
        else:
            script = "cylinder(r=10, h=30, center=true);"

    elif "hollow" in cmd or "pipe" in cmd or "tube" in cmd:
        if len(nums) >= 3:
            out, inn, h = nums[:3]
            script = f"""
difference() {{
    cylinder(r={out}, h={h}, center=true);
    cylinder(r={inn}, h={h}+1, center=true);
}}
"""
        else:
            script = """
difference() {
    cylinder(r=20, h=40, center=true);
    cylinder(r=15, h=41, center=true);
}
"""

    
    elif "cone" in cmd:
        if len(nums) >= 2:
            script = f"cylinder(r1={nums[0]}, r2=0, h={nums[1]}, center=true);"
        else:
            script = "cylinder(r1=20, r2=0, h=40, center=true);"


    elif "torus" in cmd or "donut" in cmd:
        R = nums[0] if len(nums) >= 1 else 30
        r = nums[1] if len(nums) >= 2 else 10
        script = f"""
rotate_extrude(angle=360)
    translate([{R}, 0, 0])
        circle(r={r});
"""
    elif "revolve" in cmd:
        script = """
rotate_extrude(angle=360)
    polygon(points=[[0,0],[15,0],[10,20],[0,20]]);
"""
    elif "extrude" in cmd:
        script = """
linear_extrude(height=30)
    polygon(points=[[0,0],[20,0],[10,15]]);
"""

    elif "fillet" in cmd or "round" in cmd:
        script = "// OpenSCAD does not support filleting natively. Use minkowski()."

    else:
        script = "// Shape not recognized."

    return script



st.markdown("<h2 class='section-title'>CAD Model Quality Inspection</h2>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["CAD QC", "Revision Comparison", "Script Generator"])

with tab1:
    uploaded = st.file_uploader("Upload 3D Model", type=["off","obj","stl","ply","gltf","glb","3mf"])

    if uploaded:
        path = save_uploaded_file(uploaded)
        mesh = load_mesh(path)

        if mesh is None:
            st.error("Model loading failed. Unsupported or corrupted file.")
        else:
            rpt = analyze_mesh(mesh)
            fb = generate_feedback(rpt)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as t1:
                clean_fig = plot_clean_mesh(mesh)
                clean_fig.savefig(t1.name, dpi=220, bbox_inches="tight")
                clean_img = t1.name

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as t2:
                flaw_fig = plot_flaw_mesh(mesh, rpt)
                flaw_fig.savefig(t2.name, dpi=220, bbox_inches="tight")
                flaw_img = t2.name

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("<div class='section-title'>Clean Model</div>", unsafe_allow_html=True)
                st.image(clean_img, use_container_width=True)

            with col2:
                st.markdown("<div class='section-title'>Detected Flaws</div>", unsafe_allow_html=True)
                st.image(flaw_img, use_container_width=True)

            st.markdown("<div class='section-title'>Detected Issues</div>", unsafe_allow_html=True)
            for k, v in rpt.items():
                st.markdown(f"<div class='qc-item'><b>{k}:</b> {v}</div>", unsafe_allow_html=True)

            st.markdown("<div class='section-title'>AI Feedback</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='feedback-box'>{fb}</div>", unsafe_allow_html=True)

         
            st.markdown("<div class='section-title'>Downloads</div>", unsafe_allow_html=True)

            
            pdf_file = generate_pdf(rpt, clean_img, flaw_img)
            with open(pdf_file, "rb") as f:
                st.download_button("Download PDF Report", f, "QC_Report.pdf")

            import json
            json_text = json.dumps(json_safe(rpt), indent=2)
            st.download_button("Download JSON Report", json_text, "QC_Report.json")

        
            csv = "key,value\n" + "\n".join([f"{k},{v}" for k, v in rpt.items()])
            st.download_button("Download CSV Report", csv, "QC_Report.csv")



with tab2:
    rev1 = st.file_uploader("Upload Revision A", type=SUPPORTED_FORMATS, key="rA")
    rev2 = st.file_uploader("Upload Revision B", type=SUPPORTED_FORMATS, key="rB")

    if rev1 and rev2:
        m1 = load_mesh(save_uploaded_file(rev1))
        m2 = load_mesh(save_uploaded_file(rev2))

        if m1 is None or m2 is None:
            st.error("One or both models failed to load.")
        else:
            r1 = analyze_mesh(m1)
            r2 = analyze_mesh(m2)

            st.markdown("<div class='section-title'>Comparison Summary</div>", unsafe_allow_html=True)

            out = ""
            for key in r1.keys():
                if r1[key] != r2[key]:
                    out += f"- {key}: {r1[key]} → {r2[key]}\n"

            if out == "":
                out = "No measurable changes between revisions."

            st.code(out)


with tab3:
    st.markdown("<div class='section-title'>Natural Language → CAD Script</div>", unsafe_allow_html=True)
    txt = st.text_area("Describe the shape:")

    if st.button("Generate Script"):
        code = generate_cad_script(txt)
        st.code(code, language="scad")
        st.download_button("Download Script", code, "shape.scad")
