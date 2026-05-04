import streamlit as st
import requests
import base64
import plotly.graph_objects as go

API = "http://localhost:8000"

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.threat-critical{background:#ff4444;color:white;padding:12px;border-radius:8px;text-align:center;font-size:20px;font-weight:bold}
.threat-high{background:#ff8800;color:white;padding:12px;border-radius:8px;text-align:center;font-size:20px;font-weight:bold}
.threat-medium{background:#ffcc00;color:black;padding:12px;border-radius:8px;text-align:center;font-size:20px;font-weight:bold}
.threat-low{background:#88cc00;color:white;padding:12px;border-radius:8px;text-align:center;font-size:20px;font-weight:bold}
.threat-safe{background:#00cc66;color:white;padding:12px;border-radius:8px;text-align:center;font-size:20px;font-weight:bold}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("🛡️ CyberShield AI")
    st.caption("Unified Multi-Modal Threat Detection")
    st.divider()
    page = st.radio("Navigate", [
        "🔍 URL Analysis",
        "🖼️ Image Analysis",
        "🔗 Combined Analysis",
        "📊 Dashboard"
    ])
    st.divider()
    try:
        r = requests.get(f"{API}/health", timeout=2)
        h = r.json()
        st.success("✅ API Online")
        st.caption(f"Phishing model: {'✅ Loaded' if h['phishing_model'] else '❌ Missing'}")
        st.caption(f"Deepfake model: {'✅ Loaded' if h['deepfake_model'] else '⏳ Training...'}")
    except:
        st.error("❌ API Offline — run uvicorn")

# ── Helpers ───────────────────────────────────────────────────
def threat_badge(level):
    css = {'CRITICAL':'critical','HIGH':'high','MEDIUM':'medium',
           'LOW':'low','SAFE':'safe'}.get(level,'safe')
    icons = {'CRITICAL':'🔴','HIGH':'🟠','MEDIUM':'🟡','LOW':'🟢','SAFE':'✅'}
    st.markdown(
        f'<div class="threat-{css}">{icons.get(level,"")} {level}</div>',
        unsafe_allow_html=True
    )

def gauge(score, title):
    color = ('#ff4444' if score>=80 else '#ff8800' if score>=60
             else '#ffcc00' if score>=40 else '#88cc00' if score>=20 else '#00cc66')
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': title, 'font': {'size': 14}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0,20],  'color':'#e8f5e9'},
                {'range': [20,40], 'color':'#fff9c4'},
                {'range': [40,60], 'color':'#fff3e0'},
                {'range': [60,80], 'color':'#fce4ec'},
                {'range': [80,100],'color':'#ffebee'},
            ]
        },
        number={'suffix':'%','font':{'size':28}}
    ))
    fig.update_layout(height=220, margin=dict(t=40,b=0,l=20,r=20))
    st.plotly_chart(fig, use_container_width=True)

def lime_chart(explanation):
    feats   = explanation['top_features']
    names   = [f['feature'] for f in feats]
    weights = [f['weight']  for f in feats]
    colors  = ['#ff4444' if w>0 else '#00cc66' for w in weights]
    fig = go.Figure(go.Bar(
        x=weights, y=names, orientation='h', marker_color=colors
    ))
    fig.update_layout(
        title="LIME — Feature Contributions to Phishing Score",
        xaxis_title="Weight  (red = pushes toward phishing, green = legitimate)",
        height=320, margin=dict(t=40,b=20,l=20,r=20)
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 1 — URL ANALYSIS
# ══════════════════════════════════════════════════════════════
if page == "🔍 URL Analysis":
    st.title("🔍 URL Phishing Analysis")
    st.caption("Enter any URL to check if it is a phishing attempt")

    url = st.text_input("URL to analyze", placeholder="https://example.com/login")
    col1, col2 = st.columns([1, 4])
    run     = col1.button("Analyze", type="primary", use_container_width=True)
    explain = col2.checkbox("Show LIME explanation (takes ~10 extra seconds)")

    if run and url:
        with st.spinner("Analyzing URL..."):
            try:
                r = requests.post(f"{API}/analyze/url",
                                  data={"url": url}, timeout=30)
                data = r.json()
                ph = data['phishing']
                fu = data['fusion']

                st.divider()
                c1, c2, c3 = st.columns(3)
                with c1:
                    gauge(ph['risk_score'], "Phishing Risk")
                with c2:
                    gauge(fu['fused_score'], "Threat Score")
                with c3:
                    st.markdown("### Verdict")
                    threat_badge(fu['threat_level'])
                    st.caption(f"_{fu['threat_message']}_")
                    st.caption(f"**Action:** {fu['recommendation']}")
                    st.caption(f"Fusion mode: `{fu['fusion_mode']}`")

                with st.expander("📋 Feature Details"):
                    st.json(ph['features'])

                if explain:
                    with st.spinner("Generating LIME explanation..."):
                        er = requests.post(
                            f"{API}/analyze/url/explain",
                            data={"url": url}, timeout=90
                        )
                        lime_chart(er.json()['explanation'])

            except Exception as e:
                st.error(f"Error: {e}")
    elif run:
        st.warning("Please enter a URL first")

# ══════════════════════════════════════════════════════════════
# PAGE 2 — IMAGE ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "🖼️ Image Analysis":
    st.title("🖼️ Deepfake Image Detection")
    st.caption("Upload a face image to check if it is AI-generated")

    uploaded = st.file_uploader(
        "Upload image (JPG or PNG)", type=['jpg','jpeg','png']
    )

    if uploaded:
        st.image(uploaded, caption="Uploaded image", width=280)

        if st.button("Analyze Image", type="primary"):
            try:
                r = requests.get(f"{API}/health", timeout=2)
                if not r.json().get('deepfake_model'):
                    st.warning("⏳ Deepfake model is still training on Colab. "
                               "URL analysis is available now. "
                               "Come back once deepfake_model.h5 is downloaded.")
                    st.stop()
            except:
                pass

            with st.spinner("Running deepfake detection + Grad-CAM (~15 seconds)..."):
                try:
                    r = requests.post(
                        f"{API}/analyze/image",
                        files={"file": (uploaded.name,
                               uploaded.getvalue(), uploaded.type)},
                        timeout=60
                    )
                    data = r.json()
                    df = data['deepfake']
                    fu = data['fusion']

                    st.divider()
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        gauge(df['risk_score'], "Deepfake Risk")
                    with c2:
                        gauge(fu['fused_score'], "Threat Score")
                    with c3:
                        st.markdown("### Verdict")
                        threat_badge(fu['threat_level'])
                        st.caption(f"_{fu['threat_message']}_")
                        st.caption(f"**Action:** {fu['recommendation']}")

                    if data.get('gradcam'):
                        st.subheader("🔥 Grad-CAM Heatmap")
                        st.caption("Red areas = regions that most influenced the decision")
                        img_bytes = base64.b64decode(data['gradcam'])
                        st.image(img_bytes, use_column_width=True)

                except Exception as e:
                    st.error(f"Error: {e}")

# ══════════════════════════════════════════════════════════════
# PAGE 3 — COMBINED ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "🔗 Combined Analysis":
    st.title("🔗 Combined Threat Analysis")
    st.caption("Analyze a URL and image together for maximum accuracy — patent-backed fusion")

    url      = st.text_input("Suspicious URL", placeholder="https://suspicious-site.com")
    uploaded = st.file_uploader("Suspicious image", type=['jpg','jpeg','png'])

    if st.button("Run Combined Analysis", type="primary"):
        if not url:
            st.warning("Please enter a URL")
        elif not uploaded:
            st.warning("Please upload an image")
        else:
            with st.spinner("Running full multi-modal analysis..."):
                try:
                    r = requests.post(
                        f"{API}/analyze/combined",
                        data={"url": url},
                        files={"file": (uploaded.name,
                               uploaded.getvalue(), uploaded.type)},
                        timeout=90
                    )
                    data = r.json()
                    fu   = data['fusion']

                    st.divider()
                    st.subheader(f"Fused Threat Score: {fu['fused_score']}/100")
                    threat_badge(fu['threat_level'])
                    st.caption(f"**{fu['recommendation']}**")
                    st.caption(f"Fusion mode: `{fu['fusion_mode']}`")
                    st.divider()

                    c1, c2 = st.columns(2)
                    if data.get('phishing'):
                        with c1:
                            gauge(data['phishing']['risk_score'], "Phishing Risk")
                    if data.get('deepfake'):
                        with c2:
                            gauge(data['deepfake']['risk_score'], "Deepfake Risk")

                    if data.get('gradcam'):
                        st.subheader("🔥 Grad-CAM Analysis")
                        img_bytes = base64.b64decode(data['gradcam'])
                        st.image(img_bytes, use_column_width=True)

                except Exception as e:
                    st.error(f"Error: {e}")

# ══════════════════════════════════════════════════════════════
# PAGE 4 — DASHBOARD
# ══════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.title("📊 Detection Dashboard")
    st.caption("History of all threat analyses performed by CyberShield")

    try:
        stats   = requests.get(f"{API}/stats",   timeout=5).json()
        history = requests.get(f"{API}/history?limit=20", timeout=5).json()

        c1, c2, c3 = st.columns(3)
        c1.metric("🔍 Total Scans",      stats.get('total', 0))
        c2.metric("🚨 High Threats",     stats.get('high_threats', 0))
        c3.metric("📈 Avg Threat Score", f"{stats.get('avg_score', 0)}%")

        st.divider()

        if history:
            st.subheader("Recent Detections")
            for h in history:
                level = h.get('threat_level', 'SAFE')
                icon  = {'CRITICAL':'🔴','HIGH':'🟠','MEDIUM':'🟡',
                         'LOW':'🟢','SAFE':'✅'}.get(level,'✅')
                with st.expander(
                    f"{icon} {h['timestamp'][:19]}  |  "
                    f"{h['input_type'].upper()}  |  "
                    f"Score: {h['fused_score']}  |  {level}"
                ):
                    if h.get('url'):
                        st.write(f"**URL:** {h['url']}")
                    if h.get('filename'):
                        st.write(f"**File:** {h['filename']}")
                    st.write(f"**Threat Level:** {level}")
                    st.write(f"**Phishing Score:** {h.get('phishing_score', 'N/A')}")
                    st.write(f"**Deepfake Score:** {h.get('deepfake_score', 'N/A')}")
        else:
            st.info("No detections yet. Run some analyses first!")

    except Exception as e:
        st.error(f"Could not load dashboard: {e}")