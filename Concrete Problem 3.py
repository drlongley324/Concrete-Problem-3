# streamlit_app.py
# ------------------------------------------------------------
# Streamlit app: Interior midspan section A-A of monolithic T-beam
# ACI 318 flexure strength check (singly-reinforced, rectangular stress block)
#
# Implements:
# - Effective flange width: be = min(ln/8, 8hf, sw/2) on each side
#   sw = spacing - bw (ft→in). bf = bw + be_north + be_south
# - Effective depth: d = h – cover – stirrup_dia – bar_dia/2
# - Required steel from Mn = Mu/phi using Mn = As*fy*(d - a/2),
#   a = As*fy/(0.85*fc'*bf)  (solve quadratic for As)
# - Bar selection -> As_provided; compute a, beta1, c, epsilon_t
# - Compute Mn, phi*Mn; pass/fail for strength + tension-controlled
#
# Notes:
# - Units: inches, psi, lb-in internally
# - This is for *interior midspan positive moment* T-beam behavior.
# - No shear design, bar spacing rules, min/max steel limits, etc. beyond requested checks.
# ------------------------------------------------------------

import math
import streamlit as st

# -----------------------------
# Editable bar database (US)
# -----------------------------
# Areas in in^2, diameters in inches
BAR_DB = {
    "#4":  {"area": 0.20, "dia": 0.500},
    "#5":  {"area": 0.31, "dia": 0.625},
    "#6":  {"area": 0.44, "dia": 0.750},
    "#7":  {"area": 0.60, "dia": 0.875},
    "#8":  {"area": 0.79, "dia": 1.000},
    "#9":  {"area": 1.00, "dia": 1.128},
    "#10": {"area": 1.27, "dia": 1.270},
    "#11": {"area": 1.56, "dia": 1.410},
}

# -----------------------------
# Helper functions
# -----------------------------
def kipft_to_lbin(M_kipft: float) -> float:
    """Convert kip-ft to lb-in."""
    return M_kipft * 1000.0 * 12.0

def beta1_aci(fc_psi: float) -> float:
    """
    ACI-style beta1:
      - 0.85 at 4000 psi and below
      - Reduce 0.05 per 1000 psi above 4000 psi
      - Minimum 0.65
    """
    if fc_psi <= 4000.0:
        return 0.85
    reduction = 0.05 * ((fc_psi - 4000.0) / 1000.0)
    return max(0.65, 0.85 - reduction)

def effective_flange_width(
    ln_ft: float,
    hf_in: float,
    bw_in: float,
    spacing_n_ft: float,
    spacing_s_ft: float
):
    """
    be = min(ln/8, 8hf, sw/2) on each side,
    where sw = spacing - bw (ft→in). bf = bw + be_north + be_south.
    """
    ln_in = ln_ft * 12.0
    ln_over_8 = ln_in / 8.0
    eight_hf = 8.0 * hf_in

    # Convert spacing to inches
    spacing_n_in = spacing_n_ft * 12.0
    spacing_s_in = spacing_s_ft * 12.0

    # sw on each side (clear slab width between webs approximation per prompt)
    sw_n = max(0.0, spacing_n_in - bw_in)
    sw_s = max(0.0, spacing_s_in - bw_in)

    be_n = min(ln_over_8, eight_hf, sw_n / 2.0)
    be_s = min(ln_over_8, eight_hf, sw_s / 2.0)

    bf = bw_in + be_n + be_s
    return {
        "ln_in": ln_in,
        "ln_over_8": ln_over_8,
        "eight_hf": eight_hf,
        "sw_n": sw_n,
        "sw_s": sw_s,
        "be_n": be_n,
        "be_s": be_s,
        "bf": bf,
    }

def effective_depth(h_in: float, cover_in: float, stirrup_dia_in: float, bar_dia_in: float) -> float:
    """d = h – cover – stirrup_dia – bar_dia/2"""
    return h_in - cover_in - stirrup_dia_in - (bar_dia_in / 2.0)

def solve_As_required(Mu_kipft: float, phi: float, fy_psi: float, fc_psi: float, bf_in: float, d_in: float):
    """
    Solve for As_required from Mn = Mu/phi using:
      Mn = As*fy*(d - a/2)
      a = As*fy / (0.85*fc'*bf)

    This yields quadratic in As:
      (fy^2/(2*0.85*fc'*bf))*As^2 - (fy*d)*As + Mn = 0

    Returns As (in^2) using the smaller positive root (typical physical solution).
    """
    Mn_req_lbin = kipft_to_lbin(Mu_kipft) / max(phi, 1e-9)

    denom = 0.85 * fc_psi * bf_in
    if denom <= 0 or fy_psi <= 0 or d_in <= 0:
        return None, Mn_req_lbin, "Invalid section/material inputs (check bf, fc', fy, d)."

    A = (fy_psi ** 2) / (2.0 * denom)
    B = -(fy_psi * d_in)
    C = Mn_req_lbin

    disc = B * B - 4.0 * A * C
    if disc < 0:
        return None, Mn_req_lbin, "No real solution for As (discriminant < 0)."

    sqrt_disc = math.sqrt(disc)

    # Two roots:
    As1 = (-B - sqrt_disc) / (2.0 * A)
    As2 = (-B + sqrt_disc) / (2.0 * A)

    # Choose the smaller positive root (usually)
    candidates = [x for x in (As1, As2) if x > 0]
    if not candidates:
        return None, Mn_req_lbin, "No positive solution for As."

    As_req = min(candidates)
    return As_req, Mn_req_lbin, None

def section_response(As_in2: float, fy_psi: float, fc_psi: float, bf_in: float, d_in: float):
    """Compute a, Mn, beta1, c, epsilon_t for a given As."""
    denom = 0.85 * fc_psi * bf_in
    a = (As_in2 * fy_psi) / denom if denom > 0 else float("nan")

    Mn_lbin = As_in2 * fy_psi * (d_in - a / 2.0)

    b1 = beta1_aci(fc_psi)
    c = a / b1 if b1 > 0 else float("nan")

    # epsilon_t = (d - c)/c * 0.003
    eps_t = ((d_in - c) / c) * 0.003 if c and c > 0 else float("nan")

    return {
        "a": a,
        "Mn_lbin": Mn_lbin,
        "beta1": b1,
        "c": c,
        "eps_t": eps_t,
    }

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="ACI 318 T-Beam Flexure (Midspan A-A)", layout="wide")

st.title("ACI 318 Flexure Strength Check — Interior Midspan Section A–A (Monolithic T-Beam)")

with st.sidebar:
    st.header("Inputs")

    fc = st.number_input("fc' (psi)", value=4000.0, step=100.0, min_value=1000.0)
    fy_ksi = st.number_input("fy (ksi)", value=60.0, step=1.0, min_value=30.0)
    fy = fy_ksi * 1000.0

    bw = st.number_input("bw (in)", value=12.0, step=0.5, min_value=4.0)
    h = st.number_input("h (in)", value=24.0, step=0.5, min_value=8.0)
    hf = st.number_input("hf (in)", value=6.0, step=0.5, min_value=2.0)

    ln = st.number_input("span clear ln (ft)", value=23.667, step=0.1, min_value=1.0)

    spacing_n = st.number_input("beam spacing to north (ft)", value=12.0, step=0.5, min_value=1.0)
    spacing_s = st.number_input("beam spacing to south (ft)", value=11.0, step=0.5, min_value=1.0)

    column_size = st.number_input("column size (in) (not used in this simplified bf rule)", value=16.0, step=1.0, min_value=8.0)

    cover = st.number_input("cover (in)", value=1.5, step=0.125, min_value=0.75)
    stirrup_dia = st.number_input("stirrup dia (in)", value=0.375, step=0.0625, min_value=0.25)

    st.divider()
    st.subheader("Reinforcement selection")
    bar_size = st.selectbox("chosen_bar_size", options=list(BAR_DB.keys()), index=list(BAR_DB.keys()).index("#7"))
    n_bars = st.number_input("number_of_bars", value=2, step=1, min_value=1)

    st.divider()
    Mu = st.number_input("Mu (kip-ft)", value=90.7, step=0.1, min_value=0.0)
    phi = st.number_input("phi", value=0.90, step=0.01, min_value=0.50, max_value=1.00)

# -----------------------------
# Calculations
# -----------------------------
bar_area = BAR_DB[bar_size]["area"]
bar_dia = BAR_DB[bar_size]["dia"]

bf_pack = effective_flange_width(ln_ft=ln, hf_in=hf, bw_in=bw, spacing_n_ft=spacing_n, spacing_s_ft=spacing_s)
bf = bf_pack["bf"]

d = effective_depth(h_in=h, cover_in=cover, stirrup_dia_in=stirrup_dia, bar_dia_in=bar_dia)

As_req, Mn_req_lbin, err = solve_As_required(Mu_kipft=Mu, phi=phi, fy_psi=fy, fc_psi=fc, bf_in=bf, d_in=d)

As_prov = float(n_bars) * bar_area
resp_prov = section_response(As_in2=As_prov, fy_psi=fy, fc_psi=fc, bf_in=bf, d_in=d)

Mn_prov_kipft = resp_prov["Mn_lbin"] / (1000.0 * 12.0)
phiMn_prov_kipft = phi * Mn_prov_kipft

strength_ok = phiMn_prov_kipft >= Mu - 1e-9
tension_control_ok = (not math.isnan(resp_prov["eps_t"])) and (resp_prov["eps_t"] >= 0.005)

# -----------------------------
# Output
# -----------------------------
col1, col2 = st.columns([1.05, 1.0], gap="large")

with col1:
    st.subheader("1) Geometry & Effective Flange Width")

    st.write(
        f"""
**Given:**  
- bw = **{bw:.2f} in**, h = **{h:.2f} in**, hf = **{hf:.2f} in**  
- ln = **{ln:.3f} ft** = **{bf_pack['ln_in']:.2f} in**  
- spacing north = **{spacing_n:.2f} ft**, spacing south = **{spacing_s:.2f} ft**  
"""
    )

    st.write("**Effective flange width rule (each side):**  be = min(ln/8, 8hf, sw/2),  sw = spacing − bw")

    st.markdown(
        f"""
- ln/8 = **{bf_pack['ln_over_8']:.2f} in**
- 8hf = **{bf_pack['eight_hf']:.2f} in**
- sw (north) = ( {spacing_n:.2f} ft ×12 − {bw:.2f} ) = **{bf_pack['sw_n']:.2f} in** → sw/2 = **{bf_pack['sw_n']/2:.2f} in**
- sw (south) = ( {spacing_s:.2f} ft ×12 − {bw:.2f} ) = **{bf_pack['sw_s']:.2f} in** → sw/2 = **{bf_pack['sw_s']/2:.2f} in**

**be_north = {bf_pack['be_n']:.2f} in**  
**be_south = {bf_pack['be_s']:.2f} in**  

**bf = bw + be_north + be_south = {bw:.2f} + {bf_pack['be_n']:.2f} + {bf_pack['be_s']:.2f} = {bf:.2f} in**
"""
    )

    st.subheader("2) Effective Depth")
    st.markdown(
        f"""
d = h − cover − stirrup_dia − bar_dia/2  
= {h:.2f} − {cover:.2f} − {stirrup_dia:.3f} − {bar_dia:.3f}/2  
**d = {d:.2f} in**
"""
    )

with col2:
    st.subheader("3) Required Steel from Strength (Mn = Mu/phi)")

    st.markdown(
        f"""
- Mu = **{Mu:.2f} kip-ft**
- φ = **{phi:.2f}**
- Required nominal moment: **Mn_req = Mu/φ = {Mu/phi:.2f} kip-ft**
"""
    )

    if err:
        st.error(err)
    else:
        st.success(f"As_required = **{As_req:.3f} in²** (from quadratic solution)")

    st.subheader("4) Selected Bars & Section Check")
    st.markdown(
        f"""
**Selected:** {int(n_bars)}–{bar_size} (bottom)  
- Bar area = {bar_area:.3f} in² each  
- Bar diameter = {bar_dia:.3f} in  
- **As_provided = {As_prov:.3f} in²**
"""
    )

    st.markdown(
        f"""
**Stress block & strain:**  
- β1 = **{resp_prov['beta1']:.3f}**  
- a = As fy / (0.85 fc' bf) = **{resp_prov['a']:.3f} in**  
- c = a/β1 = **{resp_prov['c']:.3f} in**  
- εt = (d − c)/c · 0.003 = **{resp_prov['eps_t']:.5f}**
"""
    )

    st.markdown(
        f"""
**Moment strength:**  
- Mn = As fy (d − a/2) = **{Mn_prov_kipft:.2f} kip-ft**  
- φMn = **{phiMn_prov_kipft:.2f} kip-ft**
"""
    )

    # Pass/Fail badges
    cA, cB = st.columns(2)
    with cA:
        st.metric("Strength check (φMn ≥ Mu)", "PASS" if strength_ok else "FAIL")
    with cB:
        st.metric("Tension-controlled (εt ≥ 0.005)", "PASS" if tension_control_ok else "FAIL")

st.divider()

# Final design line
final_line = f"{int(n_bars)}-{bar_size} bottom"
status = []
status.append("OK" if strength_ok else "NG")
status.append("Tension-controlled" if tension_control_ok else "Not tension-controlled")

st.subheader("Final Design")
st.markdown(
    f"""
**Final design:** **{final_line}**  
Result: **{', '.join(status)}**  
"""
)

with st.expander("Show bar database (editable in code)"):
    st.json(BAR_DB)
