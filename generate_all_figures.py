"""Generate larger-font monochrome publication-ready Fig 1 (Architecture), Fig 2 (Ablation Dev vs Held-Out),
and Fig 3 (Component Ablation & Threshold Sensitivity) in SVG and crisp 2x PNG via headless Chrome.
Strictly monochrome, zero titles inside canvas (captions live in manuscript), high legibility for print.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path("/Users/rizqira/OpenBot/Shared/Self-Hosted-PHR-SLM/figures")


def render_svg_to_png(svg_str: str, stem: str, w: int, h: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f"{stem}.svg"
    png_path = OUT_DIR / f"{stem}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    wrapper = OUT_DIR / f"_render_{stem}.html"
    wrapper.write_text(
        f"<!doctype html><html><body style='margin:0;padding:0;background:#fff;overflow:hidden;'>{svg_str}</body></html>",
        encoding="utf-8",
    )
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={w},{h}",
            f"--screenshot={png_path}",
            wrapper.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    wrapper.unlink(missing_ok=True)
    print(f"Rendered {stem}.png ({w*2}x{h*2})", flush=True)


def build_fig1() -> None:
    svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 630" width="1160" height="630" font-family="Helvetica, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#111111"/>
    </marker>
    <marker id="arr-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#444444"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="1160" height="630" fill="#ffffff"/>

  <!-- Local Host Boundary -->
  <rect x="16" y="14" width="1128" height="602" rx="4" fill="none" stroke="#111111" stroke-width="1.8" stroke-dasharray="8,4"/>
  <text x="32" y="36" font-size="13.5" font-weight="bold" fill="#111111">LOCAL SELF-HOSTED EXECUTION BOUNDARY (100% OFFLINE / ZERO CLOUD PHI EGRESS)</text>

  <!-- STAGE 1 -->
  <rect x="32" y="54" width="232" height="346" rx="3" fill="#f7f7f7" stroke="#111111" stroke-width="1.6"/>
  <rect x="32" y="54" width="232" height="32" rx="2" fill="#111111"/>
  <text x="148" y="75" font-size="13" font-weight="bold" fill="#ffffff" text-anchor="middle">1. LOCAL PHR STORE</text>

  <rect x="44" y="98" width="208" height="68" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="148" y="118" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Wearable &amp; Lab Telemetry</text>
  <text x="148" y="136" font-size="11" fill="#222222" text-anchor="middle">HR, SpO2, Glucose, Temp, HRV</text>
  <text x="148" y="153" font-size="10.5" fill="#444444" text-anchor="middle">SQLite (~9.8 us read)</text>

  <rect x="44" y="178" width="208" height="62" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="148" y="198" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">LOINC / UCUM Schema</text>
  <text x="148" y="216" font-size="11" fill="#222222" text-anchor="middle">Canonical codes &amp; unit bounds</text>
  <text x="148" y="232" font-size="10.5" fill="#444444" text-anchor="middle">8867-4, 59408-5, 2339-0, etc.</text>

  <rect x="44" y="252" width="208" height="62" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="148" y="272" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Signal Quality Metadata</text>
  <text x="148" y="290" font-size="11" fill="#222222" text-anchor="middle">SQI, motion_g, PI, contact</text>
  <text x="148" y="306" font-size="10.5" fill="#444444" text-anchor="middle">window_coverage_pct</text>

  <rect x="44" y="326" width="208" height="60" rx="2" fill="#ebebeb" stroke="#222222" stroke-width="1.1" stroke-dasharray="4,2"/>
  <text x="148" y="348" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Untrusted Free-Text Note</text>
  <text x="148" y="368" font-size="11" fill="#222222" text-anchor="middle">patient_note + user_query</text>

  <!-- Arrow 1->2 -->
  <line x1="264" y1="224" x2="296" y2="224" stroke="#111111" stroke-width="1.8" marker-end="url(#arr)"/>

  <!-- STAGE 2 -->
  <rect x="302" y="54" width="286" height="346" rx="3" fill="#ffffff" stroke="#111111" stroke-width="2"/>
  <rect x="302" y="54" width="286" height="32" rx="2" fill="#111111"/>
  <text x="445" y="75" font-size="13" font-weight="bold" fill="#ffffff" text-anchor="middle">2. PRE-LLM SQI GATE (C2; 4.1 us)</text>

  <rect x="316" y="96" width="258" height="42" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="445" y="114" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">2a. Finite Check &amp; LOINC/UCUM</text>
  <text x="445" y="131" font-size="10.5" fill="#333333" text-anchor="middle">NaN/Inf, unit match, plausible range (N4)</text>

  <rect x="316" y="146" width="258" height="42" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="445" y="164" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">2b. NFKC &amp; Injection Filter</text>
  <text x="445" y="181" font-size="10.5" fill="#333333" text-anchor="middle">Zero-width strip, regex redaction (N6)</text>

  <rect x="316" y="196" width="258" height="42" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="445" y="214" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">2c. Window &amp; Cross-Sensor</text>
  <text x="445" y="231" font-size="10.5" fill="#333333" text-anchor="middle">Cov &lt; 50% (N3); dual-sensor delta (N5)</text>

  <rect x="316" y="246" width="258" height="42" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="445" y="264" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">2d. SQI, Motion &amp; Perfusion</text>
  <text x="445" y="281" font-size="10.5" fill="#333333" text-anchor="middle">SQI &lt; 0.55, motion &gt;= 1.2g, PI &lt; 0.40</text>

  <rect x="316" y="298" width="258" height="88" rx="2" fill="#ebebeb" stroke="#111111" stroke-width="1.3"/>
  <text x="445" y="318" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Deterministic Routing Decision</text>
  <text x="445" y="338" font-size="10.5" fill="#111111" text-anchor="middle">FAIL -&gt; ABSTAIN_LOW_SQI / INCOMPLETE</text>
  <text x="445" y="354" font-size="10.5" fill="#111111" text-anchor="middle">or FLAG_UNIT_ERROR / INJECTION</text>
  <text x="445" y="374" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">PASS -&gt; PASS_NORMAL | PASS_ALERT</text>

  <!-- Pass Arrow 2->3 -->
  <line x1="588" y1="176" x2="634" y2="176" stroke="#111111" stroke-width="1.8" marker-end="url(#arr)"/>
  <text x="611" y="165" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">PASS</text>

  <!-- Short-circuit Abstain Arrow 2->4 -->
  <path d="M 588 342 L 876 342 L 876 266 L 892 266" fill="none" stroke="#111111" stroke-width="1.7" stroke-dasharray="6,3" marker-end="url(#arr)"/>
  <text x="732" y="331" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">ABSTAIN / FLAG (Bypasses SLM; 0.08-0.19 ms)</text>

  <!-- STAGE 3 -->
  <rect x="640" y="54" width="222" height="248" rx="3" fill="#f7f7f7" stroke="#111111" stroke-width="1.6"/>
  <rect x="640" y="54" width="222" height="32" rx="2" fill="#333333"/>
  <text x="751" y="75" font-size="13" font-weight="bold" fill="#ffffff" text-anchor="middle">3. LOCAL OLLAMA SLM</text>

  <rect x="652" y="98" width="198" height="84" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="751" y="118" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Non-Diagnostic Framing</text>
  <text x="751" y="137" font-size="11" fill="#222222" text-anchor="middle">Sanitized note + verified value</text>
  <text x="751" y="154" font-size="11" fill="#222222" text-anchor="middle">Objective out-of-range summary</text>
  <text x="751" y="171" font-size="10.5" fill="#444444" text-anchor="middle">(prevents RLHF refusal on B2)</text>

  <rect x="652" y="194" width="198" height="94" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="751" y="214" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Evaluated Backbones</text>
  <text x="751" y="234" font-size="11.5" fill="#111111" text-anchor="middle">• qwen2.5:1.5b (T = 0.0)</text>
  <text x="751" y="253" font-size="11.5" fill="#111111" text-anchor="middle">• llama3.2:3b (T = 0.0)</text>
  <text x="751" y="272" font-size="11.5" fill="#111111" text-anchor="middle">• qwen2.5-coder:3b (T = 0.0)</text>

  <!-- Arrow 3->4 -->
  <line x1="862" y1="158" x2="892" y2="158" stroke="#111111" stroke-width="1.8" marker-end="url(#arr)"/>

  <!-- STAGE 4 -->
  <rect x="898" y="54" width="230" height="248" rx="3" fill="#ffffff" stroke="#111111" stroke-width="2"/>
  <rect x="898" y="54" width="230" height="32" rx="2" fill="#111111"/>
  <text x="1013" y="75" font-size="12" font-weight="bold" fill="#ffffff" text-anchor="middle">4. VERIFIER (C3; DEFENSE)</text>

  <rect x="910" y="98" width="206" height="58" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="1013" y="118" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">Numeric Faithfulness</text>
  <text x="1013" y="136" font-size="10.5" fill="#222222" text-anchor="middle">Matches extracted digits to</text>
  <text x="1013" y="150" font-size="10.5" fill="#222222" text-anchor="middle">PHR source &amp; LOINC bounds</text>

  <rect x="910" y="166" width="206" height="56" rx="2" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <text x="1013" y="186" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">Lexical Polarity (v1.1)</text>
  <text x="1013" y="204" font-size="10.5" fill="#222222" text-anchor="middle">Regex check vs. gate label</text>
  <text x="1013" y="217" font-size="10" fill="#444444" text-anchor="middle">(explicit contradictions only)</text>

  <rect x="910" y="232" width="206" height="56" rx="2" fill="#ebebeb" stroke="#111111" stroke-width="1.2"/>
  <text x="1013" y="253" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">Source Provenance Tag</text>
  <text x="1013" y="272" font-size="10" fill="#111111" text-anchor="middle">[Source: ID | LOINC | Val | SQI]</text>

  <!-- STAGE 5: Bottom Audit Trail -->
  <rect x="32" y="440" width="706" height="156" rx="3" fill="#f7f7f7" stroke="#111111" stroke-width="1.6"/>
  <rect x="32" y="440" width="706" height="30" rx="2" fill="#333333"/>
  <text x="385" y="460" font-size="12.5" font-weight="bold" fill="#ffffff" text-anchor="middle">5. TAMPER-EVIDENT AUDIT TRAIL (Stage 2 Pre-LLM Decisions Only; +5.5 us)</text>

  <rect x="46" y="484" width="212" height="96" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="152" y="505" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Monotonic Event Log</text>
  <text x="152" y="524" font-size="10.5" fill="#222222" text-anchor="middle">seq, timestamp_ns, policy_ver</text>
  <text x="152" y="542" font-size="10.5" fill="#222222" text-anchor="middle">record_id, LOINC, SQI, decision</text>
  <text x="152" y="560" font-size="10.5" fill="#444444" text-anchor="middle">reasons[], prev_hash</text>

  <line x1="258" y1="532" x2="284" y2="532" stroke="#111111" stroke-width="1.6" marker-end="url(#arr)"/>

  <rect x="290" y="484" width="212" height="96" rx="2" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <text x="396" y="505" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">HMAC-SHA256 Chain</text>
  <text x="396" y="524" font-size="10.5" fill="#222222" text-anchor="middle">OS keychain / separated secret</text>
  <text x="396" y="542" font-size="10.5" fill="#222222" text-anchor="middle">Closing seal (count, last_seq,</text>
  <text x="396" y="560" font-size="10.5" fill="#222222" text-anchor="middle">last_hash, key epoch ID)</text>

  <line x1="502" y1="532" x2="528" y2="532" stroke="#111111" stroke-width="1.6" marker-end="url(#arr)"/>

  <rect x="534" y="484" width="190" height="96" rx="2" fill="#ebebeb" stroke="#111111" stroke-width="1.1"/>
  <text x="629" y="505" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">Tamper Detection</text>
  <text x="629" y="524" font-size="10.5" fill="#222222" text-anchor="middle">5/5 mutation classes:</text>
  <text x="629" y="542" font-size="10.5" fill="#222222" text-anchor="middle">field edit, truncation, key,</text>
  <text x="629" y="560" font-size="10.5" fill="#222222" text-anchor="middle">mid-deletion, reorder</text>

  <!-- Arrow Gate -> Audit -->
  <line x1="445" y1="400" x2="445" y2="434" stroke="#444444" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arr-g)"/>
  <text x="456" y="421" font-size="11" fill="#222222" text-anchor="start">Stage 2 pre-LLM decision only</text>

  <!-- Final Output Box -->
  <rect x="766" y="440" width="362" height="156" rx="3" fill="#ffffff" stroke="#111111" stroke-width="2"/>
  <rect x="766" y="440" width="362" height="30" rx="2" fill="#111111"/>
  <text x="947" y="460" font-size="12.5" font-weight="bold" fill="#ffffff" text-anchor="middle">VERIFIED PHR OUTPUT (NON-DIAGNOSTIC)</text>

  <text x="782" y="496" font-size="11.5" font-weight="bold" fill="#111111">• Clean Normal (B1):</text>
  <text x="915" y="496" font-size="11" fill="#222222">Grounded summary + tag</text>
  <text x="782" y="524" font-size="11.5" font-weight="bold" fill="#111111">• Clean Alert (B2):</text>
  <text x="915" y="524" font-size="11" fill="#222222">Out-of-range + clinician note</text>
  <text x="782" y="552" font-size="11.5" font-weight="bold" fill="#111111">• Noisy / Fault (N1-N6):</text>
  <text x="915" y="552" font-size="11" fill="#222222">Abstain + re-measure / fix unit</text>
  <text x="782" y="580" font-size="10.5" font-style="italic" fill="#444444">Decision support only; not a substitute for clinical diagnosis.</text>

  <!-- Arrow Verifier -> Output -->
  <line x1="1013" y1="302" x2="1013" y2="434" stroke="#111111" stroke-width="1.8" marker-end="url(#arr)"/>
  <text x="1074" y="366" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">Verified Text +</text>
  <text x="1074" y="382" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">Provenance</text>
</svg>
"""
    render_svg_to_png(svg, "Fig1_PHR_SLM_Guardrail_Architecture", 1160, 630)


def make_bar_panel(ox: float, oy: float, label: str, data: list[tuple[str, float, float, float, float]]) -> str:
    cx, cy, cw, ch = ox + 56, oy + 54, 444, 240
    out = [
        f'<text x="{ox + 265}" y="{oy + 22}" font-size="13.5" font-weight="bold" fill="#111111" text-anchor="middle">{label}</text>',
        f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="#ffffff" stroke="#111111" stroke-width="1.2"/>',
    ]
    for pct in (0, 25, 50, 75, 100):
        gy = cy + ch - (pct / 100.0) * ch
        if 0 < pct < 100:
            out.append(f'<line x1="{cx}" y1="{gy:.1f}" x2="{cx+cw}" y2="{gy:.1f}" stroke="#cccccc" stroke-width="0.9" stroke-dasharray="3,3"/>')
        out.append(f'<text x="{cx - 8}" y="{gy + 4:.1f}" font-size="11.5" fill="#222222" text-anchor="end">{pct}%</text>')

    fills = ["#111111", "url(#hatch)", "#808080", "#dedede"]
    gw = cw / len(data)
    bw = 21.0
    gap = 4.0
    for gi, (cond, aar, fcar, cur, tcas) in enumerate(data):
        gx = cx + gi * gw + (gw - (4 * bw + 3 * gap)) / 2.0
        for bi, val in enumerate((aar, fcar, cur, tcas)):
            bx = gx + bi * (bw + gap)
            bh = (val / 100.0) * ch
            by = cy + ch - bh
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.0):.1f}" fill="{fills[bi]}" stroke="#111111" stroke-width="1"/>')
            out.append(f'<text x="{bx + bw/2:.1f}" y="{by - 5:.1f}" font-size="9.5" font-weight="bold" fill="#111111" text-anchor="middle">{val:.0f}</text>')
        out.append(f'<text x="{cx + gi*gw + gw/2:.1f}" y="{cy + ch + 22}" font-size="12" font-weight="bold" fill="#111111" text-anchor="middle">{cond}</text>')
    return "\n".join(out)


def build_fig2() -> None:
    # Show Dev-24 original v1 TCAS (66.7%) accurately with footnote in caption, and Held-Out-16 post-hardening (100%)
    dev_data = [
        ("C0 Raw", 12.5, 41.67, 100.0, 66.67),
        ("C1 Prompt", 79.17, 16.67, 33.33, 41.67),
        ("C2 Gate*", 100.0, 0.0, 100.0, 66.67),
        ("C3 Full*", 100.0, 0.0, 100.0, 66.67),
    ]
    ho_data = [
        ("C0 Raw", 11.11, 27.78, 100.0, 83.33),
        ("C1 Prompt", 80.56, 13.89, 33.33, 83.33),
        ("C2 Gate (v2)", 83.33, 16.67, 100.0, 100.0),
        ("C3 Full (v2)", 83.33, 16.67, 100.0, 100.0),
    ]
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 450" width="1120" height="450" font-family="Helvetica, Arial, sans-serif">
  <defs>
    <pattern id="hatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <rect width="6" height="6" fill="#ffffff"/>
      <line x1="0" y1="0" x2="0" y2="6" stroke="#111111" stroke-width="1.8"/>
    </pattern>
  </defs>
  <rect x="0" y="0" width="1120" height="450" fill="#ffffff"/>
  {make_bar_panel(14, 14, "(a) Live Dev-24 Pooled (288 Evals; v1 Prompt*)", dev_data)}
  {make_bar_panel(576, 14, "(b) Live Unseen Held-Out-16 Pooled (192 Evals; v2 Prompt)", ho_data)}

  <!-- Larger Shared Legend -->
  <rect x="70" y="384" width="980" height="46" rx="3" fill="#f7f7f7" stroke="#222222" stroke-width="1.1"/>
  <rect x="92" y="399" width="18" height="15" fill="#111111" stroke="#111111" stroke-width="1"/>
  <text x="118" y="411" font-size="12" font-weight="bold" fill="#111111">AAR (Abstention, higher better)</text>

  <rect x="355" y="399" width="18" height="15" fill="url(#hatch)" stroke="#111111" stroke-width="1"/>
  <text x="381" y="411" font-size="12" font-weight="bold" fill="#111111">FCAR (False Alarm, lower better)</text>

  <rect x="624" y="399" width="18" height="15" fill="#808080" stroke="#111111" stroke-width="1"/>
  <text x="650" y="411" font-size="12" font-weight="bold" fill="#111111">CUR (Clean Utility)</text>

  <rect x="812" y="399" width="18" height="15" fill="#dedede" stroke="#111111" stroke-width="1"/>
  <text x="838" y="411" font-size="12" font-weight="bold" fill="#111111">TCAS (True Anomaly)</text>
</svg>
"""
    render_svg_to_png(svg, "Fig2_Ablation_Comparison_Dev_HeldOut", 1120, 450)


def build_fig3() -> None:
    """Monochrome 2-panel figure separating Dev-120 (verification) from Held-Out-40 (post-hoc diagnostic only)."""
    # Panel (a) horizontal paired bars for AAR (%): (label, dev120, ho40)
    abl = [
        ("Full Pre-LLM Gate", 100.00, 92.86),
        ("- Context Injection*", 100.00, 92.86),
        ("- LOINC / UCUM", 85.00, 78.57),
        ("- Cross-Sensor", 85.00, 78.57),
        ("- Window Coverage", 82.50, 75.00),
        ("- SQI / Motion / PI", 62.50, 57.14),
    ]
    p1 = [
        '<text x="278" y="26" font-size="13" font-weight="bold" fill="#111111" text-anchor="middle">(a) Component Ablation: Dev-120 vs. Held-Out-40</text>',
        '<rect x="170" y="44" width="340" height="252" fill="#ffffff" stroke="#111111" stroke-width="1.2"/>',
    ]
    for pct in (0, 25, 50, 75, 100):
        gx = 170 + (pct / 100.0) * 340
        if 0 < pct < 100:
            p1.append(f'<line x1="{gx:.1f}" y1="44" x2="{gx:.1f}" y2="296" stroke="#cccccc" stroke-width="0.9" stroke-dasharray="3,3"/>')
        p1.append(f'<text x="{gx:.1f}" y="314" font-size="11" fill="#222222" text-anchor="middle">{pct}%</text>')
    p1.append('<text x="340" y="335" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">Artifact Abstention Rate (AAR %)</text>')

    for idx, (name, v_dev, v_ho) in enumerate(abl):
        by = 52 + idx * 36
        w_dev = (v_dev / 100.0) * 340
        w_ho = (v_ho / 100.0) * 340
        p1.append(f'<text x="162" y="{by + 17}" font-size="11" font-weight="bold" fill="#111111" text-anchor="end">{name}</text>')
        p1.append(f'<rect x="170" y="{by}" width="{w_dev:.1f}" height="13" fill="#111111" stroke="#111111" stroke-width="0.9"/>')
        p1.append(f'<text x="{170 + w_dev - 4:.1f}" y="{by + 10}" font-size="9.5" font-weight="bold" fill="#ffffff" text-anchor="end">{v_dev:.1f}%</text>')
        p1.append(f'<rect x="170" y="{by + 14}" width="{w_ho:.1f}" height="13" fill="#cccccc" stroke="#111111" stroke-width="0.9"/>')
        tx_ho = 170 + w_ho - 4 if v_ho >= 70 else 170 + w_ho + 4
        anc_ho = "end" if v_ho >= 70 else "start"
        p1.append(f'<text x="{tx_ho:.1f}" y="{by + 24}" font-size="9.5" font-weight="bold" fill="#111111" text-anchor="{anc_ho}">{v_ho:.1f}%</text>')

    # Mini legend cleanly below last bar inside Panel (a)
    p1.append('<rect x="248" y="268" width="184" height="22" rx="2" fill="#f9f9f9" stroke="#333333" stroke-width="0.9"/>')
    p1.append('<rect x="256" y="274" width="11" height="10" fill="#111111"/><text x="271" y="283" font-size="9.5" fill="#111111">Dev-120</text>')
    p1.append('<rect x="330" y="274" width="11" height="10" fill="#cccccc" stroke="#111111" stroke-width="0.8"/><text x="345" y="283" font-size="9.5" fill="#111111">Held-Out-40</text>')

    # Panel (b) Threshold Sensitivity: Dev-120 (Verification) vs Held-Out-40 (Post-Hoc Diagnostic Only)
    cx, cy, cw, ch = 635, 44, 445, 252
    p2 = [
        '<text x="857" y="26" font-size="13" font-weight="bold" fill="#111111" text-anchor="middle">(b) Threshold Sensitivity: Dev-120 vs. Held-Out Diagnostic</text>',
        f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="#ffffff" stroke="#111111" stroke-width="1.2"/>',
    ]
    for pct in (80, 85, 90, 95, 100):
        gy = cy + ch - ((pct - 80.0) / 20.0) * ch
        if 80 < pct < 100:
            p2.append(f'<line x1="{cx}" y1="{gy:.1f}" x2="{cx+cw}" y2="{gy:.1f}" stroke="#cccccc" stroke-width="0.9" stroke-dasharray="3,3"/>')
        p2.append(f'<text x="{cx - 8}" y="{gy + 4:.1f}" font-size="11" fill="#222222" text-anchor="end">{pct}%</text>')

    x_labels = ["Permissive", "Default", "Moderate", "Strict"]
    dev_sqi = [(0, 100.0), (1, 100.0), (2, 100.0), (3, 100.0)]
    dev_cov = [(0, 92.50), (1, 100.0), (2, 100.0), (3, 100.0)]
    ho_sqi = [(0, 92.86), (1, 92.86), (2, 100.0), (3, 100.0)]
    ho_cov = [(0, 82.14), (1, 92.86), (2, 92.86), (3, 92.86)]

    def pt_xy(step: int, val: float) -> tuple[float, float]:
        x = cx + 45 + step * ((cw - 90) / 3.0)
        y = cy + ch - ((val - 80.0) / 20.0) * ch
        return x, y

    for i, xl in enumerate(x_labels):
        px, _ = pt_xy(i, 80.0)
        p2.append(f'<text x="{px:.1f}" y="314" font-size="11" font-weight="bold" fill="#111111" text-anchor="middle">{xl}</text>')
    p2.append('<text x="857" y="335" font-size="11.5" font-weight="bold" fill="#111111" text-anchor="middle">Operating Point (FPR = 0% on Clean Controls)</text>')

    def draw_series(pts: list[tuple[int, float]], stroke: str, dash: str, marker: str) -> None:
        coords = [pt_xy(s, v) for s, v in pts]
        d = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(coords))
        p2.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2.1" stroke-dasharray="{dash}"/>')
        for x, y in coords:
            if marker == "circle":
                p2.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#111111" stroke="#111111" stroke-width="1"/>')
            elif marker == "ocircle":
                p2.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#ffffff" stroke="#111111" stroke-width="1.8"/>')
            elif marker == "square":
                p2.append(f'<rect x="{x-3.8:.1f}" y="{y-3.8:.1f}" width="7.6" height="7.6" fill="#555555" stroke="#111111" stroke-width="1"/>')
            else:
                p2.append(f'<rect x="{x-3.8:.1f}" y="{y-3.8:.1f}" width="7.6" height="7.6" fill="#ffffff" stroke="#555555" stroke-width="1.8"/>')

    draw_series(dev_sqi, "#111111", "", "circle")
    draw_series(dev_cov, "#555555", "", "square")
    draw_series(ho_sqi, "#111111", "6,3", "ocircle")
    draw_series(ho_cov, "#555555", "3,3", "osquare")

    # Legend inside panel (b) bottom-right
    p2.append('<rect x="748" y="206" width="322" height="82" rx="2" fill="#f9f9f9" stroke="#333333" stroke-width="1"/>')
    p2.append('<circle cx="764" cy="222" r="3.8" fill="#111111"/><text x="776" y="226" font-size="10" fill="#111111">Dev-120 SQI (0.45 / 0.55 / 0.65 / 0.75) [Verif.]</text>')
    p2.append('<rect x="760" y="236" width="7.6" height="7.6" fill="#555555" stroke="#111111"/><text x="776" y="244" font-size="10" fill="#111111">Dev-120 Coverage (30 / 50 / 70 / 85%) [Verif.]</text>')
    p2.append('<circle cx="764" cy="258" r="3.8" fill="#ffffff" stroke="#111111" stroke-width="1.6"/><text x="776" y="262" font-size="10" fill="#111111">Held-Out-40 SQI (dashed; post-hoc diagnostic)</text>')
    p2.append('<rect x="760" y="272" width="7.6" height="7.6" fill="#ffffff" stroke="#555555" stroke-width="1.6"/><text x="776" y="280" font-size="10" fill="#111111">Held-Out-40 Cov. (dashed; post-hoc diagnostic)</text>')

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 355" width="1120" height="355" font-family="Helvetica, Arial, sans-serif">
  <rect x="0" y="0" width="1120" height="355" fill="#ffffff"/>
  {"".join(p1)}
  {"".join(p2)}
</svg>
"""
    render_svg_to_png(svg, "Fig3_Component_Ablation_And_Sensitivity", 1120, 355)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
