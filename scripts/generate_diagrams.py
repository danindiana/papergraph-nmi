#!/usr/bin/env python3
"""Generate 6 high-craft Tenstorrent-themed technical SVG diagrams for PaperGraph NMI."""

from __future__ import annotations

from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SVG_HEAD = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0d0a18"/>
      <stop offset="100%" stop-color="#140f24"/>
    </linearGradient>
    <linearGradient id="purpleCard" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#22173d"/>
      <stop offset="100%" stop-color="#171029"/>
    </linearGradient>
    <linearGradient id="cyanGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#00e5ff"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="accentPurple" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#a855f7"/>
      <stop offset="100%" stop-color="#6d28d9"/>
    </linearGradient>
    <linearGradient id="emeraldGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
    <linearGradient id="coralGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#fb7185"/>
      <stop offset="100%" stop-color="#f43f5e"/>
    </linearGradient>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#00e5ff"/>
    </marker>
    <marker id="arrowPurple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c084fc"/>
    </marker>
    <marker id="arrowEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>
  <rect width="{w}" height="{h}" rx="18" fill="url(#bgGrad)"/>
  <rect x="1.5" y="1.5" width="{w_in}" height="{h_in}" rx="16.5" fill="none" stroke="#3b2663" stroke-width="1.5"/>
"""

def header_bar(title: str, subtitle: str, tag: str, w: int = 1200) -> str:
    return f"""
  <rect x="28" y="22" width="164" height="26" rx="13" fill="#2e1a52" stroke="#8b5cf6" stroke-width="1"/>
  <text x="110" y="39" text-anchor="middle" fill="#ddd6fe" font-size="11.5" font-weight="700" font-family="JetBrains Mono, monospace">{tag}</text>
  <text x="208" y="40" fill="#f8fafc" font-size="22" font-weight="700">{title}</text>
  <text x="28" y="68" fill="#a78bfa" font-size="13">{subtitle}</text>
  <line x1="28" y1="82" x2="{w - 28}" y2="82" stroke="#2d1f4d" stroke-width="1.2"/>
"""

def footer_bar(text: str, w: int, h: int) -> str:
    return f"""
  <line x1="28" y1="{h - 40}" x2="{w - 28}" y2="{h - 40}" stroke="#2d1f4d" stroke-width="1"/>
  <text x="28" y="{h - 18}" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">{text}</text>
  <text x="{w - 28}" y="{h - 18}" text-anchor="end" fill="#c084fc" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">github.com/danindiana/papergraph-nmi</text>
</svg>
"""

def build_01_silicon_pipeline() -> str:
    w, h = 1200, 660
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "Dual Tenstorrent Grayskull (e150 + e75) Silicon Transformer Pipeline",
        "Zero-copy 2D full-grid multicore flattening, L1 SRAM residency (B=32, S=128), and 128x PCIe readback compression",
        "SILICON PIPELINE",
        w,
    )
    # Left: Host WordPiece + Work-Stealing Queue
    s += """
  <rect x="28" y="102" width="248" height="494" rx="14" fill="url(#purpleCard)" stroke="#6d28d9" stroke-width="1.5"/>
  <text x="46" y="130" fill="#e9d5ff" font-size="14" font-weight="700">spinoza Host (Ryzen 7 7700)</text>
  <text x="46" y="150" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">gs_nmi_coprocessor :8889</text>

  <rect x="44" y="170" width="216" height="84" rx="10" fill="#120d22" stroke="#4c1d95"/>
  <text x="58" y="194" fill="#00e5ff" font-size="12.5" font-weight="700">1. C++20 WordPiece + Emb</text>
  <text x="58" y="214" fill="#cbd5e1" font-size="11">AVX2 FP32 lookup + exact LN</text>
  <text x="58" y="232" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">Batch B=32, S=128 -> BF16</text>

  <rect x="44" y="274" width="216" height="96" rx="10" fill="#120d22" stroke="#8b5cf6"/>
  <text x="58" y="298" fill="#c084fc" font-size="12.5" font-weight="700">2. UMD-Safe Work Queue</text>
  <text x="58" y="318" fill="#cbd5e1" font-size="11">Single-process flock() owns</text>
  <text x="58" y="335" fill="#cbd5e1" font-size="11">both devices via CreateDevices</text>
  <text x="58" y="355" fill="#34d399" font-size="10.5" font-family="JetBrains Mono, monospace">58% e150 / 42% e75 steal</text>

  <rect x="44" y="390" width="216" height="92" rx="10" fill="#120d22" stroke="#0891b2"/>
  <text x="58" y="414" fill="#38bdf8" font-size="12.5" font-weight="700">3. Row-0 Slice Readback</text>
  <text x="58" y="434" fill="#cbd5e1" font-size="11">On-device mean/CLS pool:</text>
  <text x="58" y="452" fill="#34d399" font-size="11.5" font-weight="700" font-family="JetBrains Mono, monospace">6.3 MB -> 24 KB (128x cut)</text>
  <text x="58" y="470" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">0.16 ms D2H over PCIe</text>

  <rect x="44" y="502" width="216" height="76" rx="10" fill="#1a112c" stroke="#10b981"/>
  <text x="58" y="526" fill="#34d399" font-size="12" font-weight="700">Sustained Dual-Card Perf</text>
  <text x="58" y="546" fill="#f8fafc" font-size="12.5" font-weight="700" font-family="JetBrains Mono, monospace">4,130 pass/s (MiniLM)</text>
  <text x="58" y="564" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">2,814 pass/s (BGE-small)</text>
"""
    # Center: Dual Grayskull Device Grids
    s += """
  <!-- Device 0: Grayskull e150 -->
  <rect x="316" y="102" width="420" height="236" rx="14" fill="url(#purpleCard)" stroke="#00e5ff" stroke-width="1.6"/>
  <text x="336" y="130" fill="#00e5ff" font-size="15" font-weight="700">Device 0: Grayskull e150 (PCIe Gen4 x16)</text>
  <text x="336" y="149" fill="#cbd5e1" font-size="11.5" font-family="JetBrains Mono, monospace">12 x 9 = 108 Tensix Cores · 108 MiB L1 SRAM · 1.2 GHz</text>
"""
    # Draw 12x9 mini grid
    gx0, gy0 = 336, 162
    cw, ch = 15, 11
    for r in range(9):
        for c in range(12):
            fill = "#0891b2" if (r + c) % 3 != 0 else "#6d28d9"
            s += f'  <rect x="{gx0 + c * 18}" y="{gy0 + r * 14}" width="{cw}" height="{ch}" rx="2" fill="{fill}" opacity="0.88"/>\n'
    s += """
  <rect x="566" y="162" width="154" height="124" rx="10" fill="#100b1e" stroke="#0891b2"/>
  <text x="578" y="184" fill="#e2e8f0" font-size="11.5" font-weight="700">CoreGrid(12, 9)</text>
  <text x="578" y="204" fill="#00e5ff" font-size="11" font-family="JetBrains Mono, monospace">2,431 pass/s MiniLM</text>
  <text x="578" y="222" fill="#34d399" font-size="11" font-family="JetBrains Mono, monospace">1,648 pass/s BGE-s</text>
  <text x="578" y="242" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">Power: ~52 W</text>
  <text x="578" y="259" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">Temp: 52.4 C</text>
  <text x="578" y="276" fill="#34d399" font-size="10.5" font-family="JetBrains Mono, monospace">PCIe AER: 0</text>
  <text x="336" y="324" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">Flattened 2D GEMMs: [1, 1, 4096, 384] saturate all 108 cores</text>

  <!-- Device 1: Grayskull e75 -->
  <rect x="316" y="360" width="420" height="236" rx="14" fill="url(#purpleCard)" stroke="#a855f7" stroke-width="1.6"/>
  <text x="336" y="388" fill="#c084fc" font-size="15" font-weight="700">Device 1: Grayskull e75 (PCIe Gen3 x4)</text>
  <text x="336" y="407" fill="#cbd5e1" font-size="11.5" font-family="JetBrains Mono, monospace">11 x 8 = 88 Tensix Cores · 88 MiB L1 SRAM · 1.0 GHz</text>
"""
    gx1, gy1 = 336, 420
    for r in range(8):
        for c in range(11):
            fill = "#7c3aed" if (r + c) % 3 != 0 else "#0284c7"
            s += f'  <rect x="{gx1 + c * 19}" y="{gy1 + r * 15}" width="16" height="12" rx="2" fill="{fill}" opacity="0.88"/>\n'
    s += """
  <rect x="566" y="420" width="154" height="124" rx="10" fill="#100b1e" stroke="#7c3aed"/>
  <text x="578" y="442" fill="#e2e8f0" font-size="11.5" font-weight="700">CoreGrid(11, 8)</text>
  <text x="578" y="462" fill="#00e5ff" font-size="11" font-family="JetBrains Mono, monospace">1,699 pass/s MiniLM</text>
  <text x="578" y="480" fill="#34d399" font-size="11" font-family="JetBrains Mono, monospace">1,166 pass/s BGE-s</text>
  <text x="578" y="500" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">Power: ~35 W</text>
  <text x="578" y="517" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">Temp: 47.8 C</text>
  <text x="578" y="534" fill="#34d399" font-size="10.5" font-family="JetBrains Mono, monospace">PCIe AER: 0</text>
  <text x="336" y="582" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">99.9% linear scaling across 196 combined Tensix cores</text>

  <!-- Arrows from host to devices -->
  <path d="M 276 300 L 312 220" stroke="#00e5ff" stroke-width="2.2" fill="none" marker-end="url(#arrowCyan)"/>
  <path d="M 276 334 L 312 458" stroke="#c084fc" stroke-width="2.2" fill="none" marker-end="url(#arrowPurple)"/>

  <!-- Right Column: Fused On-Chip Layer Stack -->
  <rect x="774" y="102" width="398" height="494" rx="14" fill="url(#purpleCard)" stroke="#34d399" stroke-width="1.5"/>
  <text x="794" y="130" fill="#34d399" font-size="15" font-weight="700">Fused L1-Resident Layer Pipeline</text>
  <text x="794" y="149" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">8.2x - 10.9x speedup vs naive 4D DRAM</text>

  <rect x="794" y="168" width="358" height="62" rx="9" fill="#100b1e" stroke="#38bdf8"/>
  <text x="808" y="191" fill="#38bdf8" font-size="12.5" font-weight="700">Fused QKV Linear + nlp_create_qkv_heads</text>
  <text x="808" y="211" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">[1,1,B*S,384] @ [384,1152] (BFP8 HiFi2, L1)</text>

  <rect x="794" y="246" width="358" height="62" rx="9" fill="#100b1e" stroke="#a855f7"/>
  <text x="808" y="269" fill="#c084fc" font-size="12.5" font-weight="700">Scaled Dot-Product Attention (12 Heads)</text>
  <text x="808" y="289" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">Q@K^T -> scale_mask_softmax(stable) -> @V</text>

  <rect x="794" y="324" width="358" height="62" rx="9" fill="#100b1e" stroke="#34d399"/>
  <text x="808" y="347" fill="#34d399" font-size="12.5" font-weight="700">Out Proj + Fused Residual LayerNorm</text>
  <text x="808" y="367" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">Compact ROW_MAJOR LN weights [1,1,12,32] L1</text>

  <rect x="794" y="402" width="358" height="62" rx="9" fill="#100b1e" stroke="#fb7185"/>
  <text x="808" y="425" fill="#fb7185" font-size="12.5" font-weight="700">FFN Up + Fused GELU -> FFN Down + LN</text>
  <text x="808" y="445" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">384 -> 1536 -> 384 (BFP8 HiFi2, 0 DRAM spill)</text>

  <rect x="794" y="480" width="358" height="96" rx="9" fill="#16102b" stroke="#fbbf24"/>
  <text x="808" y="504" fill="#fbbf24" font-size="12.5" font-weight="700">On-Device Pool + ABTT Projection</text>
  <text x="808" y="524" fill="#e2e8f0" font-size="11" font-family="JetBrains Mono, monospace">[B,1,32,S] @ [B,1,S,384] -> untilize -> slice(0)</text>
  <text x="808" y="543" fill="#34d399" font-size="11" font-family="JetBrains Mono, monospace">Custom TRISC ABTT + SFPU L2-Norm (cos=0.99999)</text>
  <text x="808" y="562" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">439,667 vectors in 190.46 s · 4.81 Wh ($0.00058)</text>

  <path d="M 736 220 L 770 220" stroke="#34d399" stroke-width="2.2" fill="none" marker-end="url(#arrowEmerald)"/>
  <path d="M 736 478 L 770 478" stroke="#34d399" stroke-width="2.2" fill="none" marker-end="url(#arrowEmerald)"/>
"""
    s += footer_bar("Measured on spinoza: Dual Grayskull e150 (108c) + e75 (88c), tt-metal v0.55.0, bfp8_hifi2, cos=0.9983 vs FP32", w, h)
    return s


def build_02_custom_tensix_kernel() -> str:
    w, h = 1200, 640
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "Custom Bare-Metal Grayskull RISC-V Tensix Kernel: Fused ABTT + L2-Norm",
        "Zero host round-trip inside a single Tensix core: NCRISC Reader -> TRISC Matrix/SFPU Compute -> BRISC Writer",
        "CUSTOM KERNELS",
        w,
    )
    s += """
  <!-- NCRISC Reader -->
  <rect x="28" y="106" width="286" height="466" rx="14" fill="url(#purpleCard)" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="48" y="136" fill="#38bdf8" font-size="15" font-weight="700">1. NCRISC Dataflow Reader</text>
  <text x="48" y="156" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">reader_abtt_l2norm.cpp</text>

  <rect x="46" y="176" width="250" height="82" rx="10" fill="#100b1e" stroke="#0284c7"/>
  <text x="60" y="200" fill="#e2e8f0" font-size="12" font-weight="700">CBIndex::c_0 (2-Tile Double Buf)</text>
  <text x="60" y="220" fill="#00e5ff" font-size="11" font-family="JetBrains Mono, monospace">X[mt, 0..Kt-1] (BF16 32x32)</text>
  <text x="60" y="240" fill="#94a3b8" font-size="10.5">InterleavedAddrGenFast&lt;true&gt;</text>

  <rect x="46" y="276" width="250" height="82" rx="10" fill="#100b1e" stroke="#8b5cf6"/>
  <text x="60" y="300" fill="#e2e8f0" font-size="12" font-weight="700">CBIndex::c_1 (Persistent L1)</text>
  <text x="60" y="320" fill="#c084fc" font-size="11" font-family="JetBrains Mono, monospace">Corpus Mean mu[0..Kt-1]</text>
  <text x="60" y="340" fill="#94a3b8" font-size="10.5">Loaded once, reused across Mt</text>

  <rect x="46" y="376" width="250" height="82" rx="10" fill="#100b1e" stroke="#fb7185"/>
  <text x="60" y="400" fill="#e2e8f0" font-size="12" font-weight="700">CBIndex::c_2 (2-Tile Double Buf)</text>
  <text x="60" y="420" fill="#fb7185" font-size="11" font-family="JetBrains Mono, monospace">P_nmi = I - 0.70 Q Q^T</text>
  <text x="60" y="440" fill="#94a3b8" font-size="10.5">Column-major tile streaming</text>

  <rect x="46" y="476" width="250" height="76" rx="10" fill="#17102a" stroke="#34d399"/>
  <text x="60" y="500" fill="#34d399" font-size="11.5" font-weight="700">NoC0 Async Tile DMA</text>
  <text x="60" y="520" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">noc_async_read_tile()</text>
  <text x="60" y="538" fill="#94a3b8" font-size="10.5">Grid: 108c (e150) / 88c (e75)</text>

  <!-- TRISC Compute Engine -->
  <rect x="358" y="106" width="496" height="466" rx="14" fill="url(#purpleCard)" stroke="#a855f7" stroke-width="1.8"/>
  <text x="378" y="136" fill="#e9d5ff" font-size="15.5" font-weight="700">2. TRISC0/1/2 Matrix + SFPU Compute Core</text>
  <text x="378" y="156" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">abtt_fused_l2norm_compute.cpp (L1 Scratch CB24..CB27)</text>

  <rect x="378" y="176" width="456" height="62" rx="10" fill="#110b22" stroke="#38bdf8"/>
  <text x="394" y="200" fill="#00e5ff" font-size="12.5" font-weight="700">Stage 1 · Mean-Centering (FPU Eltwise)</text>
  <text x="394" y="222" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">sub_tiles(c_0, c_1) -> X_c = X - mu -> pack(c_24)</text>

  <rect x="378" y="254" width="456" height="62" rx="10" fill="#110b22" stroke="#a855f7"/>
  <text x="394" y="278" fill="#c084fc" font-size="12.5" font-weight="700">Stage 2 · ABTT Orthogonal Matmul (HiFi2 Matrix Engine)</text>
  <text x="394" y="300" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">matmul_tiles(c_24, c_2) -> Y = X_c @ P_nmi -> pack(c_25)</text>

  <rect x="378" y="332" width="456" height="62" rx="10" fill="#110b22" stroke="#fbbf24"/>
  <text x="394" y="356" fill="#fbbf24" font-size="12.5" font-weight="700">Stage 3 · Row-Wise Squared Norm Reduction</text>
  <text x="394" y="378" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">mul_tiles(Y,Y) -> reduce_tile&lt;SUM, REDUCE_ROW&gt; -> dst[0]</text>

  <rect x="378" y="410" width="456" height="62" rx="10" fill="#110b22" stroke="#fb7185"/>
  <text x="394" y="434" fill="#fb7185" font-size="12.5" font-weight="700">Stage 4 · SFPU Inverse L2 Norm (In-Register)</text>
  <text x="394" y="456" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">add_unary_tile(eps) -> sqrt_tile() -> recip_tile() -> c_27</text>

  <rect x="378" y="488" width="456" height="64" rx="10" fill="#110b22" stroke="#34d399"/>
  <text x="394" y="512" fill="#34d399" font-size="12.5" font-weight="700">Stage 5 · Broadcast-Column Unit Scaling</text>
  <text x="394" y="534" fill="#e2e8f0" font-size="11.5" font-family="JetBrains Mono, monospace">mul_tiles_bcast&lt;COL&gt;(c_25, c_27) -> pack(c_16)</text>

  <!-- BRISC Writer -->
  <rect x="898" y="106" width="274" height="466" rx="14" fill="url(#purpleCard)" stroke="#34d399" stroke-width="1.6"/>
  <text x="918" y="136" fill="#34d399" font-size="15" font-weight="700">3. BRISC Writer</text>
  <text x="918" y="156" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">writer_abtt_l2norm.cpp</text>

  <rect x="916" y="180" width="238" height="100" rx="10" fill="#100b1e" stroke="#10b981"/>
  <text x="930" y="206" fill="#e2e8f0" font-size="12" font-weight="700">CBIndex::c_16 -> DRAM</text>
  <text x="930" y="226" fill="#34d399" font-size="11" font-family="JetBrains Mono, monospace">noc_async_write_tile()</text>
  <text x="930" y="246" fill="#cbd5e1" font-size="11">Unit-norm isotropic BF16</text>
  <text x="930" y="264" fill="#94a3b8" font-size="10.5">tiles ready for f16 slab</text>

  <rect x="916" y="304" width="238" height="114" rx="10" fill="#100b1e" stroke="#fbbf24"/>
  <text x="930" y="328" fill="#fbbf24" font-size="12" font-weight="700">Companion Analogy Kernel</text>
  <text x="930" y="348" fill="#e2e8f0" font-size="11" font-family="JetBrains Mono, monospace">cosine_topk_score_compute</text>
  <text x="930" y="368" fill="#cbd5e1" font-size="11">Fuses Q @ K^T + SFPU</text>
  <text x="930" y="386" fill="#cbd5e1" font-size="11">ReLU(S - tau) floor clamp</text>
  <text x="930" y="404" fill="#34d399" font-size="10.5" font-family="JetBrains Mono, monospace">max_abs_err = 0.00000</text>

  <rect x="916" y="440" width="238" height="112" rx="10" fill="#151026" stroke="#a855f7"/>
  <text x="930" y="464" fill="#e9d5ff" font-size="12" font-weight="700">Verified Kernel Parity</text>
  <text x="930" y="486" fill="#00e5ff" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">mean_cos = 0.99999</text>
  <text x="930" y="506" fill="#34d399" font-size="11.5" font-family="JetBrains Mono, monospace">min_cos  = 0.99999</text>
  <text x="930" y="526" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace">norm_err &lt; 0.0040</text>
  <text x="930" y="544" fill="#94a3b8" font-size="10.5">ASan+UBSan + tt-metal OK</text>

  <!-- Connecting Arrows -->
  <line x1="314" y1="215" x2="354" y2="215" stroke="#00e5ff" stroke-width="2.4" marker-end="url(#arrowCyan)"/>
  <line x1="314" y1="315" x2="354" y2="290" stroke="#c084fc" stroke-width="2.4" marker-end="url(#arrowPurple)"/>
  <line x1="314" y1="415" x2="354" y2="300" stroke="#fb7185" stroke-width="2.4" marker-end="url(#arrowPurple)"/>
  <line x1="854" y1="520" x2="894" y2="240" stroke="#34d399" stroke-width="2.4" marker-end="url(#arrowEmerald)"/>
"""
    s += footer_bar("Host launcher: include/gs_custom_kernels.hpp · Kernels: kernels/dataflow/*.cpp & kernels/compute/*.cpp", w, h)
    return s


def build_03_seven_space_nmi() -> str:
    w, h = 1200, 650
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "Seven Persistent Float16 Semantic Spaces & ABTT Isotropic NMI Geometry",
        "439,667 unit-normalized 384-d vectors (622.5 MB) + why ABTT cone debiasing lifts cross-domain AUROC from 0.4693 to 0.9147",
        "NMI GEOMETRY",
        w,
    )
    spaces = [
        ("1. abstracts", "46,840", "54.0 MB", "#38bdf8", "Title + motivation / abstract summaries"),
        ("2. passages", "203,715", "253.7 MB", "#00e5ff", "Section-aware & symbolic-logic passages"),
        ("3. mechanisms (+aux)", "4,536", "11.2 MB", "#a855f7", "1,512 FormalMechanisms + 3,024 IO slabs"),
        ("4. equations", "60,000", "79.6 MB", "#c084fc", "Canonical SymPy, alpha-sig, LaTeX"),
        ("5. graph_relations", "58,846", "95.3 MB", "#818cf8", "Typed scientific_relationships edges"),
        ("6. counterevidence", "54,980", "109.7 MB", "#fb7185", "Negative results, failures, limitations"),
        ("7. nmi_analogies", "10,750", "18.9 MB", "#34d399", "Domain-stripped ABTT isotropic cards"),
    ]
    s += """
  <rect x="28" y="102" width="586" height="484" rx="14" fill="url(#purpleCard)" stroke="#6d28d9" stroke-width="1.5"/>
  <text x="48" y="130" fill="#e9d5ff" font-size="15" font-weight="700">7 Persistent Mmap Vector Slabs (439,667 Vectors)</text>
  <text x="48" y="149" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">vectors_&lt;space&gt;.f16 + meta_&lt;space&gt;.sqlite (622.5 MB total)</text>
"""
    for idx, (name, cnt, mb, col, desc) in enumerate(spaces):
        y = 166 + idx * 58
        s += f"""
  <rect x="46" y="{y}" width="550" height="48" rx="8" fill="#100b1e" stroke="{col}" stroke-width="1.1"/>
  <rect x="46" y="{y}" width="6" height="48" rx="3" fill="{col}"/>
  <text x="64" y="{y + 20}" fill="#f8fafc" font-size="12.5" font-weight="700" font-family="JetBrains Mono, monospace">{name}</text>
  <text x="64" y="{y + 38}" fill="#94a3b8" font-size="11">{desc}</text>
  <text x="492" y="{y + 21}" text-anchor="end" fill="{col}" font-size="12.5" font-weight="700" font-family="JetBrains Mono, monospace">{cnt}</text>
  <text x="582" y="{y + 21}" text-anchor="end" fill="#cbd5e1" font-size="11.5" font-family="JetBrains Mono, monospace">{mb}</text>
"""

    # Right: ABTT Geometry + AUROC Lift Bars
    s += """
  <rect x="640" y="102" width="532" height="224" rx="14" fill="url(#purpleCard)" stroke="#00e5ff" stroke-width="1.5"/>
  <text x="660" y="130" fill="#00e5ff" font-size="15" font-weight="700">ABTT Isotropic Cone Debiasing on Grayskull</text>
  <text x="660" y="150" fill="#cbd5e1" font-size="12">Raw Transformer embeddings cluster in a narrow anisotropic cone:</text>
  <rect x="660" y="164" width="234" height="142" rx="10" fill="#110b20" stroke="#fb7185"/>
  <text x="674" y="186" fill="#fb7185" font-size="12" font-weight="700">Before ABTT (Raw Cone)</text>
  <path d="M 702 288 L 764 202 L 804 220 Z" fill="#fb7185" opacity="0.22" stroke="#fb7185" stroke-width="1.5"/>
  <circle cx="768" cy="214" r="4" fill="#34d399"/><circle cx="776" cy="224" r="4" fill="#fb7185"/>
  <circle cx="786" cy="218" r="4" fill="#34d399"/><circle cx="760" cy="226" r="4" fill="#fb7185"/>
  <text x="674" y="274" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">Pos=0.796 vs Neg=0.713</text>
  <text x="674" y="294" fill="#fb7185" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">Sep = +0.083 (cramped)</text>

  <line x1="898" y1="236" x2="922" y2="236" stroke="#34d399" stroke-width="2.4" marker-end="url(#arrowEmerald)"/>

  <rect x="926" y="164" width="228" height="142" rx="10" fill="#110b20" stroke="#34d399"/>
  <text x="940" y="186" fill="#34d399" font-size="12" font-weight="700">After ABTT (k=2, a=0.70)</text>
  <circle cx="1040" cy="224" r="26" fill="none" stroke="#34d399" stroke-width="1.2" stroke-dasharray="4 3"/>
  <circle cx="1020" cy="211" r="4" fill="#34d399"/><circle cx="1032" cy="207" r="4" fill="#34d399"/>
  <circle cx="1060" cy="235" r="4" fill="#fb7185"/><circle cx="1050" cy="244" r="4" fill="#fb7185"/>
  <text x="940" y="274" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">P_nmi = I - 0.70 Q Q^T</text>
  <text x="940" y="294" fill="#34d399" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">Sep = +0.315 (3.7x lift!)</text>

  <!-- Phase VI AUROC Benchmark Bars -->
  <rect x="640" y="344" width="532" height="242" rx="14" fill="url(#purpleCard)" stroke="#34d399" stroke-width="1.5"/>
  <text x="660" y="372" fill="#34d399" font-size="15" font-weight="700">Phase VI Discovery Benchmark (46 Ground-Truth Pairs)</text>
  <text x="660" y="391" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">Distinct-pair cross-domain analogy AUROC</text>
"""
    bars = [
        ("Lexical / BM25 Baseline", 0.4693, "#64748b"),
        ("Naive Centroid Subtract", 0.5833, "#f97316"),
        ("Raw BGE-small Embeddings", 0.7600, "#38bdf8"),
        ("All-MiniLM-L6-v2 + ABTT", 0.8533, "#a855f7"),
        ("BGE-small + ABTT (Prod)", 0.9147, "#34d399"),
    ]
    for idx, (lbl, val, col) in enumerate(bars):
        y = 408 + idx * 33
        bw = int(val * 265)
        s += f"""
  <text x="660" y="{y + 16}" fill="#e2e8f0" font-size="11.5">{lbl}</text>
  <rect x="854" y="{y + 3}" width="265" height="17" rx="4" fill="#0f0a1d"/>
  <rect x="854" y="{y + 3}" width="{bw}" height="17" rx="4" fill="{col}"/>
  <text x="1156" y="{y + 16}" text-anchor="end" fill="{col}" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">{val:.4f}</text>
"""
    s += footer_bar("Full 7-space build: 190.46 s · 4.81 Wh ($0.00058) on spinoza Dual Grayskull · 0% VRAM touch on worlock GPUs", w, h)
    return s


def build_04_polyglot_migration() -> str:
    w, h = 1200, 640
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "Polyglot Migration Architecture: Python -> Rust SIMD -> C++20 -> Grayskull Kernels",
        "Measured 30.1x Top-K search speedup & zero-copy FFI bridging PGIS Python orchestration to native metal",
        "NATIVE MIGRATION",
        w,
    )
    cols = [
        (
            28, "#fbbf24", "Layer 1 · Python Orchestration", "scripts/pgis_nmi/*.py",
            [
                ("PGIS MCP & FastAPI Routes", "25 MCP tools + REST SSE/JSON"),
                ("native_bridge.py (ctypes)", "Auto-loads libpapergraph_nmi.so"),
                ("Legacy NumPy Top-K Baseline", "72.16 ms / 100K x 384 (153 MB temp)"),
                ("Transparent Fallback", "Zero-breakage drop-in compatibility"),
            ],
        ),
        (
            322, "#fb7185", "Layer 2 · Rust Core & CLI", "rust/crates/papergraph-nmi-core",
            [
                ("f16_simd.rs (AVX2+F16C+FMA)", "2.24 ms / 100K x 384 (34.3 GB/s)"),
                ("store.rs (Atomic f16 Slabs)", "4 GiB cap, non-symlink, NaN-safe"),
                ("abtt.rs & fusion.rs", "MT ABTT, RRF, cross-domain, AUROC"),
                ("pgnmi CLI + C-ABI (.so)", "492 KB bin, 387 KB lib, 0 deps"),
            ],
        ),
        (
            616, "#38bdf8", "Layer 3 · C++20 Engine", "include/*.hpp + src/*.cpp",
            [
                ("gs_bert_encoder.hpp", "Dual-card tt-metal v0.55.0 BERT"),
                ("gs_abtt_simd.hpp", "2.49 ms AVX2/F16C + ABTT + RRF"),
                ("gs_custom_kernels.hpp", "tt-metal Program / CB / CoreRange"),
                ("gs_nmi_coprocessor.cpp", "Bearer HTTP daemon :8889 (live)"),
            ],
        ),
        (
            910, "#a855f7", "Layer 4 · Tensix Kernels", "kernels/{dataflow,compute}/*.cpp",
            [
                ("reader_abtt_l2norm.cpp", "NCRISC NoC0 async tile streaming"),
                ("abtt_fused_l2norm_compute", "TRISC sub + matmul + SFPU rsqrt"),
                ("writer_abtt_l2norm.cpp", "BRISC CB16 -> DRAM unit vectors"),
                ("cosine_topk_score_compute", "TRISC Q@K^T + SFPU ReLU clamp"),
            ],
        ),
    ]
    for x, col, title, sub, items in cols:
        s += f"""
  <rect x="{x}" y="102" width="262" height="352" rx="14" fill="url(#purpleCard)" stroke="{col}" stroke-width="1.6"/>
  <text x="{x + 16}" y="129" fill="{col}" font-size="13.5" font-weight="700">{title}</text>
  <text x="{x + 16}" y="148" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">{sub}</text>
"""
        for idx, (k, v) in enumerate(items):
            y = 166 + idx * 68
            s += f"""
  <rect x="{x + 14}" y="{y}" width="234" height="56" rx="8" fill="#100b1e" stroke="#2f2050"/>
  <text x="{x + 24}" y="{y + 21}" fill="#f8fafc" font-size="11.5" font-weight="700">{k}</text>
  <text x="{x + 24}" y="{y + 40}" fill="#cbd5e1" font-size="10.2" font-family="JetBrains Mono, monospace">{v}</text>
"""
    # Arrows between columns
    for ax in (290, 584, 878):
        s += f'  <line x1="{ax + 2}" y1="278" x2="{ax + 28}" y2="278" stroke="#00e5ff" stroke-width="2.4" marker-end="url(#arrowCyan)"/>\n'

    # Bottom Measured Speedup Comparison Strip
    s += """
  <rect x="28" y="476" width="1144" height="108" rx="14" fill="#120c24" stroke="#34d399" stroke-width="1.5"/>
  <text x="48" y="502" fill="#34d399" font-size="14" font-weight="700">Measured Host Top-K Exact Cosine Search (100,000 x 384 Float16 Slab · spinoza Ryzen 7 7700)</text>

  <text x="48" y="530" fill="#fbbf24" font-size="11.5" font-family="JetBrains Mono, monospace">Python NumPy Baseline</text>
  <rect x="268" y="518" width="660" height="16" rx="4" fill="#fbbf24" opacity="0.82"/>
  <text x="942" y="530" fill="#fbbf24" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">72.16 ms (1.0x)</text>

  <text x="48" y="553" fill="#38bdf8" font-size="11.5" font-family="JetBrains Mono, monospace">C++20 AVX2/F16C (1T)</text>
  <rect x="268" y="541" width="24" height="16" rx="4" fill="#38bdf8"/>
  <text x="304" y="553" fill="#38bdf8" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">2.49 ms · 30.9 GB/s (29.0x faster)</text>

  <text x="48" y="575" fill="#34d399" font-size="11.5" font-family="JetBrains Mono, monospace">Rust AVX2/F16C (8T)</text>
  <rect x="268" y="563" width="21" height="16" rx="4" fill="#34d399"/>
  <text x="304" y="575" fill="#34d399" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">2.24 ms · 34.3 GB/s (32.2x faster · 30.1x via Python ctypes FFI!)</text>
"""
    s += footer_bar("Zero-dependency Rust workspace (5/5 tests, 0 clippy warnings) + C++20 ASan/UBSan + tt-metal v0.55.0 verified", w, h)
    return s


def build_05_hybrid_mcp_workflow() -> str:
    w, h = 1200, 640
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "End-to-End Hybrid Neural-Symbolic PGIS MCP Workflow (25 Live Tools)",
        "Cross-host architecture separating Grayskull neural compute (spinoza) from Neo4j + Rust mmap slabs (worlock)",
        "MCP WORKFLOW",
        w,
    )
    s += """
  <!-- Client / Agents -->
  <rect x="28" y="106" width="220" height="466" rx="14" fill="url(#purpleCard)" stroke="#c084fc" stroke-width="1.5"/>
  <text x="46" y="134" fill="#e9d5ff" font-size="14.5" font-weight="700">AI Clients &amp; TUI</text>
  <text x="46" y="153" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">JSON-RPC 2.0 / REST</text>

  <rect x="44" y="176" width="188" height="74" rx="9" fill="#100b1e" stroke="#8b5cf6"/>
  <text x="58" y="200" fill="#f8fafc" font-size="12" font-weight="700">MCP Discovery Agents</text>
  <text x="58" y="220" fill="#cbd5e1" font-size="10.8">Claude / Antigravity /</text>
  <text x="58" y="236" fill="#cbd5e1" font-size="10.8">Autonomous Research</text>

  <rect x="44" y="270" width="188" height="84" rx="9" fill="#100b1e" stroke="#00e5ff"/>
  <text x="58" y="294" fill="#00e5ff" font-size="12" font-weight="700">paper-wizard (Rust TUI)</text>
  <text x="58" y="314" fill="#cbd5e1" font-size="10.8">Ratatui Neural NMI Tab</text>
  <text x="58" y="332" fill="#94a3b8" font-size="10.2" font-family="JetBrains Mono, monospace">neural_nmi.rs + hwmon</text>

  <rect x="44" y="374" width="188" height="84" rx="9" fill="#100b1e" stroke="#34d399"/>
  <text x="58" y="398" fill="#34d399" font-size="12" font-weight="700">pgnmi Rust CLI</text>
  <text x="58" y="418" fill="#cbd5e1" font-size="10.8">Watchdog, health, SIMD</text>
  <text x="58" y="436" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">systemd delta sync timer</text>

  <rect x="44" y="478" width="188" height="74" rx="9" fill="#17102a" stroke="#fbbf24"/>
  <text x="58" y="502" fill="#fbbf24" font-size="11.5" font-weight="700">Security Controls</text>
  <text x="58" y="522" fill="#cbd5e1" font-size="10.5">Bearer auth · Fail-closed TLS</text>
  <text x="58" y="538" fill="#cbd5e1" font-size="10.5">PGIS_READONLY write gate</text>

  <!-- worlock Host -->
  <rect x="292" y="106" width="490" height="466" rx="14" fill="url(#purpleCard)" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="312" y="134" fill="#38bdf8" font-size="15" font-weight="700">worlock (192.168.1.85) · PGIS MCP Server :8787</text>
  <text x="312" y="153" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">pgis.service (501 MiB RSS · 69/69 pytest · RTX GPUs 100% free)</text>

  <rect x="312" y="174" width="218" height="122" rx="10" fill="#100b1e" stroke="#00e5ff"/>
  <text x="326" y="198" fill="#00e5ff" font-size="12.5" font-weight="700">7 Neural MCP Tools</text>
  <text x="326" y="218" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">neural_search</text>
  <text x="326" y="234" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">mechanism_similarity</text>
  <text x="326" y="250" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">cross_domain_search</text>
  <text x="326" y="266" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">counterevidence_search</text>
  <text x="326" y="282" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">composition_candidates +2</text>

  <rect x="546" y="174" width="218" height="122" rx="10" fill="#100b1e" stroke="#a855f7"/>
  <text x="560" y="198" fill="#c084fc" font-size="12.5" font-weight="700">18 Symbolic MCP Tools</text>
  <text x="560" y="218" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">search_papers / concepts</text>
  <text x="560" y="234" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">find_equivalences</text>
  <text x="560" y="250" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">find_compositions</text>
  <text x="560" y="266" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">evaluate_mechanism_pair</text>
  <text x="560" y="282" fill="#e2e8f0" font-size="10.6" font-family="JetBrains Mono, monospace">get_provenance +13</text>

  <rect x="312" y="314" width="452" height="74" rx="10" fill="#17102a" stroke="#34d399"/>
  <text x="328" y="338" fill="#34d399" font-size="13" font-weight="700">Hybrid Fusion Engine (Rust AVX2/F16C + RRF + Epistemic Filter)</text>
  <text x="328" y="358" fill="#cbd5e1" font-size="11">Combines 60% ABTT NMI + 40% Mechanism + Invariant Jaccard + Neo4j</text>
  <text x="328" y="376" fill="#94a3b8" font-size="10.2" font-family="JetBrains Mono, monospace">2.24 ms Top-K (100K f16) · strict target-discipline diversity</text>

  <rect x="312" y="406" width="218" height="146" rx="10" fill="#100b1e" stroke="#fb7185"/>
  <text x="326" y="430" fill="#fb7185" font-size="12.5" font-weight="700">NVMe Float16 Slabs</text>
  <text x="326" y="452" fill="#f8fafc" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">439,667 vectors</text>
  <text x="326" y="472" fill="#cbd5e1" font-size="11">7 primary + 2 aux slabs</text>
  <text x="326" y="490" fill="#cbd5e1" font-size="11">622.5 MB mmap f16</text>
  <text x="326" y="508" fill="#cbd5e1" font-size="11">SQLite RO metadata</text>
  <text x="326" y="528" fill="#34d399" font-size="10.5" font-family="JetBrains Mono, monospace">Atomic tmp+fsync+rename</text>

  <rect x="546" y="406" width="218" height="146" rx="10" fill="#100b1e" stroke="#fbbf24"/>
  <text x="560" y="430" fill="#fbbf24" font-size="12.5" font-weight="700">Neo4j + SQLite Corpus</text>
  <text x="560" y="452" fill="#f8fafc" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace">49,150 papers</text>
  <text x="560" y="472" fill="#cbd5e1" font-size="11">681,541 graph nodes</text>
  <text x="560" y="490" fill="#cbd5e1" font-size="11">13.19M relationships</text>
  <text x="560" y="508" fill="#cbd5e1" font-size="11">1,512 FormalMechanisms</text>
  <text x="560" y="528" fill="#fbbf24" font-size="10.5" font-family="JetBrains Mono, monospace">COMPOSES_WITH / LIMITS</text>

  <!-- spinoza Host -->
  <rect x="836" y="106" width="336" height="466" rx="14" fill="url(#purpleCard)" stroke="#a855f7" stroke-width="1.8"/>
  <text x="856" y="134" fill="#c084fc" font-size="15" font-weight="700">spinoza (192.168.1.204)</text>
  <text x="856" y="153" fill="#94a3b8" font-size="11" font-family="JetBrains Mono, monospace">Dual Grayskull Coprocessor :8889</text>

  <rect x="854" y="176" width="300" height="114" rx="10" fill="#100b1e" stroke="#00e5ff"/>
  <text x="868" y="200" fill="#00e5ff" font-size="12.5" font-weight="700">POST /embed (3.9 ms LAN p50)</text>
  <text x="868" y="220" fill="#e2e8f0" font-size="11">bge-small-en-v1.5 (bfp8_hifi2)</text>
  <text x="868" y="240" fill="#34d399" font-size="11.5" font-weight="700" font-family="JetBrains Mono, monospace">2,750 - 2,814 pass/s bulk</text>
  <text x="868" y="260" fill="#cbd5e1" font-size="10.8" font-family="JetBrains Mono, monospace">e150 (108c) + e75 (88c)</text>
  <text x="868" y="278" fill="#94a3b8" font-size="10.5">Binary f16_b64 / f32_b64 wire</text>

  <rect x="854" y="308" width="300" height="114" rx="10" fill="#100b1e" stroke="#34d399"/>
  <text x="868" y="332" fill="#34d399" font-size="12.5" font-weight="700">POST /project &amp; /similarity</text>
  <text x="868" y="352" fill="#e2e8f0" font-size="11">On-chip ABTT X @ P_nmi (2.81 ms)</text>
  <text x="868" y="372" fill="#e2e8f0" font-size="11">All-pairs Q @ K^T analogy mining</text>
  <text x="868" y="392" fill="#cbd5e1" font-size="10.8" font-family="JetBrains Mono, monospace">Custom TRISC + SFPU kernels</text>
  <text x="868" y="410" fill="#94a3b8" font-size="10.5">Zero GPU contention on worlock</text>

  <rect x="854" y="440" width="300" height="112" rx="10" fill="#100b1e" stroke="#fbbf24"/>
  <text x="868" y="464" fill="#fbbf24" font-size="12.5" font-weight="700">GET /health &amp; /telemetry</text>
  <text x="868" y="484" fill="#cbd5e1" font-size="11">Live hwmon temps, power (W),</text>
  <text x="868" y="502" fill="#cbd5e1" font-size="11">AICLK, PCIe AER error counters</text>
  <text x="868" y="524" fill="#34d399" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">Verified AER = 0 across all runs</text>
  <text x="868" y="542" fill="#94a3b8" font-size="10.5">Backoff circuit breaker in client</text>

  <!-- Network Arrows -->
  <line x1="248" y1="240" x2="288" y2="240" stroke="#c084fc" stroke-width="2.4" marker-end="url(#arrowPurple)"/>
  <line x1="288" y1="350" x2="252" y2="350" stroke="#00e5ff" stroke-width="2.4" marker-end="url(#arrowCyan)"/>
  <line x1="782" y1="240" x2="832" y2="240" stroke="#00e5ff" stroke-width="2.4" marker-end="url(#arrowCyan)"/>
  <line x1="832" y1="350" x2="786" y2="350" stroke="#34d399" stroke-width="2.4" marker-end="url(#arrowEmerald)"/>
  <text x="809" y="216" text-anchor="middle" fill="#00e5ff" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">0.2 ms</text>
  <text x="809" y="229" text-anchor="middle" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace">LAN</text>
"""
    s += footer_bar("Production deployment: worlock pgis.service (25 MCP tools) <-> spinoza papergraph-nmi-coprocessor.service", w, h)
    return s


def build_06_pareto_ablation() -> str:
    w, h = 1200, 640
    s = SVG_HEAD.format(w=w, h=h, w_in=w - 3, h_in=h - 3)
    s += header_bar(
        "Grayskull Encoder Pareto Frontier & Precision Ablation (4 Models + Hardware TCO)",
        "Why bge-small-en-v1.5 @ bfp8_hifi2 dominates accuracy/energy, and how bf16_hifi2 rescues bge-base's cone",
        "PARETO & ABLATION",
        w,
    )
    # Left chart: Throughput vs ABTT AUROC scatter plot
    s += """
  <rect x="28" y="102" width="568" height="482" rx="14" fill="url(#purpleCard)" stroke="#a855f7" stroke-width="1.5"/>
  <text x="48" y="130" fill="#e9d5ff" font-size="15" font-weight="700">Accuracy vs. Throughput Pareto Frontier (Dual Grayskull)</text>
  <text x="48" y="149" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">46 Ground-Truth PGIS Discovery Pairs · seq_len=128 · 0 AER</text>

  <!-- Plot axes -->
  <line x1="94" y1="518" x2="564" y2="518" stroke="#475569" stroke-width="1.5"/>
  <line x1="94" y1="184" x2="94" y2="518" stroke="#475569" stroke-width="1.5"/>
"""
    # Horizontal gridlines AUROC 0.60 .. 0.95
    for val in [0.60, 0.70, 0.80, 0.90, 0.95]:
        y = 518 - int((val - 0.58) / (0.96 - 0.58) * 326)
        s += f'  <line x1="94" y1="{y}" x2="564" y2="{y}" stroke="#261b42" stroke-width="1"/>\n'
        s += f'  <text x="86" y="{y + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">{val:.2f}</text>\n'
    # Vertical gridlines 1000 .. 4000 pass/s
    for tput in [1000, 2000, 3000, 4000]:
        x = 94 + int((tput - 600) / (4100 - 600) * 462)
        s += f'  <line x1="{x}" y1="184" x2="{x}" y2="518" stroke="#261b42" stroke-width="1"/>\n'
        s += f'  <text x="{x}" y="538" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">{tput}</text>\n'

    s += """
  <text x="330" y="564" text-anchor="middle" fill="#cbd5e1" font-size="11.5">Dual Grayskull Throughput (passages / sec)</text>
  <text x="44" y="352" text-anchor="middle" fill="#cbd5e1" font-size="11.5" transform="rotate(-90 44 352)">ABTT Distinct-Pair AUROC</text>
"""
    # Plot points
    pts = [
        ("bge-small (bfp8_hifi2) ★", 2631.5, 0.9147, "#34d399", 10, -14, -18),
        ("all-MiniLM-L6-v2 (bfp8)", 3720.1, 0.8533, "#00e5ff", 9, -74, 30),
        ("e5-small-v2 (bfp8)", 2558.1, 0.8427, "#c084fc", 8, -96, 22),
        ("bge-base (bf16_hifi2)", 1055.4, 0.7765, "#38bdf8", 8, 12, -10),
        ("bge-base (bfp8_hifi2)", 1153.0, 0.6511, "#fb7185", 8, 12, 4),
    ]
    # Pareto curve between bge-small and all-MiniLM
    x_bge = 94 + int((2631.5 - 600) / 3500 * 462)
    y_bge = 518 - int((0.9147 - 0.58) / 0.38 * 326)
    x_min = 94 + int((3720.1 - 600) / 3500 * 462)
    y_min = 518 - int((0.8533 - 0.58) / 0.38 * 326)
    x_bb_bf8 = 94 + int((1153.0 - 600) / 3500 * 462)
    y_bb_bf8 = 518 - int((0.6511 - 0.58) / 0.38 * 326)
    x_bb_bf16 = 94 + int((1055.4 - 600) / 3500 * 462)
    y_bb_bf16 = 518 - int((0.7765 - 0.58) / 0.38 * 326)
    s += f'  <line x1="{x_bge}" y1="{y_bge}" x2="{x_min}" y2="{y_min}" stroke="#34d399" stroke-width="2" stroke-dasharray="6 4"/>\n'
    s += f'  <line x1="{x_bb_bf8}" y1="{y_bb_bf8 - 10}" x2="{x_bb_bf16}" y2="{y_bb_bf16 + 10}" stroke="#fbbf24" stroke-width="2" marker-end="url(#arrowAmber)"/>\n'
    s += f'  <text x="{x_bb_bf8 + 14}" y="{(y_bb_bf8 + y_bb_bf16)//2 + 4}" fill="#fbbf24" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">+12.5 pts (BF16 rescue)</text>\n'

    for lbl, tput, auroc, col, rad, dx, dy in pts:
        px = 94 + int((tput - 600) / 3500 * 462)
        py = 518 - int((auroc - 0.58) / 0.38 * 326)
        s += f'  <circle cx="{px}" cy="{py}" r="{rad}" fill="{col}" stroke="#0b0914" stroke-width="2"/>\n'
        s += f'  <text x="{px + dx}" y="{py + dy}" fill="{col}" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">{lbl}</text>\n'

    # Right: Energy & Hardware Comparison Table + Key Takeaway Cards
    s += """
  <rect x="622" y="102" width="550" height="264" rx="14" fill="url(#purpleCard)" stroke="#00e5ff" stroke-width="1.5"/>
  <text x="642" y="130" fill="#00e5ff" font-size="15" font-weight="700">Cross-Hardware Energy Efficiency (bge-small / MiniLM)</text>
  <text x="642" y="149" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">Energy per 1,000 embeddings (lower is better)</text>
"""
    hw_bars = [
        ("Dual Grayskull (MiniLM)", 23.1, "#34d399", "4,130 pass/s · 23.1 mJ/emb"),
        ("Dual Grayskull (BGE-s)", 38.8, "#00e5ff", "2,814 pass/s · 38.8 mJ/emb"),
        ("NVIDIA RTX 3080 (FP16)", 88.7, "#c084fc", "2,784 pass/s · 88.7 mJ/emb (2.28x)"),
        ("Ryzen 9 5950X CPU (16c)", 215.0, "#fb7185", "42 pass/s · 67x slower"),
    ]
    for idx, (lbl, mj, col, note) in enumerate(hw_bars):
        y = 168 + idx * 45
        bw = max(24, int((mj / 220.0) * 280))
        s += f"""
  <text x="642" y="{y + 14}" fill="#f8fafc" font-size="11.5" font-weight="600">{lbl}</text>
  <rect x="642" y="{y + 20}" width="280" height="14" rx="4" fill="#0f0a1d"/>
  <rect x="642" y="{y + 20}" width="{bw}" height="14" rx="4" fill="{col}"/>
  <text x="936" y="{y + 32}" fill="{col}" font-size="10.8" font-weight="700" font-family="JetBrains Mono, monospace">{note}</text>
"""

    s += """
  <rect x="622" y="384" width="550" height="200" rx="14" fill="url(#purpleCard)" stroke="#34d399" stroke-width="1.5"/>
  <text x="642" y="412" fill="#34d399" font-size="15" font-weight="700">Precision &amp; Late-Fusion Ablation Findings</text>
  <rect x="640" y="428" width="514" height="44" rx="8" fill="#100b1e" stroke="#34d399"/>
  <text x="654" y="447" fill="#34d399" font-size="11.5" font-weight="700">1. Production Winner: bge-small-en-v1.5 @ bfp8_hifi2</text>
  <text x="654" y="464" fill="#cbd5e1" font-size="10.8">0.9147 AUROC, +0.3145 sep, 322 MB f16 slab, 167 s full 440K reindex.</text>

  <rect x="640" y="480" width="514" height="44" rx="8" fill="#100b1e" stroke="#fbbf24"/>
  <text x="654" y="499" fill="#fbbf24" font-size="11.5" font-weight="700">2. Root Cause Proven: BFP8 FFN Collapses bge-base Cone</text>
  <text x="654" y="516" fill="#cbd5e1" font-size="10.8">Switching FFN to bf16_hifi2 restores sep 13x (+0.025 -> +0.327, 0.7765 AUROC).</text>

  <rect x="640" y="532" width="514" height="40" rx="8" fill="#100b1e" stroke="#a855f7"/>
  <text x="654" y="550" fill="#c084fc" font-size="11.5" font-weight="700">3. Late Fusion (0.70 BGE + 0.30 MiniLM) = 0.9013 AUROC</text>
  <text x="654" y="565" fill="#cbd5e1" font-size="10.5">Single-model bge-small-en-v1.5 still leads at half the compute &amp; memory.</text>
"""
    s += footer_bar("Source benchmarks: benchmarks/model_pareto_grayskull.json & benchmarks/precision_ensemble_ablation.json", w, h)
    return s


def main() -> None:
    files = {
        "01_dual_grayskull_silicon_pipeline.svg": build_01_silicon_pipeline(),
        "02_custom_tensix_abtt_l2norm_kernel.svg": build_02_custom_tensix_kernel(),
        "03_seven_space_nmi_geometry.svg": build_03_seven_space_nmi(),
        "04_polyglot_rust_cpp_migration.svg": build_04_polyglot_migration(),
        "05_hybrid_mcp_retrieval_pipeline.svg": build_05_hybrid_mcp_workflow(),
        "06_encoder_pareto_precision_ablation.svg": build_06_pareto_ablation(),
    }
    for name, svg in files.items():
        p = OUT_DIR / name
        p.write_text(svg, encoding="utf-8")
        print(f"Wrote {p} ({len(svg)} B)")


if __name__ == "__main__":
    main()
