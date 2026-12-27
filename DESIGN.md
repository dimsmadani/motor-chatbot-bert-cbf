# DESIGN.md: MotoRec

## Design Read
Reading this as: dual-surface software product (public showcase `/` + interactive workbench `/app`) for Indonesian motorcycle buyers and Informatics thesis reviewers, in a technical automotive spec-sheet visual language, dial **ENERGY 2 / RHYTHM 2 / MOTION 1**.

## Identity & Character
- **Product:** MotoRec, asisten pencarian, spesifikasi, dan perbandingan sepeda motor Indonesia berbasis IndoBERT (`indobenchmark/indobert-base-p1`) dan Hybrid Content-Based Filtering.
- **Character:** Presisi, tenang, informatif seperti lembar spesifikasi pabrikan motor dan instrumen uji laboratorium.
- **Identity Motif:** Angka *tabular monospace* dengan satuan terukur (`cc`, `km/L`, `L`, `ms`, `%`), indikator status model hidup, dan transparansi 3-sumbu skor (`BERT sem`, `CBF fitur`, `Constraint`).

## Palette (R-25 WCAG AA Verified, R-29 Capped)
- **Public Showcase (`/`):**
  - Core neutrals: `#FFFFFF` (ground), `#F3F3F3` (surface), `#232323` (primary ink, 15.72:1 on white), `#686868` (muted, 5.57:1 on white / 5.02:1 on surface).
  - Accent: `#A1FFCB` (mint highlight dengan `#232323` ink, 13.23:1).
- **Interactive Workbench (`/app`):**
  - Core neutrals: `#FAFAFA` (page), `#FFFFFF` (card), `#F4F4F5` (sidebar/raised), `#171717` (primary ink, 17.18:1), `#525252` (secondary, 7.81:1), `#666666` (muted, > 5.0:1 on `#F4F4F5` & `#FFFFFF`).
  - Single accent: `#C8231C` (automotive vermilion, 5.66:1 on white).
  - Semantic positive: `#15803D` (> 5.0:1 on white).

## Typography (R-06)
- Public Showcase (`/`): **Host Grotesk** (display & UI) + **JetBrains Mono** (skor, harga OTR, latensi, metrik).
- Interactive Workbench (`/app`): **IBM Plex Sans** (antarmuka teknis yang netral) + **IBM Plex Mono** (angka tabular spesifikasi dan probabilitas NLU).

## Written Reasons for Major Visual Decisions (R-31)
- **Color:** Netral grafit + 1 aksen per permukaan memastikan angka harga, skor kemiripan, dan grafik benchmark mendominasi fokus tanpa distraksi warna pelangi.
- **Layout:** Halaman `/` memakai komposisi bertingkat (triptych hero, live app-frame, dark-band diagram arsitektur, grafik benchmark, FAQ) sesuai RHYTHM 2; `/app` memakai app-shell 3 kolom (sidebar navigasi, area chat utama, inspector pipeline) agar inspeksi NLU terlihat paralel saat chatting.
- **Typography:** Pasangan sans teknis + mono tabular dipilih agar harga Rupiah, CC, km/L, dan persentase sejajar lurus saat dibandingkan antar motor.
- **Spacing & Radius:** Grid 4px dengan radius bersarang (`16px` panel, `12px` kartu, `8px` kontrol, `6px` tag) membedakan secara jelas antara kontainer, kartu data, dan kontrol aksi.
- **Motion:** Dial MOTION 1: hanya transisi hover/press cepat dan satu animasi masuk ringan yang berhenti total di bawah `prefers-reduced-motion: reduce`.
