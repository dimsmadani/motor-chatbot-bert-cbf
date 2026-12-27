"""
Skrip perekam video demo penggunaan MotoRec (IndoBERT + Content-Based Filtering)
untuk presentasi ke klien / dosen pembimbing.
Menghasilkan file MP4 (H.264, 1280x720) yang kompatibel di WhatsApp, desktop, dan ponsel.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_MP4 = BASE_DIR / "demo_motorec.mp4"
TMP_DIR = BASE_DIR / "cache" / "demo_rec"
URL_HOME = "http://127.0.0.1:8000/"
URL_APP = "http://127.0.0.1:8000/app"

OVERLAY_HELPER_JS = """
() => {
  if (!document.getElementById('demo-caption-bar')) {
    const bar = document.createElement('div');
    bar.id = 'demo-caption-bar';
    Object.assign(bar.style, {
      position: 'fixed',
      left: '50%',
      top: '10px',
      transform: 'translateX(-50%)',
      zIndex: '999999',
      background: 'rgba(15, 23, 42, 0.92)',
      color: '#ffffff',
      padding: '8px 16px',
      borderRadius: '8px',
      fontFamily: 'system-ui, -apple-system, Segoe UI, sans-serif',
      fontSize: '13.5px',
      fontWeight: '500',
      lineHeight: '1.35',
      maxWidth: '88%',
      whiteSpace: 'nowrap',
      textAlign: 'center',
      boxShadow: '0 6px 20px rgba(0,0,0,0.22)',
      border: '1px solid rgba(255,255,255,0.14)',
      pointerEvents: 'none',
      transition: 'opacity 220ms ease'
    });
    document.body.appendChild(bar);
  }
  if (!document.getElementById('demo-cursor-dot')) {
    const dot = document.createElement('div');
    dot.id = 'demo-cursor-dot';
    Object.assign(dot.style, {
      position: 'fixed',
      left: '-40px',
      top: '-40px',
      width: '20px',
      height: '20px',
      borderRadius: '50%',
      background: 'rgba(200, 35, 28, 0.35)',
      border: '2px solid #c8231c',
      transform: 'translate(-50%, -50%)',
      zIndex: '999998',
      pointerEvents: 'none',
      transition: 'left 320ms cubic-bezier(0.22,1,0.36,1), top 320ms cubic-bezier(0.22,1,0.36,1), transform 140ms ease'
    });
    document.body.appendChild(dot);
  }
}
"""


def set_caption(page: Page, step_label: str, text: str) -> None:
    page.evaluate(OVERLAY_HELPER_JS)
    page.evaluate(
        """([step, txt]) => {
          const bar = document.getElementById('demo-caption-bar');
          if (!bar) return;
          bar.innerHTML = `<span style="color:#a1ffcb;font-weight:600;margin-right:8px;">${step}</span>${txt}`;
        }""",
        [step_label, text],
    )


def move_and_click(page: Page, selector: str, pause_before: float = 0.5, pause_after: float = 0.6) -> None:
    page.evaluate(OVERLAY_HELPER_JS)
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        cx = box["x"] + box["width"] / 2
        cy = box["y"] + box["height"] / 2
        page.evaluate(
            """([x, y]) => {
              const dot = document.getElementById('demo-cursor-dot');
              if (dot) { dot.style.left = x + 'px'; dot.style.top = y + 'px'; }
            }""",
            [cx, cy],
        )
        time.sleep(pause_before)
        page.evaluate(
            """() => {
              const dot = document.getElementById('demo-cursor-dot');
              if (dot) { dot.style.transform = 'translate(-50%, -50%) scale(0.72)'; }
            }"""
        )
        time.sleep(0.14)
        loc.click()
        page.evaluate(
            """() => {
              const dot = document.getElementById('demo-cursor-dot');
              if (dot) { dot.style.transform = 'translate(-50%, -50%) scale(1)'; }
            }"""
        )
    else:
        loc.click()
    time.sleep(pause_after)


def smooth_scroll_to(page: Page, selector: str, wait_sec: float = 1.2) -> None:
    page.evaluate(
        """(sel) => {
          const el = document.querySelector(sel);
          if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }""",
        selector,
    )
    time.sleep(wait_sec)


def main() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(TMP_DIR),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()

        # Scene 1: Halaman Beranda Produk (/)
        page.goto(URL_HOME, wait_until="networkidle")
        time.sleep(0.8)
        set_caption(page, "01 / Beranda", "Halaman utama MotoRec: chatbot pencarian motor berbasis IndoBERT & Content-Based Filtering")
        time.sleep(3.8)

        # Scene 2: Live Demo di Beranda (/#demo)
        smooth_scroll_to(page, "#demo", 1.1)
        set_caption(page, "02 / Demo Live", "Pengguna bisa langsung mencoba rekomendasi berbasis bahasa alami di beranda")
        time.sleep(1.2)
        move_and_click(page, "button.quick-link:has-text('Matic irit di bawah 20 jt')", 0.5, 1.8)
        set_caption(page, "02 / Demo Live", "IndoBERT mendeteksi intent cari_preferensi (86%) dan menampilkan Top-3 motor di bawah Rp 20 juta")
        time.sleep(2.4)
        move_and_click(page, "#demoTfidfBtn", 0.4, 0.9)
        set_caption(page, "02 / Demo Live", "Tersedia pembanding Baseline TF-IDF dan metode utama Hybrid BERT + CBF")
        move_and_click(page, "#demoBertBtn", 0.5, 0.8)

        # Scene 3: Arsitektur & Grafik Evaluasi di Beranda
        smooth_scroll_to(page, "#arsitektur", 1.2)
        set_caption(page, "03 / Arsitektur", "Alur sistem: teks masuk ke IndoBERT (768-dim), ekstraksi slot budget/CC, lalu Cosine CBF")
        time.sleep(3.2)

        smooth_scroll_to(page, "#evaluasi", 1.2)
        set_caption(page, "04 / Benchmark", "Hasil uji 16 skenario: MAP@5 naik dari 65.1% (TF-IDF) menjadi 91.2% (Hybrid BERT + CBF)")
        time.sleep(3.2)

        # Scene 4: Pindah ke Workspace Penuh (/app)
        page.goto(URL_APP, wait_until="networkidle")
        time.sleep(0.8)
        set_caption(page, "05 / Workspace Penuh", "Masuk ke tampilan Workspace untuk chat interaktif, Live Pipeline Inspector, Katalog, dan Evaluasi")
        time.sleep(2.4)

        # Ketik pertanyaan preferensi secara natural
        set_caption(page, "06 / Pencarian Preferensi", "Ketik kebutuhan bebas: tipe, efisiensi BBM, batas budget, hingga kegunaan harian")
        move_and_click(page, "#chatInput", 0.4, 0.3)
        page.type("#chatInput", "Cari motor matic irit budget dibawah 20 juta buat harian", delay=38)
        time.sleep(0.5)
        move_and_click(page, "#sendBtn", 0.4, 1.8)
        set_caption(page, "06 / Hasil & Inspector", "Muncul 5 kartu spec-sheet dengan skor 3-sumbu (BERT, CBF, Constraint) & inspector real-time di kanan")
        time.sleep(3.4)

        # Scroll sedikit di area chat untuk melihat kartu rekomendasi
        page.evaluate("document.getElementById('chatMessages').scrollBy({ top: 260, behavior: 'smooth' })")
        time.sleep(2.2)

        # Scene 5: Perbandingan 2 Motor (Head-to-Head)
        set_caption(page, "07 / Bandingkan 2 Motor", "Cukup tulis atau klik dua model motor untuk membandingkan spesifikasi secara langsung")
        move_and_click(page, "button.prompt-btn:has-text('PCX 160 vs NMAX Turbo')", 0.5, 1.8)
        page.evaluate("document.getElementById('chatMessages').scrollTo({ top: document.getElementById('chatMessages').scrollHeight, behavior: 'smooth' })")
        set_caption(page, "07 / Bandingkan 2 Motor", "Intent bandingkan_motor otomatis menyajikan tabel spesifikasi lengkap dan selisih harga OTR")
        time.sleep(3.4)

        # Klik rating bintang UAT
        rate_buttons = page.locator("button.rate-btn:has-text('5')")
        if rate_buttons.count() > 0:
            rate_buttons.last.scroll_into_view_if_needed()
            time.sleep(0.3)
            rate_buttons.last.click()
            set_caption(page, "07 / Log UAT", "Pengguna dapat memberi rating bintang (1-5) yang otomatis tersimpan ke database SQLite")
            time.sleep(2.0)

        # Scene 6: Katalog 45 Motor
        set_caption(page, "08 / Katalog 45 Motor", "Buka tab Katalog untuk menjelajahi dan memfilter 45 varian motor Indonesia")
        move_and_click(page, "#nav-catalog", 0.4, 1.2)
        page.select_option("#catTipe", "Matic")
        time.sleep(0.9)
        page.select_option("#catMerek", "Honda")
        time.sleep(1.2)
        set_caption(page, "08 / Katalog 45 Motor", "Filter berdasarkan tipe, merek, atau kata kunci kebutuhan langsung menampilkan unit yang cocok")
        time.sleep(2.0)
        page.select_option("#catMerek", "Semua")
        page.select_option("#catTipe", "Semua")
        time.sleep(0.7)

        # Scene 7: Dashboard Evaluasi Model
        set_caption(page, "09 / Evaluasi Model", "Tab Evaluasi menampilkan akurasi NLU 5-Fold CV, grafik perbandingan TF-IDF vs Hybrid, dan 16 query uji")
        move_and_click(page, "#nav-eval", 0.4, 2.2)
        time.sleep(2.4)
        page.evaluate("document.querySelector('#view-eval .scroll-page').scrollBy({ top: 440, behavior: 'smooth' })")
        set_caption(page, "09 / Evaluasi Model", "Seluruh angka metrik (Accuracy 95.07%, MAP@5 91.19%, NDCG@5 94.63%) siap digunakan untuk presentasi")
        time.sleep(3.4)

        video_path = Path(page.video.path())
        context.close()
        browser.close()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-r",
        "30",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Ekstrak 3 frame sampel untuk verifikasi visual
    frames_dir = TMP_DIR / "verify_frames"
    frames_dir.mkdir(exist_ok=True)
    for idx, ts in enumerate(["00:00:02", "00:00:28", "00:00:46"], start=1):
        subprocess.run(
            [ffmpeg_exe, "-y", "-ss", ts, "-i", str(OUT_MP4), "-vframes", "1", str(frames_dir / f"frame_{idx}.png")],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DEMO_VIDEO_READY: {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
