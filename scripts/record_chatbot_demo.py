"""
Skrip perekam video demo khusus penggunaan Chatbot MotoRec (IndoBERT + CBF).
Fokus penuh pada 6 skenario interaksi nyata di Workspace (/app) dengan ritme
nyaman dibaca klien: preferensi budget, detail spek, cari mirip, bandingkan
2 motor, komparasi Baseline TF-IDF vs Hybrid BERT+CBF, dan out-of-scope.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_MP4 = BASE_DIR / "demo_chatbot_motorec.mp4"
TMP_DIR = BASE_DIR / "cache" / "demo_chatbot_rec"
URL_APP = "http://127.0.0.1:8000/app"

OVERLAY_HELPER_JS = """
() => {
  if (!document.getElementById('demo-caption-bar')) {
    const bar = document.createElement('div');
    bar.id = 'demo-caption-bar';
    Object.assign(bar.style, {
      position: 'fixed',
      left: '50%',
      top: '8px',
      transform: 'translateX(-50%)',
      zIndex: '999999',
      background: 'rgba(15, 23, 42, 0.94)',
      color: '#ffffff',
      padding: '8px 16px',
      borderRadius: '8px',
      fontFamily: 'system-ui, -apple-system, Segoe UI, sans-serif',
      fontSize: '13.5px',
      fontWeight: '500',
      lineHeight: '1.35',
      maxWidth: '90%',
      whiteSpace: 'nowrap',
      textAlign: 'center',
      boxShadow: '0 6px 20px rgba(0,0,0,0.24)',
      border: '1px solid rgba(255,255,255,0.16)',
      pointerEvents: 'none',
      transition: 'opacity 200ms ease'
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
      width: '22px',
      height: '22px',
      borderRadius: '50%',
      background: 'rgba(200, 35, 28, 0.32)',
      border: '2.5px solid #c8231c',
      transform: 'translate(-50%, -50%)',
      zIndex: '999998',
      pointerEvents: 'none',
      transition: 'left 340ms cubic-bezier(0.22,1,0.36,1), top 340ms cubic-bezier(0.22,1,0.36,1), transform 140ms ease'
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


def move_and_click(page: Page, selector: str, pause_before: float = 0.55, pause_after: float = 0.7, last: bool = False) -> None:
    page.evaluate(OVERLAY_HELPER_JS)
    loc = page.locator(selector).last if last else page.locator(selector).first
    loc.scroll_into_view_if_needed()
    time.sleep(0.2)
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
              if (dot) { dot.style.transform = 'translate(-50%, -50%) scale(0.70)'; }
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


def scroll_chat_by(page: Page, dy: int, wait_sec: float = 1.6) -> None:
    page.evaluate(f"document.getElementById('chatMessages').scrollBy({{ top: {dy}, behavior: 'smooth' }})")
    time.sleep(wait_sec)


def scroll_chat_to_latest_bot(page: Page, wait_sec: float = 1.0) -> None:
    page.evaluate(
        """() => {
          const box = document.getElementById('chatMessages');
          const msgs = box.querySelectorAll('.msg-block.bot');
          if (msgs.length) {
            const last = msgs[msgs.length - 1];
            box.scrollTo({ top: Math.max(0, last.offsetTop - 20), behavior: 'smooth' });
          }
        }"""
    )
    time.sleep(wait_sec)


def type_and_send(page: Page, text: str, delay_ms: int = 40, wait_response: float = 1.8) -> None:
    move_and_click(page, "#chatInput", pause_before=0.45, pause_after=0.25)
    page.fill("#chatInput", "")
    page.type("#chatInput", text, delay=delay_ms)
    time.sleep(0.55)
    move_and_click(page, "#sendBtn", pause_before=0.4, pause_after=wait_response)
    scroll_chat_to_latest_bot(page, 1.0)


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

        # Pembukaan di Workspace Chatbot (/app)
        page.goto(URL_APP, wait_until="networkidle")
        time.sleep(0.9)
        set_caption(page, "Demo Chatbot MotoRec", "Asisten pencarian sepeda motor berbasis IndoBERT & Content-Based Filtering")
        time.sleep(2.6)

        # Skenario 1: Cari Preferensi dengan Ketikan Bebas
        set_caption(page, "1 / Cari Preferensi", "Ketik kebutuhan bahasa sehari-hari: tipe motor, irit BBM, dan batas budget")
        type_and_send(page, "Cari motor matic irit budget dibawah 20 juta buat harian", delay_ms=36, wait_response=1.8)
        set_caption(page, "1 / Hasil Rekomendasi", "Panel kanan membaca intent cari_preferensi (86.1%) + slot Matic & maks Rp 20 jt")
        time.sleep(3.2)
        scroll_chat_by(page, 250, 2.2)
        set_caption(page, "1 / Skor Transparan", "Setiap kartu menampilkan harga OTR, CC, BBM, bagasi, dan 3 bar skor (BERT, CBF, Constraint)")
        time.sleep(3.0)

        # Skenario 2: Klik langsung "Detail spek" di kartu Honda BeAT CBS
        set_caption(page, "2 / Cek Detail Spek", "Klik tombol Detail spek pada kartu motor untuk melihat spesifikasi lengkapnya")
        move_and_click(page, "article.spec-card:has-text('Honda BeAT CBS') button:has-text('Detail spek')", pause_before=0.65, pause_after=1.8, last=True)
        scroll_chat_to_latest_bot(page, 1.1)
        set_caption(page, "2 / Hasil Detail Spek", "Intent tanya_spesifikasi menampilkan detail lengkap + 3 motor alternatif paling mirip")
        time.sleep(3.4)
        scroll_chat_by(page, 260, 2.2)

        # Skenario 3: Cari Motor Serupa (Item-to-Item CBF)
        set_caption(page, "3 / Cari Motor Mirip", "Cari alternatif sekelas dari motor tertentu menggunakan Item-to-Item CBF")
        type_and_send(page, "Cari motor yang mirip dengan Honda Scoopy", delay_ms=38, wait_response=1.8)
        set_caption(page, "3 / Hasil Item-to-Item", "Intent cari_mirip menyarankan skuter retro sekelas: Fazzio, Genio, Grand Filano, Callisto")
        time.sleep(3.2)
        scroll_chat_by(page, 240, 2.0)

        # Skenario 4: Bandingkan 2 Motor Head-to-Head + Rating UAT
        set_caption(page, "4 / Bandingkan 2 Motor", "Sebutkan dua nama motor untuk membandingkan spesifikasi secara berdampingan")
        type_and_send(page, "Bandingkan Honda PCX 160 vs Yamaha NMAX Turbo", delay_ms=38, wait_response=1.8)
        set_caption(page, "4 / Tabel Perbandingan", "Intent bandingkan_motor menyajikan ringkasan selisih harga + tabel head-to-head")
        time.sleep(2.8)
        scroll_chat_by(page, 260, 2.4)
        set_caption(page, "4 / Penilaian UAT", "Pengguna bisa memberi rating 1 sampai 5 bintang yang tercatat otomatis ke database")
        move_and_click(page, "button.rate-btn:has-text('5')", pause_before=0.5, pause_after=1.8, last=True)

        # Skenario 5: Perbandingan Mode Baseline TF-IDF vs Hybrid BERT + CBF
        set_caption(page, "5 / Uji Baseline TF-IDF", "Beralih ke mode Baseline TF-IDF di sidebar untuk melihat perbedaannya")
        move_and_click(page, "#modeTfidf", pause_before=0.6, pause_after=0.9)
        type_and_send(page, "Motor matic irit dibawah 20 juta", delay_ms=38, wait_response=1.8)
        set_caption(page, "5 / Kelemahan TF-IDF", "TF-IDF murni hanya cocokkan kata: motor Rp 20,4 jt & Rp 24,9 jt bisa lolos meski > 20 jt")
        time.sleep(3.5)

        set_caption(page, "5 / Kembali ke Hybrid BERT + CBF", "Aktifkan kembali Hybrid BERT + CBF agar syarat budget dan konteks dipatuhi")
        move_and_click(page, "#modeBert", pause_before=0.6, pause_after=0.9)
        type_and_send(page, "Motor matic irit dibawah 20 juta", delay_ms=38, wait_response=1.8)
        set_caption(page, "5 / Keunggulan Hybrid BERT + CBF", "Semua rekomendasi teratas kini 100% Matic, irit BBM, dan di bawah Rp 20 juta")
        time.sleep(3.5)

        # Skenario 6: Uji Out-of-Scope
        set_caption(page, "6 / Uji Out-of-Scope", "Bagaimana jika pengguna bertanya hal di luar topik sepeda motor?")
        type_and_send(page, "Resep nasi goreng enak gimana?", delay_ms=42, wait_response=1.8)
        set_caption(page, "6 / Penolakan Sopan", "IndoBERT mengenali intent out_of_scope dan menolak secara sopan tanpa halusinasi")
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

    frames_dir = TMP_DIR / "verify_frames"
    frames_dir.mkdir(exist_ok=True)
    for idx, ts in enumerate(["00:00:10", "00:00:44", "00:01:08"], start=1):
        subprocess.run(
            [ffmpeg_exe, "-y", "-ss", ts, "-i", str(OUT_MP4), "-vframes", "1", str(frames_dir / f"frame_{idx}.png")],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"CHATBOT_VIDEO_READY: {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
