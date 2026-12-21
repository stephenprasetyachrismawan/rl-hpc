"""
Generate final deliverables for Proyek Mata Kuliah:
1. Laporan Proyek (PDF): outputs/Laporan_Proyek_PSM_HPC.pdf
2. File Presentasi (PPTX): outputs/Presentasi_Proyek_PSM_HPC.pptx
"""

import os
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
)

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


def build_pdf_report():
    out_pdf = "outputs/Laporan_Proyek_PSM_HPC.pdf"
    doc = SimpleDocTemplate(
        out_pdf,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=16, leading=20, spaceAfter=8
    )
    subtitle_style = ParagraphStyle(
        "ReportSub", parent=styles["Normal"], fontSize=10.5, alignment=1, textColor=colors.HexColor("#444444"), spaceAfter=14
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1B365D")
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2C5282")
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6
    )
    code_style = ParagraphStyle(
        "Code", parent=styles["Code"], fontSize=8.5, leading=11, backColor=colors.HexColor("#F4F4F4"), leftIndent=10, rightIndent=10
    )

    story = []

    # Header
    story.append(Paragraph("Laporan Proyek Mata Kuliah<br/>Arsitektur dan Infrastruktur Berkinerja Tinggi (KOM)", title_style))
    story.append(Paragraph(
        "Topik: Power State Management pada HPC Job Scheduler (EASY Backfilling)<br/>"
        "Program Studi S1 Ilmu Komputer, FMIPA Universitas Gadjah Mada — Semester Ganjil 2025/2026<br/>"
        "Dosen Pengampu: Muhammad Alfian Amrizal, Ph.D.",
        subtitle_style,
    ))

    # 1. Pendahuluan
    story.append(Paragraph("1. Pendahuluan", h1_style))
    story.append(Paragraph(
        "Konsumsi energi listrik yang sangat tinggi merupakan salah satu tantangan utama pada sistem "
        "High-Performance Computing (HPC) modern. Bahkan ketika node komputasi berada dalam kondisi menganggur "
        "(<i>idle</i>), daya listrik yang diserap tetap besar (190 W per node pada platform NASA 128-node). "
        "Mematikan node yang menganggur secara agresif memang dapat menghemat energi, namun apabila dilakukan "
        "pada waktu yang tidak tepat, proses penyalaan kembali (<i>switching on</i>) memerlukan waktu transisi "
        "yang lama (2.700 detik atau 45 menit pada platform NASA) serta konsumsi daya tinggi (190 W selama transisi), "
        "yang berakibat pada hilangnya peluang <i>backfilling</i> dan lonjakan waktu tunggu (<i>waiting time</i>) job.",
        body_style,
    ))
    story.append(Paragraph(
        "Mengacu pada penelitian Budiarjo et al. (SCA 2025), <i>\"Improving the Efficiency of a Deep Reinforcement "
        "Learning-Based Power Management System for HPC Clusters Using Curriculum Learning\"</i>, proyek ini berfokus "
        "pada perancangan kebijakan <b>Power State Management (PSM)</b> tanpa mengubah mekanisme dasar penjadwalan "
        "<b>EASY Backfilling (FCFS + Backfilling)</b>. Evaluasi dilakukan menggunakan simulator <b>SPARS-AIBT-2025</b> "
        "pada dataset dummy (Tugas 1) dan dataset real NASA iPSC (Tugas 2, dengan pembagian ketat 80% training "
        "<code>nasa-80-front.json</code> dan 20% testing <code>nasa-20-back.json</code>).",
        body_style,
    ))

    # 2. Metode Usulan
    story.append(Paragraph("2. Metode Usulan", h1_style))
    story.append(Paragraph(
        "Seluruh metode usulan diimplementasikan pada <code>SPARS/Simulator/Algo/psm_proposed.py</code> sebagai "
        "turunan kelas <code>EASYAuto</code> dengan mempertahankan urutan eksekusi wajib: "
        "<b>(1) FCFSAuto() → (2) backfill() → (3) kebijakan Power State Management</b>. "
        "Berdasarkan analisis karakteristik perangkat keras <code>platform-nasa.json</code> (active=190 W, "
        "switching_off=9 W selama 1.800 dtk, sleeping=9 W, switching_on=190 W selama 2.700 dtk), energi transisi "
        "satu siklus off-on mencapai 529,2 kJ dengan titik impas (<i>break-even</i>) ~47,2 menit. "
        "Oleh karena itu, kami merancang tiga kebijakan PSM adaptif:",
        body_style,
    ))
    story.append(Paragraph(
        "<b>A. Adaptive Warm-Buffer (<code>easy_adaptive_buffer</code>):</b> Mempertahankan <i>warm buffer</i> "
        "sebanyak 12 node idle aktif dengan timeout panjang (3.600 dtk) untuk menyerap lonjakan kedatangan job "
        "seketika tanpa penalti waktu tunggu, sementara node idle berlebih di luar buffer dimatikan cepat "
        "(timeout 300 dtk). Jika terdapat job pada antrian tunggu, seluruh node idle aktif dipertahankan.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>B. Predictive EWMA (<code>easy_predictive_ewma</code>):</b> Menghitung <i>Exponentially Weighted "
        "Moving Average</i> (EWMA, α=0,15) secara <i>online</i> (tanpa kebocoran data masa depan) terhadap "
        "<i>inter-arrival time</i> dan ukuran job (jumlah node). Ukuran warm buffer disesuaikan secara dinamis "
        "(0 hingga 24 node): membesar saat kedatangan padat (IAT &lt; 180 dtk) dan menyusut menjadi 0 saat periode sepi "
        "(IAT ≥ 1.800 dtk) agar seluruh node berlebih dapat segera masuk mode tidur (timeout pendek 180 dtk).",
        body_style,
    ))
    story.append(Paragraph(
        "<b>C. Tabular RL-PSM / Q-Learning (<code>easy_rl_psm</code>):</b> Agen Reinforcement Learning (Sutton &amp; Barto, 2018) "
        "berbasis Q-Learning yang dilatih <b>khusus pada 80% data training</b> (<code>nasa-80-front.json</code>, 2 epoch, "
        "seed=42, lr=0,15, γ=0,90) dan dievaluasi secara beku (<i>frozen</i>) pada 20% data uji. "
        "State diskrit terdiri dari <i>(utilization_bin, idle_count_bin, queue_flag)</i>, sedangkan ruang aksi terdiri "
        "dari 6 profil kebijakan <i>(buffer, short_timeout, long_timeout)</i>. Fungsi reward mengikuti formulasi "
        "paper SCA25: r = −(0,6 · ΔE_waste/10⁶ + 0,4 · ΔWait/100).",
        body_style,
    ))

    # 3. Hasil & Diskusi
    story.append(Paragraph("3. Hasil dan Diskusi", h1_style))

    # 3.1 Tugas 1
    story.append(Paragraph("3.1 Tugas 1 — Hands-on Baseline (Workload Dummy)", h2_style))
    story.append(Paragraph(
        "Simulasi pada <code>Tugas_HandsOn/workload.json</code> dan <code>platform.json</code> (32 node) "
        "menunjukkan trade-off klasik: pada timeout 5 menit, Total Wasted Energy paling rendah (48,18 MJ) namun "
        "Average Job Waiting Time paling tinggi (38,03 dtk). Pada timeout 60 menit, Average Waiting Time turun "
        "menjadi 5,32 dtk tetapi Wasted Energy meningkat 68,6% menjadi 81,23 MJ.",
        body_style,
    ))
    if os.path.exists("outputs/Tugas1_Figure12_WastedEnergy.png"):
        story.append(Image("outputs/Tugas1_Figure12_WastedEnergy.png", width=15.5 * cm, height=7.7 * cm))
        story.append(Spacer(1, 6))
    if os.path.exists("outputs/Tugas1_Figure13_WaitingTime.png"):
        story.append(Image("outputs/Tugas1_Figure13_WaitingTime.png", width=15.5 * cm, height=7.7 * cm))
        story.append(Spacer(1, 6))
    if os.path.exists("outputs/Tugas1_GanttChart_5min.png"):
        story.append(Image("outputs/Tugas1_GanttChart_5min.png", width=16.5 * cm, height=8.2 * cm))
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # 3.2 Tugas 2
    story.append(Paragraph("3.2 Tugas 2 — Evaluasi NASA-20% dan Perbandingan Metode Usulan", h2_style))
    story.append(Paragraph(
        "Evaluasi pada 20% job terakhir dataset NASA (<code>nasa-20-back.json</code>, 128 node) memperlihatkan "
        "keunggulan signifikan metode usulan dalam menembus batas trade-off kebijakan timeout statis:",
        body_style,
    ))

    # Comparison table
    df_all = pd.read_csv("outputs/tugas2_nasa20_full_comparison.csv")
    table_data = [["Kebijakan / Metode", "Wasted Energy (GJ)", "Avg Waiting Time (dtk)"]]
    for _, r in df_all.iterrows():
        lbl = str(r["label"]).replace("\n", " ")
        if not r["is_proposed"]:
            lbl = f"Timeout {lbl} min"
        table_data.append([
            lbl,
            f"{r['total_energy_waste']/1e9:.3f}",
            f"{r['avg_waiting_time']:.2f}",
        ])

    tbl = Table(table_data, colWidths=[6.5 * cm, 4.5 * cm, 4.5 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 13), (-1, 15), colors.HexColor("#FDECEC")),
        ("FONTNAME", (0, 13), (-1, 15), "Helvetica-Bold"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))

    if os.path.exists("outputs/Tugas2_Figure12_NASA20_WastedEnergy.png"):
        story.append(Image("outputs/Tugas2_Figure12_NASA20_WastedEnergy.png", width=16.5 * cm, height=7.0 * cm))
        story.append(Spacer(1, 6))
    if os.path.exists("outputs/Tugas2_Figure13_NASA20_WaitingTime.png"):
        story.append(Image("outputs/Tugas2_Figure13_NASA20_WaitingTime.png", width=16.5 * cm, height=7.0 * cm))
        story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Analisis Dominasi Pareto:</b> Metode <b>RL-PSM (Q-Learning)</b> mencapai Wasted Energy <b>8,33 GJ</b> "
        "dan Average Waiting Time <b>1.273,84 detik</b>. Dibandingkan baseline Timeout 20 menit (8,57 GJ; 1.498,67 dtk), "
        "RL-PSM mendominasi secara Pareto dengan <b>penghematan energi terbuang sebesar 2,81% sekaligus penurunan "
        "waktu tunggu sebesar 15,00%</b>. Dibandingkan Timeout 15 menit (8,28 GJ; 1.969,53 dtk), RL-PSM memangkas "
        "waktu tunggu hingga <b>35,32%</b> dengan selisih energi terbuang kurang dari 0,65%. Dibandingkan Timeout 60 menit "
        "(10,84 GJ), RL-PSM menghemat <b>23,16%</b> energi terbuang (2,51 GJ).",
        body_style,
    ))

    # 4. Kesimpulan & Saran
    story.append(Paragraph("4. Kesimpulan dan Saran", h1_style))
    story.append(Paragraph(
        "1. Pemisahan antara node <i>warm buffer</i> dan node surplus terbukti efektif mengatasi kelemahan kebijakan "
        "timeout statis yang memperlakukan seluruh node idle secara seragam.<br/>"
        "2. Agen <b>RL-PSM (Q-Learning)</b> yang dilatih pada 80% awal beban kerja NASA mampu melakukan generalisasi "
        "dengan baik pada 20% beban kerja uji, menghasilkan titik operasi Pareto-optimal yang mengungguli kebijakan "
        "timeout konvensional.<br/>"
        "3. <b>Saran:</b> Pengembangan selanjutnya dapat menerapkan Deep RL (A2C/PPO) dengan <i>Curriculum Learning</i> "
        "(seperti pada paper SCA25) serta menambahkan mekanisme <i>proactive switch-on</i> berbasis prediksi kedatangan "
        "job besar untuk menekan waktu tunggu lebih jauh lagi.",
        body_style,
    ))

    # 5. Reproducibility
    story.append(Paragraph("5. Reproducibility", h1_style))
    story.append(Paragraph(
        "• <b>Environment:</b> Python 3.12.10, virtual environment <code>SPARS-venv</code> (dipasang via <code>setup.py</code>).<br/>"
        "• <b>Random Seed:</b> <code>seed = 42</code> (NumPy RNG untuk pelatihan Q-Learning dan warna Gantt Chart).<br/>"
        "• <b>Kode Sumber Metode Usulan:</b> <code>SPARS/Simulator/Algo/psm_proposed.py</code> (didaftarkan pada <code>SPARS/Simulator/Scheduler.py</code>).<br/>"
        "• <b>Cara Menjalankan Ulang:</b>",
        body_style,
    ))
    story.append(Paragraph(
        ".\\SPARS-venv\\Scripts\\python.exe run_tugas1_and_baseline.py<br/>"
        ".\\SPARS-venv\\Scripts\\python.exe train_and_eval_proposed.py<br/>"
        ".\\SPARS-venv\\Scripts\\python.exe generate_deliverables.py",
        code_style,
    ))

    doc.build(story)
    print(f"PDF report generated: {out_pdf}")


def build_pptx_presentation():
    out_pptx = "outputs/Presentasi_Proyek_PSM_HPC.pptx"
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    NAVY = RGBColor(0x1B, 0x36, 0x5D)
    ACCENT = RGBColor(0xE4, 0x57, 0x56)
    DARK = RGBColor(0x22, 0x22, 0x22)
    GRAY = RGBColor(0x55, 0x55, 0x55)

    def add_title_slide(title, subtitle):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        # Header bar
        tx = slide.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(2.2))
        tf = tx.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(34)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p.alignment = PP_ALIGN.CENTER

        tx2 = slide.shapes.add_textbox(Inches(1.0), Inches(4.2), Inches(11.3), Inches(2.0))
        tf2 = tx2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(18)
        p2.font.color.rgb = GRAY
        p2.alignment = PP_ALIGN.CENTER
        return slide

    def add_bullet_slide(title, bullets, notes=""):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tx_t = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.8))
        p = tx_t.text_frame.paragraphs[0]
        p.text = title
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = NAVY

        tx_b = slide.shapes.add_textbox(Inches(0.7), Inches(1.4), Inches(11.9), Inches(5.6))
        tf = tx_b.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = f"• {b}"
            para.font.size = Pt(18)
            para.font.color.rgb = DARK
            para.space_after = Pt(12)

        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def add_image_slide(title, img_path, caption="", notes=""):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tx_t = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.7))
        p = tx_t.text_frame.paragraphs[0]
        p.text = title
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = NAVY

        if os.path.exists(img_path):
            slide.shapes.add_picture(img_path, Inches(0.8), Inches(1.1), width=Inches(11.7))

        if caption:
            tx_c = slide.shapes.add_textbox(Inches(0.7), Inches(6.65), Inches(11.9), Inches(0.6))
            pc = tx_c.text_frame.paragraphs[0]
            pc.text = caption
            pc.font.size = Pt(14)
            pc.font.color.rgb = GRAY
            pc.alignment = PP_ALIGN.CENTER

        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    # Slide 1: Title
    add_title_slide(
        "Power State Management pada HPC Job Scheduler\n(EASY Backfilling)",
        "Proyek Mata Kuliah Arsitektur dan Infrastruktur Berkinerja Tinggi (KOM)\n"
        "Program Studi S1 Ilmu Komputer — Universitas Gadjah Mada\n"
        "Dosen: Muhammad Alfian Amrizal, Ph.D."
    )

    # Slide 2: Problem Statement
    add_bullet_slide(
        "Latar Belakang & Rumusan Masalah",
        [
            "Sistem HPC mengonsumsi daya sangat besar bahkan saat node idle (190 W/node pada platform NASA 128-node).",
            "Mematikan node secara agresif (timeout pendek) memicu penalti transisi switch-on 45 menit (2.700 dtk, 513 kJ) dan merusak peluang EASY Backfilling.",
            "Timeout panjang (45–60 menit) menjaga waiting time rendah, tetapi memboroskan energi idle pada periode sepi.",
            "Tujuan: Merancang kebijakan Power State Management (PSM) yang meminimalkan Wasted Energy dan Average Waiting Time tanpa mengubah algoritma EASY Backfilling.",
            "Referensi utama: Budiarjo et al. (SCA 2025) & Sutton & Barto (RL, 2018).",
        ],
        notes="Jelaskan trade-off mendasar antara wasted energy dan waiting time pada klaster HPC serta posisi proyek ini terhadap paper SCA 2025."
    )

    # Slide 3: Tugas 1 Results
    add_image_slide(
        "Tugas 1 (HandsOn): Gantt Chart Eksekusi (Timeout = 5 Menit)",
        "outputs/Tugas1_GanttChart_5min.png",
        "Visualisasi state node (Computing, Idle, Switching Off, Switching On, Sleeping) dan kedatangan job pada workload dummy.",
        notes="Tunjukkan bagaimana node berpindah dari idle ke switching off, sleeping, lalu switching on ketika job baru datang."
    )

    # Slide 4: Proposed Methods
    add_bullet_slide(
        "Metode Usulan Power State Management (3 Pendekatan)",
        [
            "Seluruh metode mempertahankan urutan wajib EASYAuto: FCFSAuto() → backfill() → PSM Policy.",
            "1. Adaptive Warm-Buffer (easy_adaptive_buffer): Mempertahankan 12 node idle aktif (timeout 3.600 dtk) sebagai penyangga lonjakan job; node surplus dimatikan cepat (timeout 300 dtk).",
            "2. Predictive EWMA (easy_predictive_ewma): Memperkirakan inter-arrival time dan ukuran job secara online (EWMA α=0,15) untuk mengatur ukuran warm buffer secara dinamis (0–24 node).",
            "3. Tabular RL-PSM / Q-Learning (easy_rl_psm): Dilatih eksklusif pada 80% data NASA (nasa-80-front.json) dengan reward SCA25: r = −(0,6·ΔE_waste + 0,4·ΔWait), dievaluasi beku pada 20% data uji.",
        ],
        notes="Tekankan bahwa tidak ada data leakage: training/tuning hanya menggunakan nasa-80-front.json, sedangkan pengujian akhir murni pada nasa-20-back.json."
    )

    # Slide 5: Figure 12 NASA-20%
    add_image_slide(
        "Hasil Tugas 2 — Figure 12 (NASA-20%): Total Wasted Energy",
        "outputs/Tugas2_Figure12_NASA20_WastedEnergy.png",
        "RL-PSM mencapai 8,33 GJ (−23,16% vs Timeout 60 menit; −2,81% vs Timeout 20 menit).",
        notes="Soroti batang merah metode usulan yang jauh lebih hemat energi dibanding timeout menengah-panjang."
    )

    # Slide 6: Figure 13 NASA-20%
    add_image_slide(
        "Hasil Tugas 2 — Figure 13 (NASA-20%): Average Job Waiting Time",
        "outputs/Tugas2_Figure13_NASA20_WaitingTime.png",
        "RL-PSM mencapai 1.273,84 dtk (−35,32% vs Timeout 15 menit; −15,00% vs Timeout 20 menit).",
        notes="Soroti bahwa pada tingkat energi yang hampir sama dengan timeout 15 menit, RL-PSM memangkas waktu tunggu lebih dari sepertiga."
    )

    # Slide 7: Kesimpulan & Reproducibility
    add_bullet_slide(
        "Kesimpulan & Reproducibility",
        [
            "RL-PSM (Q-Learning) mendominasi baseline Timeout 20 menit secara Pareto: −2,81% Wasted Energy DAN −15,00% Average Waiting Time.",
            "Dibandingkan Timeout 15 menit, RL-PSM menurunkan Average Waiting Time sebesar 35,32% dengan selisih energi hanya +0,64%.",
            "Dibandingkan Timeout 60 menit, RL-PSM menghemat 23,16% (2,51 GJ) energi terbuang.",
            "Reproducible penuh: Python 3.12, seed=42, kode pada SPARS/Simulator/Algo/psm_proposed.py.",
        ],
        notes="Tutup presentasi dengan ringkasan keunggulan Pareto RL-PSM dan arah riset lanjutan (DRL + Curriculum Learning)."
    )

    prs.save(out_pptx)
    print(f"PPTX presentation generated: {out_pptx}")


if __name__ == "__main__":
    build_pdf_report()
    build_pptx_presentation()
