"""Versi khusus pengguna: hanya Prediksi pasien dan Simulasi smartwatch.

Jalankan: streamlit run app_user.py
Isi halaman diambil dari app.py, jadi perbaikan di app.py otomatis berlaku di sini.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "app.py"), init_globals={"USER_MODE": True})
