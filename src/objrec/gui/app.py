from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from objrec.common.errors import ModelNotFoundError
from objrec.common.dataset import IMG_EXT
from objrec.common.paths import DEFAULT_CARDS_DATA
from .recognizers import METHODS, PROBLEMS, NotImplementedRecognizer, create_recognizer

PANEL = 300


def _photo(bgr, size=PANEL):
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    im.thumbnail((size, size))
    return ImageTk.PhotoImage(im)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IF4073 Tugas 4 - Pengenalan Objek")
        self.geometry("1020x760")
        self.img = None
        self.path = None
        self.cache = {}
        self.refs = []

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Permasalahan:").pack(side="left")
        self.problem = ttk.Combobox(top, values=PROBLEMS, state="readonly", width=28)
        self.problem.current(0)
        self.problem.pack(side="left", padx=4)
        ttk.Label(top, text="Metode:").pack(side="left")
        self.method = ttk.Combobox(top, values=METHODS, state="readonly", width=10)
        self.method.current(0)
        self.method.pack(side="left", padx=4)
        ttk.Button(top, text="Buka citra...", command=self.open_image).pack(side="left", padx=4)
        self.btn = ttk.Button(top, text="Kenali", command=self.recognize)
        self.btn.pack(side="left", padx=4)
        ttk.Button(top, text="Muat ulang model", command=self.reload).pack(side="left", padx=4)

        self.grid_f = ttk.Frame(self, padding=8)
        self.grid_f.pack(fill="both", expand=True)
        self.slots = []
        for i in range(5):
            f = ttk.LabelFrame(self.grid_f, text="-")
            f.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="n")
            lbl = ttk.Label(f, width=42)
            lbl.pack()
            self.slots.append((f, lbl))
        res = ttk.LabelFrame(self.grid_f, text="Hasil pengenalan")
        res.grid(row=1, column=2, padx=4, pady=4, sticky="nsew")
        self.headline = ttk.Label(res, text="-", font=("TkDefaultFont", 20, "bold"))
        self.headline.pack(anchor="w", padx=6, pady=6)
        self.detail = ttk.Label(res, text="", justify="left", wraplength=300)
        self.detail.pack(anchor="w", padx=6)
        self.timelbl = ttk.Label(res, text="Waktu proses: -", font=("TkDefaultFont", 11, "bold"))
        self.timelbl.pack(anchor="w", padx=6, pady=8)
        self.status = ttk.Label(self, text="Buka sebuah citra kartu remi lalu klik 'Kenali'.", relief="sunken", anchor="w")
        self.status.pack(fill="x", side="bottom")

    def _set_slot(self, i, title, bgr):
        f, lbl = self.slots[i]
        f.configure(text=title)
        ph = _photo(bgr)
        self.refs.append(ph)
        lbl.configure(image=ph, width=0)
        lbl.image = ph

    def open_image(self):
        init = DEFAULT_CARDS_DATA / "test" / "images"
        p = filedialog.askopenfilename(
            title="Pilih citra", initialdir=str(init if init.exists() else Path.home()),
            filetypes=[("Citra", " ".join(f"*{e}" for e in IMG_EXT)), ("Semua", "*.*")])
        if not p:
            return
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", f"Gagal membaca citra:\n{p}")
            return
        self.img, self.path = img, p
        self.refs.clear()
        for i in range(5):
            self.slots[i][0].configure(text="-")
            self.slots[i][1].configure(image="")
        self._set_slot(0, "Citra masukan", img)
        self.headline.configure(text="-")
        self.detail.configure(text="")
        self.timelbl.configure(text="Waktu proses: -")
        self.status.configure(text=f"Citra: {p}")

    def reload(self):
        self.cache.clear()
        self.status.configure(text="Cache model dibersihkan; model dimuat ulang saat 'Kenali'.")

    def _get(self):
        key = (self.problem.get(), self.method.get())
        if key not in self.cache:
            self.cache[key] = create_recognizer(*key)
        return self.cache[key]

    def recognize(self):
        if self.img is None:
            messagebox.showinfo("Info", "Buka citra terlebih dahulu.")
            return
        try:
            rec = self._get()
        except ModelNotFoundError as e:
            messagebox.showwarning("Model belum tersedia", str(e))
            self.status.configure(text="Model/bobot tidak ditemukan (lihat pesan).")
            return
        except NotImplementedRecognizer as e:
            messagebox.showinfo("Belum tersedia", str(e))
            return
        try:
            r = rec.recognize(self.img)
        except Exception as e:
            messagebox.showerror("Gagal mengenali", f"{type(e).__name__}: {e}")
            return
        for i in range(1, 5):  # Bersihkan panel hasil sebelumnya
            self.slots[i][0].configure(text="-")
            self.slots[i][1].configure(image="")
        for i, (t, im) in enumerate(r.panels, start=1):
            self._set_slot(i, t, im)
        self.headline.configure(text=r.headline)
        self.detail.configure(text="\n".join(r.details))
        self.timelbl.configure(text=f"Waktu proses: {r.time_ms:.1f} ms")
        self.status.configure(text=f"Selesai: {Path(self.path).name}")


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
