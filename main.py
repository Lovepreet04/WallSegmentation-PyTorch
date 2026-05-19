import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2

from models.models   import SegmentationModule, build_encoder, build_decoder
from src.eval        import segment_image
from utils.constants import DEVICE

# — CONFIG —
ENC_WEIGHTS   = 'model_weights/best_encoder_epoch_19.pth'
DEC_WEIGHTS   = 'model_weights/best_decoder_epoch_19.pth'
ALPHA_DEFAULT = 0.4

class WallIsolatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🎨 Wall Isolation & Non-Wall Painter")
        self.geometry("950x450")
        self._load_model()
        self._build_ui()
        self._reset_state()

    def _load_model(self):
        # build your segmentation module once
        enc = build_encoder(ENC_WEIGHTS)
        dec = build_decoder(DEC_WEIGHTS)
        self.segmod = SegmentationModule(enc, dec).to(DEVICE).eval()

    def _build_ui(self):
        # — Menu —
        menubar = tk.Menu(self)
        filem   = tk.Menu(menubar, tearoff=0)
        filem.add_command(label="Open Image…", command=self.open_image)
        filem.add_command(label="Save Painted…", command=self.save_painted)
        filem.add_separator()
        filem.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=filem)
        self.config(menu=menubar)

        # — Controls —
        ctrl = ttk.Frame(self, padding=8)
        ctrl.pack(fill='x')
        ttk.Label(ctrl, text="Paint Color:").grid(row=0, column=0, padx=5)
        self.swatch = tk.Label(ctrl, width=3, relief='sunken', bg='#FF0000')
        self.swatch.grid(row=0, column=1)
        self.btn_pick = ttk.Button(ctrl, text="Pick…", command=self.pick_color, state='disabled')
        self.btn_pick.grid(row=0, column=2, padx=(5,20))

        ttk.Label(ctrl, text="Opacity:").grid(row=0, column=3)
        self.alpha = tk.DoubleVar(value=ALPHA_DEFAULT)
        self.sld = ttk.Scale(ctrl, from_=0, to=1, variable=self.alpha,
                             command=lambda e: self._update_paint(),
                             state='disabled', length=200)
        self.sld.grid(row=0, column=4, padx=5)

        # — Preview Panes —
        paned = ttk.Panedwindow(self, orient='horizontal')
        paned.pack(fill='both', expand=True, padx=8, pady=8)

        titles = ["Original", "Wall Only", "Painted Non-Wall"]
        for t in titles:
            name = t.lower().replace(' ', '_').replace('-', '_')
            frame = ttk.Labelframe(paned, text=t, width=300, height=300)
            frame.pack_propagate(False)
            lbl = tk.Label(frame, bg='#ddd', text="(no image)")
            lbl.pack(fill='both', expand=True)
            setattr(self, f"{name}_lbl", lbl)
            paned.add(frame)

    def _reset_state(self):
        self.img_path   = None
        self.orig_rgb   = None
        self.wall_mask  = None
        self.painted    = None
        self.btn_pick.config(state='disabled')
        self.sld.config(state='disabled')

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images","*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        self.img_path = path
        # 1) run segmentation
        raw_mask = segment_image(self.segmod, path).astype(np.uint8)
        # 2) load image
        bgr      = cv2.imread(path)
        self.orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w     = self.orig_rgb.shape[:2]
        # 3) resize mask and isolate wall
        mask_rs       = cv2.resize(raw_mask, (w,h), interpolation=cv2.INTER_NEAREST)
        self.wall_mask= mask_rs
        wall_only     = np.zeros_like(self.orig_rgb)
        wall_only[mask_rs==1] = self.orig_rgb[mask_rs==1]
        # 4) display originals
        self._set_image(self.orig_rgb,     self.original_lbl)
        self._set_image(wall_only,        self.wall_only_lbl)
        # enable color & slider
        self.btn_pick.config(state='normal')
        self.sld.config(state='normal')
        # reset painted pane
        self.painted_non_wall_lbl.config(image='', text="(pick color)")

    def pick_color(self):
        rgb, hx = colorchooser.askcolor(
            title="Choose paint color",
            initialcolor=self.swatch['bg'])
        if rgb:
            self.swatch.config(bg=hx.upper())
            self._update_paint()

    def _update_paint(self):
        if self.orig_rgb is None:
            return
        inv_mask = (self.wall_mask == 0).astype(np.uint8)
        mask3    = np.repeat(inv_mask[:,:,None],3,axis=2)
        # extract paint from swatch hex
        hx       = self.swatch['bg']
        paint    = np.array([int(hx[i:i+2],16) for i in (1,3,5)],dtype=np.uint8)
        a        = self.alpha.get()
        layer    = np.ones_like(self.orig_rgb) * paint
        painted  = np.where(
            mask3==1,
            (a*layer + (1-a)*self.orig_rgb).astype(np.uint8),
            self.orig_rgb
        )
        self.painted = painted
        self._set_image(painted, self.painted_non_wall_lbl)

    def save_painted(self):
        if self.painted is None:
            return messagebox.showinfo("Nothing to save","Paint first!")
        fn = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG","*.png")])
        if fn:
            Image.fromarray(self.painted).save(fn)
            messagebox.showinfo("Saved", f"Saved to:\n{fn}")

    def _set_image(self, arr, widget):
        # convert to PhotoImage with thumbnail
        im = Image.fromarray(arr)
        im.thumbnail((300,300), Image.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        widget.config(image=photo, text='')
        widget.image = photo

if __name__ == "__main__":
    app = WallIsolatorApp()
    app.mainloop()