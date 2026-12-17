import pymupdf as pdf
with pdf.open ("good.py\\elabeststandardsfinal.pdf") as doc:
    t = (p.get_text("text")for p in doc)
    for n,p in enumerate(t):
        open (f"spanish\\{n}","w",encoding="utf\8").write(p)