"""Insere o aviso de licença CC BY-NC-SA 4.0 na primeira página do PDF do TCC.

Não altera o .tex: gera uma cópia do PDF compilado com o aviso no pé da
primeira página, onde artigos científicos costumam trazer a nota de licença.

Uso:
    uv run --no-project --with pymupdf python scripts/stamp_license_pdf.py \
        docs/artigo/tcc_brainsniffer.pdf docs/artigo/tcc_brainsniffer_cc-by-nc-sa.pdf
"""

import sys
from pathlib import Path

import pymupdf

BADGE = Path(__file__).resolve().parent.parent / "docs/artigo/assets/cc-by-nc-sa.png"
URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/deed.pt-br"
NOTICE = (
    "© 2026 Bruno Rocha Guimarães e Igor Gonzales Pimenta. Este trabalho está licenciado "
    "sob a Creative Commons Atribuição-NãoComercial-CompartilhaIgual 4.0 Internacional "
    "(CC BY-NC-SA 4.0). É permitido usar e adaptar para pesquisa e ensino, com atribuição "
    "e sob a mesma licença; é proibido qualquer uso comercial. Licença: " + URL
)

# Área de texto do template SBC (A4): margens x = 85..510 pt; corpo termina em ~774 pt.
LEFT, RIGHT = 85.0, 510.0
TOP = 788.0


def main(src: str, dst: str) -> None:
    doc = pymupdf.open(src)
    page = doc[0]
    page.draw_line((LEFT, TOP - 4), (LEFT + 120, TOP - 4), color=(0, 0, 0), width=0.4)
    badge = pymupdf.Rect(LEFT, TOP, LEFT + 60, TOP + 21)
    page.insert_image(badge, filename=str(BADGE))
    page.insert_link({"kind": pymupdf.LINK_URI, "from": badge, "uri": URL})
    box = pymupdf.Rect(LEFT + 66, TOP - 1, RIGHT, TOP + 40)
    left = page.insert_textbox(box, NOTICE, fontname="tiro", fontsize=7, align=pymupdf.TEXT_ALIGN_LEFT)
    if left < 0:
        raise SystemExit(f"Aviso não coube na caixa ({left:.1f} pt)")
    page.insert_link({"kind": pymupdf.LINK_URI, "from": box, "uri": URL})
    doc.set_metadata({**doc.metadata, "subject": "Licença: CC BY-NC-SA 4.0 (" + URL + ")"})
    doc.save(dst, garbage=3, deflate=True)
    print(f"ok: {dst} (folga {left:.1f} pt)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
