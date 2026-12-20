"""Draw the synthetic documents as images.

Identity documents follow the ICAO layouts (TD1 card, TD3 passport data page) of the fictitious
state Utopia and carry a SPECIMEN watermark; payslips and statements follow French layouts, two
of each so that the extraction cannot rely on one position per field.
"""

from __future__ import annotations

import math
import random
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONTS = {
    "sans": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
    "cond": "DejaVuSansCondensed.ttf",
    "cond_bold": "DejaVuSansCondensed-Bold.ttf",
    "serif": "DejaVuSerif.ttf",
}
MONTHS_EN = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
MONTHS_FR = ["JANV", "FÉVR", "MARS", "AVR", "MAI", "JUIN", "JUIL", "AOÛT", "SEPT", "OCT", "NOV", "DÉC"]
INK = (25, 25, 35)
GREY = (95, 95, 105)


@lru_cache(maxsize=64)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / FONTS[kind]
    if not path.exists():  # fall back to Pillow's bundled font
        return ImageFont.load_default(size)
    return ImageFont.truetype(str(path), size)


def eur(x: Decimal | float | None, signed: bool = False) -> str:
    """French amount format: 1 234,56 (narrow no-break space as thousands separator)."""
    if x is None:
        return ""
    value = Decimal(str(x))
    sign = "-" if value < 0 else ("+" if signed else "")
    whole, cents = f"{abs(value):,.2f}".split(".")
    return f"{sign}{whole.replace(',', ' ')},{cents}"


def fr_date(d: date) -> str:
    return d.strftime("%d/%m/%Y")


def id_date(d: date, style: str) -> str:
    if style == "dots":
        return d.strftime("%d.%m.%Y")
    if style == "spaces":
        return d.strftime("%d %m %Y")
    return f"{d.day:02d} {MONTHS_FR[d.month - 1]}/{MONTHS_EN[d.month - 1]} {d.year}"


def _guilloche(img: Image.Image, color: tuple[int, int, int], rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for k in range(14):
        amp, freq, phase = rng.uniform(8, 30), rng.uniform(0.004, 0.012), rng.uniform(0, 6.3)
        y0 = h * (k + 0.5) / 14
        pts = [(x, y0 + amp * math.sin(freq * x + phase)) for x in range(0, w, 6)]
        draw.line(pts, fill=color, width=1)


def _watermark(img: Image.Image, text: str = "SPECIMEN") -> None:
    w, h = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    f = font("bold", int(h * 0.16))
    tw = draw.textlength(text, font=f)
    draw.text(((w - tw) / 2, h * 0.38), text, font=f, fill=(200, 40, 40, 38))
    layer = layer.rotate(18, center=(w / 2, h / 2))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def _portrait(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(214, 218, 224), outline=(150, 150, 160))
    cx, w, h = (x0 + x1) / 2, x1 - x0, y1 - y0
    draw.ellipse((cx - w * 0.22, y0 + h * 0.16, cx + w * 0.22, y0 + h * 0.52), fill=(160, 165, 175))
    draw.chord((x0 + w * 0.12, y0 + h * 0.58, x1 - w * 0.12, y1 + h * 0.35), 180, 360, fill=(160, 165, 175))


def _field(draw, x, y, label, value, lsize, vsize, value_font="bold"):
    draw.text((x, y), label, font=font("sans", lsize), fill=GREY)
    draw.text((x, y + lsize + 4), value, font=font(value_font, vsize), fill=INK)


def render_identity(truth: dict, printed: dict, rng: random.Random) -> Image.Image:
    style = printed["date_style"]
    mrz_lines = printed["mrz"]
    if truth["document_type"] == "id_card":
        w, h = 1012, 638
        img = Image.new("RGB", (w, h), (232, 241, 236))
        _guilloche(img, (196, 220, 206), rng)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, w, 74), fill=(36, 92, 74))
        d.text((24, 12), "UTOPIA", font=font("bold", 40), fill=(255, 255, 255))
        d.text((250, 14), "CARTE D'IDENTITÉ / IDENTITY CARD", font=font("bold", 22), fill=(230, 240, 235))
        d.text((250, 44), "Specimen document - not valid", font=font("sans", 15), fill=(200, 225, 215))
        _portrait(d, (28, 100, 258, 400))
        x, y, ls, vs = 290, 92, 14, 25
        _field(d, x, y, "Nom / Surname", truth["surname"], ls, vs)
        _field(d, x, y + 58, "Prénoms / Given names", truth["given_names"], ls, vs)
        _field(d, x, y + 116, "Sexe / Sex", truth["sex"], ls, vs)
        _field(d, x + 170, y + 116, "Nationalité / Nationality", truth["nationality"], ls, vs)
        _field(d, x + 470, y + 116, "N° du document / Document No", truth["document_number"], ls, vs)
        _field(
            d, x, y + 174, "Date de naissance / Date of birth", id_date(truth["birth_date"], style), ls, vs
        )
        _field(d, x + 380, y + 174, "Lieu de naissance / Place of birth", truth["birth_place"], ls, vs)
        _field(
            d, x, y + 232, "Date de délivrance / Date of issue", id_date(truth["issue_date"], style), ls, vs
        )
        _field(
            d,
            x + 380,
            y + 232,
            "Date d'expiration / Date of expiry",
            id_date(truth["expiry_date"], style),
            ls,
            vs,
        )
        mrz_top, mrz_size, gap = 478, 34, 46
    else:
        w, h = 1476, 1039
        img = Image.new("RGB", (w, h), (238, 234, 246))
        _guilloche(img, (214, 206, 232), rng)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, w, 90), fill=(70, 52, 120))
        d.text((32, 16), "UTOPIA", font=font("bold", 48), fill=(255, 255, 255))
        d.text((330, 20), "PASSEPORT / PASSPORT", font=font("bold", 30), fill=(235, 230, 250))
        d.text((330, 58), "Specimen document - not valid", font=font("sans", 18), fill=(215, 205, 240))
        _portrait(d, (40, 130, 390, 590))
        x, y, ls, vs = 440, 116, 17, 30
        _field(d, x, y, "Type", "P", ls, vs)
        _field(
            d, x + 140, y, "Code de l'État émetteur / Code of issuing State", truth["issuing_country"], ls, vs
        )
        _field(d, x + 640, y, "N° du passeport / Passport No.", truth["document_number"], ls, vs)
        _field(d, x, y + 74, "Nom / Surname", truth["surname"], ls, vs)
        _field(d, x, y + 148, "Prénoms / Given names", truth["given_names"], ls, vs)
        _field(d, x, y + 222, "Nationalité / Nationality", "UTOPIENNE / UTOPIAN", ls, vs)
        _field(
            d, x, y + 296, "Date de naissance / Date of birth", id_date(truth["birth_date"], style), ls, vs
        )
        _field(d, x + 520, y + 296, "Sexe / Sex", truth["sex"], ls, vs)
        _field(d, x, y + 370, "Lieu de naissance / Place of birth", truth["birth_place"], ls, vs)
        _field(
            d, x, y + 444, "Date de délivrance / Date of issue", id_date(truth["issue_date"], style), ls, vs
        )
        _field(d, x + 520, y + 444, "Autorité / Authority", "PRÉFECTURE D'UTOPIA", ls, vs)
        _field(
            d, x, y + 518, "Date d'expiration / Date of expiry", id_date(truth["expiry_date"], style), ls, vs
        )
        mrz_top, mrz_size, gap = 840, 44, 70
    d.rectangle((0, mrz_top - 18, w, h), fill=(250, 250, 250))
    for i, line in enumerate(mrz_lines):
        d.text((30, mrz_top + i * gap), line, font=font("mono", mrz_size), fill=(10, 10, 10))
    _watermark(img)
    return img


def _a4() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (1240, 1754), (255, 255, 255))
    return img, ImageDraw.Draw(img)


def _right(draw, x_right, y, text, f, fill=INK):
    draw.text((x_right - draw.textlength(text, font=f), y), text, font=f, fill=fill)


def render_payslip(truth: dict, printed: dict, rng: random.Random) -> Image.Image:
    img, d = _a4()
    emp = printed["employer"]
    small, body, bold = font("sans", 17), font("sans", 19), font("bold", 19)
    clarified = printed["layout"] == "clarified"
    # header
    if clarified:
        d.rectangle((60, 50, 1180, 130), fill=(232, 238, 248))
        d.text((80, 62), "BULLETIN DE PAIE", font=font("bold", 36), fill=(30, 50, 100))
        d.text(
            (80, 104),
            f"Période du {fr_date(truth['period_start'])} au {fr_date(truth['period_end'])}",
            font=body,
            fill=INK,
        )
        ey = 160
    else:
        d.text((700, 60), "BULLETIN DE SALAIRE", font=font("bold", 34), fill=INK)
        d.text(
            (700, 106),
            f"Période : {fr_date(truth['period_start'])} - {fr_date(truth['period_end'])}",
            font=body,
            fill=INK,
        )
        ey = 60
    d.text((60, ey), emp["name"], font=font("bold", 24), fill=INK)
    d.text((60, ey + 34), emp["address"], font=small, fill=INK)
    d.text((60, ey + 60), f"SIRET : {emp['siret']}    Code NAF : {emp['naf']}", font=small, fill=INK)
    d.text(
        (60, ey + 86),
        "Convention collective : Syntec (IDCC 1486)"
        if rng.random() < 0.5
        else "Convention collective : Commerce de détail (IDCC 2216)",
        font=small,
        fill=INK,
    )
    # employee block
    bx, by = (640, ey + 140) if clarified else (640, 180)
    d.rectangle((bx, by, 1180, by + 150), outline=(120, 120, 130), width=2)
    d.text(
        (bx + 20, by + 14), f"{printed['title']} {truth['employee_name']}", font=font("bold", 22), fill=INK
    )
    street, _, city = truth["employee_address"].partition(", ")
    d.text((bx + 20, by + 50), street, font=body, fill=INK)
    d.text((bx + 20, by + 78), city, font=body, fill=INK)
    d.text((60, by + 10), f"Emploi : {truth['job_title']}", font=body, fill=INK)
    d.text((60, by + 40), f"Date d'entrée : {fr_date(printed['entry_date'])}", font=body, fill=INK)
    d.text(
        (60, by + 70),
        "Statut : Non cadre" if truth["gross_pay"] < 3500 else "Statut : Cadre",
        font=body,
        fill=INK,
    )
    d.text(
        (60, by + 100),
        f"N° de sécurité sociale : {rng.choice('12')} {rng.randint(40, 99)} {rng.randint(1, 12):02d} "
        f"{rng.randint(1, 95):02d} {rng.randint(1, 999):03d} {rng.randint(1, 999):03d}",
        font=body,
        fill=INK,
    )
    # table
    ty = by + 200
    cols = [60, 600, 760, 880, 1040]  # label, base, rate, employee, employer
    d.rectangle((60, ty, 1180, ty + 40), fill=(225, 228, 235))
    heads = ["Rubrique", "Base", "Taux %", "Salarié", "Employeur"]
    for i, hdr in enumerate(heads):
        (
            d.text((cols[0] + 10, ty + 9), hdr, font=bold, fill=INK)
            if i == 0
            else _right(d, (cols[i + 1] if i + 1 < len(cols) else 1180) - 10, ty + 9, hdr, font("bold", 17))
        )
    y = ty + 52
    d.text((70, y), "Salaire de base", font=body, fill=INK)
    _right(d, 750, y, "151,67", body)
    _right(d, 1030, y, eur(truth["gross_pay"]), body)
    y += 34
    d.line((60, y, 1180, y), fill=(200, 200, 205))
    y += 8
    d.text((70, y), "SALAIRE BRUT", font=bold, fill=INK)
    _right(d, 1030, y, eur(truth["gross_pay"]), bold)
    y += 44
    if clarified:
        d.text((70, y), "SANTÉ / RETRAITE / CSG", font=font("bold", 17), fill=(30, 50, 100))
        y += 32
    for line in printed["detail"]:
        d.text((70, y), line["label"], font=body, fill=INK)
        if line["base"] is not None:
            _right(d, 750, y, eur(line["base"]), body)
            _right(d, 870, y, f"{line['rate']:.2f}".replace(".", ","), body)
        _right(d, 1030, y, eur(line["amount"]), body)
        _right(d, 1170, y, eur(line["employer"]), body)
        y += 32
    d.line((60, y + 4, 1180, y + 4), fill=(200, 200, 205))
    y += 14
    d.text((70, y), "TOTAL DES COTISATIONS ET CONTRIBUTIONS", font=bold, fill=INK)
    _right(d, 1030, y, eur(truth["employee_contributions"]), bold)
    _right(d, 1170, y, eur(sum((x["employer"] for x in printed["detail"]), Decimal("0"))), body)
    y += 60
    d.text((70, y), "NET À PAYER AVANT IMPÔT SUR LE REVENU", font=bold, fill=INK)
    _right(d, 1030, y, eur(truth["net_before_tax"]), bold)
    y += 36
    d.text(
        (70, y),
        f"Dont évolution de la rémunération liée à la suppression des cotisations chômage et maladie : "
        f"{eur(Decimal('0'))}",
        font=font("sans", 14),
        fill=GREY,
    )
    y += 40
    d.text((70, y), "Impôt sur le revenu prélevé à la source", font=body, fill=INK)
    _right(d, 750, y, eur(printed["taxable"]), body)
    _right(d, 870, y, f"{printed['tax_rate']:.2f}".replace(".", ","), body)
    _right(d, 1030, y, eur(truth["income_tax"]), body)
    y += 34
    d.text((70, y), "Montant net social", font=body, fill=INK)
    _right(d, 1030, y, eur(truth["net_before_tax"] + printed["detail"][0]["amount"]), body)
    y += 70
    d.rectangle(
        (600, y - 10, 1180, y + 50),
        fill=(232, 238, 248) if clarified else (240, 240, 240),
        outline=INK,
        width=2,
    )
    d.text((620, y + 2), "NET PAYÉ" if clarified else "NET À PAYER", font=font("bold", 26), fill=INK)
    _right(d, 1160, y + 2, f"{eur(truth['net_pay'])} €", font("bold", 26))
    y += 90
    d.text((70, y), f"Payé par virement le {fr_date(truth['payment_date'])}", font=body, fill=INK)
    d.text(
        (70, 1640),
        "Dans votre intérêt et pour vous aider à faire valoir vos droits, conservez ce bulletin de paie "
        "sans limitation de durée.",
        font=font("sans", 14),
        fill=GREY,
    )
    d.text(
        (70, 1670),
        "Document fictif généré pour des tests - SPECIMEN",
        font=font("sans", 14),
        fill=(200, 60, 60),
    )
    return img


def render_statement(truth: dict, printed: dict, rng: random.Random) -> Image.Image:
    img, d = _a4()
    small, body, bold = font("sans", 16), font("cond", 18), font("cond_bold", 18)
    d.rectangle((60, 50, 150, 140), fill=(40, 90, 160))
    d.text((74, 68), truth["bank_name"][:2].upper(), font=font("bold", 44), fill=(255, 255, 255))
    d.text((170, 58), truth["bank_name"], font=font("bold", 30), fill=(40, 90, 160))
    d.text((170, 100), printed["agency"], font=small, fill=INK)
    # holder block (window envelope position)
    street, _, city = truth["holder_address"].partition(", ")
    d.text((640, 190), truth["account_holder"], font=font("bold", 21), fill=INK)
    d.text((640, 222), street, font=font("sans", 19), fill=INK)
    d.text((640, 250), city, font=font("sans", 19), fill=INK)
    d.text((60, 330), "RELEVÉ DE COMPTE COURANT", font=font("bold", 28), fill=INK)
    d.text(
        (60, 372),
        f"du {fr_date(truth['period_start'])} au {fr_date(truth['period_end'])}",
        font=font("sans", 20),
        fill=INK,
    )
    d.text(
        (60, 412),
        f"IBAN : {' '.join(truth['iban'][i : i + 4] for i in range(0, len(truth['iban']), 4))}"
        f"      BIC : {truth['bic']}",
        font=font("sans", 19),
        fill=INK,
    )
    total_debit = sum((-t["amount"] for t in truth["transactions"] if t["amount"] < 0), Decimal("0"))
    total_credit = sum((t["amount"] for t in truth["transactions"] if t["amount"] > 0), Decimal("0"))
    y = 470
    if printed["layout"] == "columns":
        d.rectangle((60, y, 1180, y + 40), fill=(225, 232, 243))
        for x, hdr in [(70, "Date"), (190, "Libellé"), (840, "Débit"), (1010, "Crédit")]:
            d.text((x, y + 9), hdr, font=bold, fill=INK)
        y += 52
        ob = truth["opening_balance"]
        d.text((190, y), f"SOLDE PRÉCÉDENT AU {fr_date(truth['period_start'])}", font=bold, fill=INK)
        _right(d, 1170 if ob >= 0 else 990, y, eur(abs(ob)), bold)
        y += 36
        for t in truth["transactions"]:
            d.text((70, y), t["date"].strftime("%d/%m"), font=body, fill=INK)
            d.text((190, y), t["description"][:62], font=body, fill=INK)
            _right(d, 990 if t["amount"] < 0 else 1170, y, eur(abs(t["amount"])), body)
            y += 32
        d.line((60, y + 4, 1180, y + 4), fill=(170, 170, 180))
        y += 14
        d.text((190, y), "TOTAL DES OPÉRATIONS", font=bold, fill=INK)
        _right(d, 990, y, eur(total_debit), bold)
        _right(d, 1170, y, eur(total_credit), bold)
        y += 40
        cb = truth["closing_balance"]
        label = "CRÉDITEUR" if cb >= 0 else "DÉBITEUR"
        d.rectangle((180, y - 6, 1180, y + 34), fill=(240, 244, 250))
        d.text((190, y), f"NOUVEAU SOLDE {label} AU {fr_date(truth['period_end'])}", font=bold, fill=INK)
        _right(d, 1170 if cb >= 0 else 990, y, eur(abs(cb)), bold)
    else:
        d.rectangle((60, y, 1180, y + 120), outline=(120, 140, 180), width=2)
        d.text((80, y + 14), f"Solde au {fr_date(truth['period_start'])}", font=body, fill=INK)
        _right(d, 560, y + 14, f"{eur(truth['opening_balance'])} EUR", bold)
        d.text((80, y + 48), "Total des débits", font=body, fill=INK)
        _right(d, 560, y + 48, f"{eur(-total_debit)} EUR", body)
        d.text((640, y + 48), "Total des crédits", font=body, fill=INK)
        _right(d, 1160, y + 48, f"{eur(total_credit, signed=True)} EUR", body)
        d.text((80, y + 82), f"Solde au {fr_date(truth['period_end'])}", font=bold, fill=INK)
        _right(d, 560, y + 82, f"{eur(truth['closing_balance'])} EUR", bold)
        y += 150
        d.rectangle((60, y, 1180, y + 40), fill=(225, 232, 243))
        for x, hdr in [(70, "Date opération"), (250, "Libellé")]:
            d.text((x, y + 9), hdr, font=bold, fill=INK)
        _right(d, 1170, y + 9, "Montant (EUR)", bold)
        y += 52
        for t in truth["transactions"]:
            d.text((70, y), fr_date(t["date"]), font=body, fill=INK)
            d.text((250, y), t["description"][:64], font=body, fill=INK)
            _right(d, 1170, y, eur(t["amount"], signed=True), body)
            y += 32
    d.text(
        (60, 1640),
        f"{truth['bank_name']} - Société anonyme fictive - document généré pour des tests (SPECIMEN)",
        font=font("sans", 14),
        fill=(200, 60, 60),
    )
    d.text((60, 1666), "Page 1/1", font=font("sans", 14), fill=GREY)
    return img
