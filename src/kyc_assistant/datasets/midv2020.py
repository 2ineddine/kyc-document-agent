"""MIDV-2020 mock identity documents (Bulatov et al., 2022), CC BY-SA 2.5.

The archives are large (templates 0.9 GB, scans 1.1 GB, photos 4 GB) and served over FTP, so
each one is streamed once through ``tarfile`` and only the annotations and the selected images
are written to disk.

Each archive holds ``annotations/<type>.json`` (VGG Image Annotator 2 projects) and
``images/<type>/<NN>.jpg``. Document NN is the same mock document in every archive. The field
values were typed by hand by the dataset's authors and are stored in the *templates*
annotations; the scan and photo annotations only give the document's outline.
"""

from __future__ import annotations

import json
import re
import subprocess
import tarfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

FTP_ROOT = "ftp://smartengines.com/midv-2020/dataset"

# The nine types printed in Latin script (the Russian internal passport is Cyrillic only).
COUNTRY = {
    "alb_id": "ALB",
    "aze_passport": "AZE",
    "esp_id": "ESP",
    "est_id": "EST",
    "fin_id": "FIN",
    "grc_passport": "GRC",
    "lva_passport": "LVA",
    "srb_passport": "SRB",
    "svk_id": "SVK",
}
PASSPORTS = {"aze_passport", "grc_passport", "lva_passport", "srb_passport"}

# Which annotated field holds the document number and the personal number. Following ICAO
# Doc 9303, the document number is the number of the card or booklet (the one in the MRZ),
# and the personal number is the holder's national identification number.
_DOC_NUMBER = {"esp_id": "id_number"}  # Spain: the IDESP support number, not the DNI number
_PERSONAL_NUMBER = {
    "alb_id": "id_number",
    "aze_passport": "id_number",
    "esp_id": "number",
    "est_id": "id_number",
    "lva_passport": "id_number",
    "srb_passport": "id_number",
    "svk_id": "id_number",
}
# Formats whose issue date is not a printed date (Spain prints it as a 6-digit code).
_NO_ISSUE_DATE = {"esp_id", "est_id"}

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1
    )
}
# Second letter of "X/Y" sex fields, or the letter alone. Finnish N (nainen) and Slovak Ž are F.
_SEX = {"M": "M", "F": "F", "N": "F", "Ž": "F", "Z": "F"}


@dataclass(frozen=True)
class MidvDocument:
    doc_type: str  # MIDV code, e.g. "esp_id"
    index: str  # "00".."99"
    source: str  # "templates", "scan_upright" or "photo"
    image: Path
    truth: dict  # expected IdentityDocument fields (normalised types)

    @property
    def doc_id(self) -> str:
        return f"midv_{self.source}_{self.doc_type}_{self.index}"


def download(source: str, doc_types: list[str], indices: list[str], out_dir: Path) -> int:
    """Stream ``<source>.tar`` and keep the annotations and the selected images.

    Returns the number of images written. An archive whose images are all present is skipped.
    The server drops long transfers: the stream resumes at the next tar header (FTP REST), and the
    offset is saved, so a new run continues where the last one stopped. It gives up after five drops
    in a row without progress.
    """
    target = out_dir / source
    missing = {f"images/{t}/{i}.jpg" for t in doc_types for i in indices}
    missing = {m for m in missing if not (target / m).exists()}
    if not missing and (target / "annotations").exists():
        return 0
    target.mkdir(parents=True, exist_ok=True)
    state = target / ".resume_offset"  # byte position of the next tar header in the archive
    offset = int(state.read_text()) if state.exists() else 0
    written, stalled = 0, 0
    while stalled < 5:
        curl = subprocess.Popen(
            ["curl", "-s", "--fail", "-C", str(offset), f"{FTP_ROOT}/{source}.tar"], stdout=subprocess.PIPE
        )
        base, start = offset, offset
        try:
            with tarfile.open(fileobj=curl.stdout, mode="r|") as archive:
                for member in archive:
                    is_annotation = member.name.startswith("annotations/") and member.name.endswith(".json")
                    if member.isfile() and (member.name in missing or is_annotation):
                        path = target / member.name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        data = archive.extractfile(member)
                        assert data is not None
                        tmp = path.with_suffix(path.suffix + ".part")
                        tmp.write_bytes(data.read())
                        tmp.rename(path)
                        if member.name in missing:
                            missing.discard(member.name)
                            written += 1
                    offset = base + member.offset_data + (member.size + 511) // 512 * 512
                    state.write_text(str(offset))
                    if not missing:
                        break  # every wanted image is on disk: stop the download early
            state.unlink(missing_ok=True)
            return written  # all found, or end of the archive
        except (tarfile.ReadError, EOFError, OSError):
            stalled = 0 if offset > start else stalled + 1
        finally:
            curl.kill()
            curl.wait()
    raise RuntimeError(f"{source}.tar: download kept failing, {len(missing)} images missing")


def parse_date(raw: str, field: str) -> date | None:
    """Dates as MIDV-2020 annotates them: '31 01 1971', '01. 04. 1981', '28.09.1974.', '02 Jan 87'."""
    text = raw.strip().rstrip(".").upper()
    m = re.fullmatch(r"(\d{1,2})[.\s/-]+(\d{1,2})[.\s/-]+(\d{4})", text)
    if m:
        return date(int(m[3]), int(m[2]), int(m[1]))
    m = re.fullmatch(r"(\d{1,2})\s+([A-Z]{3})\w*\s+(\d{2,4})", text)
    if m and m[2] in _MONTHS:
        year = int(m[3])
        if year < 100:  # two-digit years: birth dates are in the past, other dates after 2000
            year += 1900 if field == "birth_date" and year > 30 else 2000
        return date(year, _MONTHS[m[2]], int(m[1]))
    return None


def parse_sex(raw: str) -> str | None:
    letter = raw.replace(" ", "").split("/")[-1].upper()[:1]
    return _SEX.get(letter)


def ground_truth(doc_type: str, fields: dict[str, str]) -> dict:
    """Expected IdentityDocument values of one MIDV-2020 document."""
    surname = fields.get("surname_eng" if doc_type == "grc_passport" else "surname", "")
    if doc_type == "esp_id" and fields.get("surname_second"):
        surname = f"{surname} {fields['surname_second']}"
    given = fields.get("name_eng" if doc_type == "grc_passport" else "name", "")
    truth = {
        "document_type": "passport" if doc_type in PASSPORTS else "id_card",
        "surname": surname or None,
        "given_names": given or None,
        "birth_date": parse_date(fields.get("birth_date", ""), "birth_date"),
        "expiry_date": parse_date(fields.get("expiry_date", ""), "expiry_date"),
        "document_number": fields.get(_DOC_NUMBER.get(doc_type, "number")),
        "sex": parse_sex(fields.get("gender", "")),
        "nationality": COUNTRY[doc_type],
    }
    if doc_type not in _NO_ISSUE_DATE and fields.get("issue_date"):
        truth["issue_date"] = parse_date(fields["issue_date"], "issue_date")
    if doc_type in _PERSONAL_NUMBER and fields.get(_PERSONAL_NUMBER[doc_type]):
        truth["personal_number"] = fields[_PERSONAL_NUMBER[doc_type]]
    return {k: v for k, v in truth.items() if v is not None}


def load(out_dir: Path, source: str, doc_types: list[str], indices: list[str]) -> list[MidvDocument]:
    """The selected documents of one capture condition, with their hand-annotated values."""
    docs = []
    for doc_type in doc_types:
        project = json.loads((out_dir / "templates" / "annotations" / f"{doc_type}.json").read_text())
        by_file = {Path(v["filename"]).name: v for v in project["_via_img_metadata"].values()}
        for index in indices:
            image = out_dir / source / "images" / doc_type / f"{index}.jpg"
            entry = by_file.get(f"{index}.jpg")
            if entry is None or not image.exists():
                continue
            fields = {}
            for region in entry["regions"]:
                attrs = region.get("region_attributes", {})
                if attrs.get("field_name") and attrs.get("value"):
                    fields[attrs["field_name"]] = attrs["value"]
            docs.append(MidvDocument(doc_type, index, source, image, ground_truth(doc_type, fields)))
    return docs
