"""OpenAlex paper builder helpers (no network)."""
from src.data.papers import clean_doi, dedupe_key, rebuild_abstract, work_to_row, work_url


def test_rebuild_abstract():
    inv = {"Deep": [0], "segmentation": [1, 3], "for": [2], "tumors": [4]}
    assert rebuild_abstract(inv) == "Deep segmentation for segmentation tumors"


def test_clean_doi_and_url_prefers_doi():
    assert clean_doi("https://doi.org/10.1109/ABC.2020.123") == "10.1109/abc.2020.123"
    work = {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1109/TMI.2020.1",
            "primary_location": {"landing_page_url": "https://ieeexplore.ieee.org/x"}}
    assert work_url(work) == "https://doi.org/10.1109/tmi.2020.1"


def test_work_to_row_and_dedupe():
    work = {
        "id": "https://openalex.org/W42", "doi": "https://doi.org/10.1109/TMI.2020.1",
        "title": "MRI Tumor Segmentation with CNNs",
        "abstract_inverted_index": {
            "We": [0], "segment": [1], "tumors": [2], "in": [3], "MRI": [4], "scans": [5],
            "using": [6], "deep": [7], "networks": [8], "for": [9], "radiology": [10],
            "images": [11], "and": [12], "clinical": [13], "practice": [14], "today": [15],
        },
        "publication_date": "2020-05-01", "primary_topic": {"display_name": "Medical Imaging"},
        "primary_location": {"landing_page_url": "https://example.org/paper"},
    }
    row = work_to_row(work)
    assert row is not None
    assert row["doc_id"] == "oa:W42" and row["source_type"] == "paper"
    assert row["ext_id"] == "10.1109/tmi.2020.1"
    assert row["url"].startswith("https://doi.org/")
    assert row["index_text"].startswith("MRI Tumor Segmentation")
    assert dedupe_key(row) == "doi:10.1109/tmi.2020.1"


def test_work_to_row_rejects_offslice_and_short():
    base = {"id": "https://openalex.org/W9", "title": "Quantum lattice theory",
            "publication_date": "2021-01-01", "primary_location": {}}
    offslice = dict(base, abstract_inverted_index={
        w: [i] for i, w in enumerate(
            "quantum lattice theory calculations for crystalline materials at low temperatures here".split())})
    assert work_to_row(offslice) is None
    short = dict(base, title="MRI short", abstract_inverted_index={"MRI": [0], "scan": [1]})
    assert work_to_row(short) is None
