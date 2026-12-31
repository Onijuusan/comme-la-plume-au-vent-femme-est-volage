from __future__ import annotations

from pathlib import Path

from PIL import Image

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import verify_against_inventory


def test_daivai03_missing_allowed_skip():
    cfg = load_config()
    assert cfg.visual_reference_required is False
    assert cfg.visual_reference_missing_allow_skip is True
    rep = verify_against_inventory(cfg)
    assert rep["visual_reference_exists"] is False
    assert rep["visual_reference_status"] == "missing_allowed_to_skip"


def test_both_atlases_confirmed_search_and_render_on_demand():
    cfg = load_config()
    idx = AtlasIndex(cfg.atlas_index_dir)
    inv = idx.load_inventory()
    assert inv is not None
    assert inv["unidentified_pdfs"] == []
    assert inv["needs_manual_confirmation"] == []

    by_name = {d["filename"]: d for d in inv["documents"]}
    en = by_name["GP - Atlas tiếng Anh.pdf"]
    vi = by_name["GP - Atlas tiếng Việt.pdf"]

    assert en["classification"] == "atlas_netter_en_8th"
    assert en["priority"] == 1
    assert vi["classification"] == "atlas_netter_vi_5th_2007"
    assert vi["priority"] == 2
    assert vi["needs_manual_confirmation"] is False
    assert vi["toc_entries_indexed"] == 406

    # Search both atlases
    en_hits = idx.search("deltoid", limit=3, classification_filter="atlas_netter_en_8th")
    vi_hits = idx.search("vai", limit=3, classification_filter="atlas_netter_vi_5th_2007")
    assert len(en_hits) >= 1
    assert en_hits[0]["match_source"] == "page_text"
    assert len(vi_hits) >= 1
    assert vi_hits[0]["match_source"] == "toc_bookmark"

    # Render one page on demand from EACH atlas
    en_png = idx.render_page_on_demand(cfg.root, en["relative_path"], en_hits[0]["page_number"], dpi=110)
    vi_png = idx.render_page_on_demand(cfg.root, vi["relative_path"], vi_hits[0]["page_number"], dpi=110)
    assert Path(en_png).is_file()
    assert Path(vi_png).is_file()
    with Image.open(en_png) as im_en, Image.open(vi_png) as im_vi:
        assert im_en.size[0] > 400 and im_en.size[1] > 400
        assert im_vi.size[0] > 400 and im_vi.size[1] > 400
