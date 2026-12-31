from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from .pokeball import atomic_write_json
from .sorting_hat import PdfClassification, scan_and_classify_pdfs
from .terminology import (
    EN_REGION_PAGE_RANGES,
    VI_REGION_PAGE_RANGES,
    build_fts_query_with_synonyms,
    expand_vi_abbreviations,
    parse_vi_toc_plate_info,
)


class AtlasIndex:
    """Local SQLite FTS5 text index for anatomy atlas PDFs & lecture slides.

    - Preserves PDF relative_path, filename, SHA-256, and 1-based page numbers.
    - Renders pages strictly on demand (no bulk pre-rendering of huge PDFs).
    """

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.db_path = index_dir / "atlas_index.sqlite3"
        self.inventory_path = index_dir / "pdf_inventory.json"
        self.render_cache_dir = index_dir / "rendered_pages"

    def _connect(self) -> sqlite3.Connection:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                pdf_sha256 TEXT PRIMARY KEY,
                relative_path TEXT NOT NULL,
                filename TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                classification TEXT NOT NULL,
                role TEXT NOT NULL,
                priority INTEGER,
                language_detected TEXT NOT NULL,
                is_scanned_low_text INTEGER NOT NULL,
                avg_chars_per_sampled_page REAL NOT NULL,
                needs_manual_confirmation INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
                pdf_sha256 UNINDEXED,
                relative_path UNINDEXED,
                filename UNINDEXED,
                classification UNINDEXED,
                priority UNINDEXED,
                page_number UNINDEXED,
                text_content,
                tokenize='unicode61 remove_diacritics 0'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS page_stats (
                pdf_sha256 TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                has_images INTEGER NOT NULL,
                PRIMARY KEY (pdf_sha256, page_number)
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS toc_fts USING fts5(
                pdf_sha256 UNINDEXED,
                relative_path UNINDEXED,
                filename UNINDEXED,
                classification UNINDEXED,
                priority UNINDEXED,
                page_number UNINDEXED,
                toc_level UNINDEXED,
                toc_title,
                tokenize='unicode61 remove_diacritics 0'
            )
            """
        )
        return conn

    def build(
        self,
        root: Path,
        rebuild: bool = False,
        confirmed_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        classifications = scan_and_classify_pdfs(root, confirmed_overrides=confirmed_overrides)
        conn = self._connect()
        indexed_docs: list[dict[str, Any]] = []
        total_pages_indexed = 0
        total_text_pages = 0

        try:
            if rebuild:
                conn.execute("DELETE FROM pages_fts")
                conn.execute("DELETE FROM toc_fts")
                conn.execute("DELETE FROM page_stats")
                conn.execute("DELETE FROM documents")
                conn.commit()

            for c in classifications:
                pdf_path = root / c.relative_path
                existing = conn.execute(
                    "SELECT pdf_sha256, page_count FROM documents WHERE pdf_sha256 = ?",
                    (c.sha256,),
                ).fetchone()

                if existing and not rebuild:
                    stats = conn.execute(
                        "SELECT COUNT(*), SUM(CASE WHEN char_count >= 20 THEN 1 ELSE 0 END) "
                        "FROM page_stats WHERE pdf_sha256 = ?",
                        (c.sha256,),
                    ).fetchone()
                    toc_count = conn.execute(
                        "SELECT COUNT(*) FROM toc_fts WHERE pdf_sha256 = ?",
                        (c.sha256,),
                    ).fetchone()
                    doc_pages = int(stats[0] or 0)
                    doc_text_pages = int(stats[1] or 0)
                    total_pages_indexed += doc_pages
                    total_text_pages += doc_text_pages
                    indexed_docs.append(
                        {
                            **c.to_dict(),
                            "indexed_pages": doc_pages,
                            "pages_with_text": doc_text_pages,
                            "toc_entries_indexed": int(toc_count[0] or 0),
                            "reused_existing_index": True,
                        }
                    )
                    continue

                if c.error:
                    indexed_docs.append({**c.to_dict(), "indexed_pages": 0, "pages_with_text": 0})
                    continue

                doc = fitz.open(str(pdf_path))
                doc_text_pages = 0
                try:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO documents (
                            pdf_sha256, relative_path, filename, page_count,
                            classification, role, priority, language_detected,
                            is_scanned_low_text, avg_chars_per_sampled_page,
                            needs_manual_confirmation, metadata_json, evidence_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            c.sha256,
                            c.relative_path,
                            c.filename,
                            c.page_count,
                            c.classification,
                            c.role,
                            c.priority,
                            c.language_detected,
                            1 if c.is_scanned_low_text else 0,
                            c.avg_chars_per_sampled_page,
                            1 if c.needs_manual_confirmation else 0,
                            json.dumps(c.metadata, ensure_ascii=False),
                            json.dumps(c.evidence, ensure_ascii=False),
                        ),
                    )
                    conn.execute("DELETE FROM pages_fts WHERE pdf_sha256 = ?", (c.sha256,))
                    conn.execute("DELETE FROM toc_fts WHERE pdf_sha256 = ?", (c.sha256,))
                    conn.execute("DELETE FROM page_stats WHERE pdf_sha256 = ?", (c.sha256,))

                    toc_rows = []
                    for entry in doc.get_toc():
                        level, title, page_num = int(entry[0]), str(entry[1]).strip(), int(entry[2])
                        if title and page_num >= 1:
                            toc_rows.append(
                                (
                                    c.sha256,
                                    c.relative_path,
                                    c.filename,
                                    c.classification,
                                    c.priority if c.priority is not None else 99,
                                    page_num,
                                    level,
                                    title,
                                )
                            )
                    if toc_rows:
                        conn.executemany(
                            "INSERT INTO toc_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", toc_rows
                        )

                    batch_fts: list[tuple[Any, ...]] = []
                    batch_stats: list[tuple[Any, ...]] = []
                    for i in range(doc.page_count):
                        page = doc[i]
                        text = (page.get_text("text") or "").strip()
                        char_count = len(text)
                        has_img = 1 if page.get_images(full=False) else 0
                        if char_count >= 20:
                            doc_text_pages += 1
                        batch_fts.append(
                            (
                                c.sha256,
                                c.relative_path,
                                c.filename,
                                c.classification,
                                c.priority if c.priority is not None else 99,
                                i + 1,  # 1-based page number
                                text,
                            )
                        )
                        batch_stats.append((c.sha256, i + 1, char_count, has_img))
                        if len(batch_fts) >= 100:
                            conn.executemany(
                                "INSERT INTO pages_fts VALUES (?, ?, ?, ?, ?, ?, ?)", batch_fts
                            )
                            conn.executemany(
                                "INSERT INTO page_stats VALUES (?, ?, ?, ?)", batch_stats
                            )
                            batch_fts.clear()
                            batch_stats.clear()

                    if batch_fts:
                        conn.executemany(
                            "INSERT INTO pages_fts VALUES (?, ?, ?, ?, ?, ?, ?)", batch_fts
                        )
                        conn.executemany(
                            "INSERT INTO page_stats VALUES (?, ?, ?, ?)", batch_stats
                        )
                    conn.commit()
                    total_pages_indexed += doc.page_count
                    total_text_pages += doc_text_pages
                    doc_toc_count = len(toc_rows)
                finally:
                    doc.close()

                indexed_docs.append(
                    {
                        **c.to_dict(),
                        "indexed_pages": c.page_count,
                        "pages_with_text": doc_text_pages,
                        "toc_entries_indexed": doc_toc_count,
                        "reused_existing_index": False,
                    }
                )
        finally:
            conn.close()

        summary = {
            "root": str(root),
            "db_path": str(self.db_path),
            "pdf_count": len(indexed_docs),
            "total_pages_indexed": total_pages_indexed,
            "total_pages_with_text": total_text_pages,
            "unidentified_pdfs": [
                d["relative_path"] for d in indexed_docs if d["classification"] == "unidentified"
            ],
            "needs_manual_confirmation": [
                d["relative_path"] for d in indexed_docs if d["needs_manual_confirmation"]
            ],
            "scanned_low_text_pdfs": [
                d["relative_path"] for d in indexed_docs if d["is_scanned_low_text"]
            ],
            "documents": indexed_docs,
        }
        atomic_write_json(self.inventory_path, summary)
        return summary

    @staticmethod
    def _build_fts_query(query: str, match_mode: str = "and", expand_en_synonyms: bool = False) -> str:
        return build_fts_query_with_synonyms(
            query, match_mode=match_mode, expand_en_synonyms=expand_en_synonyms
        )

    @staticmethod
    def _attach_provenance(row: dict[str, Any], match_source: str) -> dict[str, Any]:
        page_num = int(row["page_number"])
        out = {
            **row,
            "page_number": page_num,
            "match_source": match_source,
            "is_anatomical_proof": False,
        }
        if match_source == "toc_bookmark" and row.get("classification") == "atlas_netter_vi_5th_2007":
            plate_info = parse_vi_toc_plate_info(str(row.get("snippet", "")), page_num)
            out.update(plate_info)
        else:
            out["printed_plate_number"] = None
            out["pdf_minus_printed_offset"] = None
        return out

    def search(
        self,
        query: str,
        limit: int = 10,
        classification_filter: str | None = None,
        match_mode: str = "and",
        page_range: tuple[int, int] | None = None,
        expand_en_synonyms: bool = False,
    ) -> list[dict[str, Any]]:
        """Search local FTS5 index with deduplication, optional region page range, and provenance.

        Prefers higher-priority atlases (Netter EN 8th > VI 5th > others) and never claims
        search/TOC matches are anatomical proof.
        """
        fts_query = self._build_fts_query(
            query, match_mode=match_mode, expand_en_synonyms=expand_en_synonyms
        )
        if not fts_query or limit <= 0:
            return []

        conn = self._connect()
        try:
            seen_keys: set[tuple[str, int, str]] = set()
            results: list[dict[str, Any]] = []

            sql = """
                SELECT
                    pdf_sha256,
                    relative_path,
                    filename,
                    classification,
                    CAST(priority AS INTEGER) AS priority,
                    CAST(page_number AS INTEGER) AS page_number,
                    snippet(pages_fts, 6, '[', ']', ' ... ', 24) AS snippet,
                    bm25(pages_fts) AS rank_score
                FROM pages_fts
                WHERE pages_fts MATCH ?
            """
            params: list[Any] = [fts_query]
            if classification_filter:
                sql += " AND classification = ?"
                params.append(classification_filter)
            if page_range is not None:
                sql += " AND CAST(page_number AS INTEGER) BETWEEN ? AND ?"
                params.extend([int(page_range[0]), int(page_range[1])])
            sql += " ORDER BY priority ASC, rank_score ASC LIMIT ?"
            params.append(limit * 2)

            for r in conn.execute(sql, params).fetchall():
                item = self._attach_provenance(dict(r), "page_text")
                key = (item["pdf_sha256"], item["page_number"], "page_text")
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                results.append(item)
                if len(results) >= limit:
                    return results

            if len(results) < limit:
                toc_sql = """
                    SELECT
                        pdf_sha256,
                        relative_path,
                        filename,
                        classification,
                        CAST(priority AS INTEGER) AS priority,
                        CAST(page_number AS INTEGER) AS page_number,
                        toc_title AS snippet,
                        bm25(toc_fts) AS rank_score
                    FROM toc_fts
                    WHERE toc_fts MATCH ?
                """
                toc_params: list[Any] = [fts_query]
                if classification_filter:
                    toc_sql += " AND classification = ?"
                    toc_params.append(classification_filter)
                if page_range is not None:
                    toc_sql += " AND CAST(page_number AS INTEGER) BETWEEN ? AND ?"
                    toc_params.extend([int(page_range[0]), int(page_range[1])])
                toc_sql += " ORDER BY priority ASC, rank_score ASC LIMIT ?"
                toc_params.append(limit * 3)

                for r in conn.execute(toc_sql, toc_params).fetchall():
                    item = self._attach_provenance(dict(r), "toc_bookmark")
                    key = (item["pdf_sha256"], item["page_number"], "toc_bookmark")
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    results.append(item)
                    if len(results) >= limit:
                        break
            return results
        finally:
            conn.close()

    def search_bilingual(
        self,
        en_query: str,
        vi_query: str = "",
        region_folder: str = "",
        limit_en: int = 4,
        limit_vi: int = 3,
    ) -> dict[str, Any]:
        """Query Netter EN 8th (region-scoped page_text + synonym expansion) and Netter VI 5th (TOC).

        Explicitly flags 'Đầu mặt cổ' because embedded Vietnamese TOC bookmarks omit
        plates 1-151 (PDF pages 2-152) and offsets vary dynamically (+1..+5).
        """
        region_key = region_folder.strip()
        en_range = EN_REGION_PAGE_RANGES.get(region_key)
        vi_range = VI_REGION_PAGE_RANGES.get(region_key)
        region_fallback_used = False

        # 1. Netter EN 8th: region-scoped AND (with synonyms) -> OR (with synonyms) -> global fallback
        en_hits = self.search(
            en_query,
            limit=limit_en,
            classification_filter="atlas_netter_en_8th",
            match_mode="and",
            page_range=en_range,
            expand_en_synonyms=True,
        )
        if not en_hits and len(en_query.split()) > 1:
            en_hits = self.search(
                en_query,
                limit=limit_en,
                classification_filter="atlas_netter_en_8th",
                match_mode="or",
                page_range=en_range,
                expand_en_synonyms=True,
            )
        if not en_hits and en_range is not None:
            region_fallback_used = True
            en_hits = self.search(
                en_query,
                limit=limit_en,
                classification_filter="atlas_netter_en_8th",
                match_mode="or",
                page_range=None,
                expand_en_synonyms=True,
            )

        # 2. Netter VI 5th (2007): TOC bookmarks with abbreviation expansion & deduplication
        # Suppress VI TOC hits for Head & Neck ('Đầu mặt cổ') because embedded TOC omits plates 1-151
        # and unfiltered fallback returns irrelevant plates (e.g., penis, liver, hip).
        is_head_neck = region_key.lower() == "đầu mặt cổ"
        vi_hits: list[dict[str, Any]] = []
        if vi_query.strip() and not is_head_neck:
            seen_vi: set[tuple[str, int]] = set()
            for variant in expand_vi_abbreviations(vi_query):
                for mode in ("and", "or"):
                    if mode == "or" and len(variant.split()) <= 1:
                        continue
                    batch = self.search(
                        variant,
                        limit=limit_vi,
                        classification_filter="atlas_netter_vi_5th_2007",
                        match_mode=mode,
                        page_range=vi_range,
                    )
                    for h in batch:
                        vk = (h["pdf_sha256"], h["page_number"])
                        if vk not in seen_vi:
                            seen_vi.add(vk)
                            vi_hits.append(h)
                            if len(vi_hits) >= limit_vi:
                                break
                    if vi_hits:
                        break
                if len(vi_hits) >= limit_vi:
                    break

        warnings: list[str] = []
        if is_head_neck:
            warnings.append(
                "Netter Vietnamese 5th (2007) embedded TOC omits plates 1-151 (PDF pages 2-152, "
                "Head & Neck); rely on Netter EN 8th page_text hits and never assume a fixed PDF offset."
            )
        elif not vi_hits and vi_query.strip():
            warnings.append(
                f"No Vietnamese TOC bookmark matched query {vi_query!r}; check Netter EN 8th hit first."
            )
        if region_fallback_used:
            warnings.append(
                f"Netter EN 8th region-scoped search ({en_range}) returned 0 hits; expanded to whole atlas."
            )

        return {
            "en_query": en_query,
            "vi_query": vi_query,
            "region_folder": region_folder,
            "en_page_range_used": list(en_range) if (en_range and not region_fallback_used) else None,
            "vi_page_range_used": list(vi_range) if vi_range else None,
            "region_fallback_used": region_fallback_used,
            "en_hits": en_hits,
            "vi_hits": vi_hits,
            "vi_toc_gap_warning": is_head_neck,
            "warnings": warnings,
        }

    def get_page_text(self, pdf_sha256: str, page_number: int) -> str:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT text_content FROM pages_fts WHERE pdf_sha256 = ? AND page_number = ?",
                (pdf_sha256.upper(), page_number),
            ).fetchone()
            return str(row["text_content"]) if row else ""
        finally:
            conn.close()

    def get_stats_summary(self) -> dict[str, Any]:
        if not self.db_path.is_file():
            return {"indexed": False, "db_path": str(self.db_path)}
        conn = self._connect()
        try:
            docs = [dict(r) for r in conn.execute("SELECT * FROM documents ORDER BY priority ASC").fetchall()]
            toc_count = int(conn.execute("SELECT COUNT(*) FROM toc_fts").fetchone()[0])
            page_count = int(conn.execute("SELECT COUNT(*) FROM page_stats").fetchone()[0])
            text_pages = int(
                conn.execute("SELECT COUNT(*) FROM page_stats WHERE char_count >= 20").fetchone()[0]
            )
            return {
                "indexed": True,
                "db_path": str(self.db_path),
                "document_count": len(docs),
                "page_count": page_count,
                "text_page_count": text_pages,
                "toc_entry_count": toc_count,
                "documents": [
                    {
                        "filename": d["filename"],
                        "classification": d["classification"],
                        "priority": d["priority"],
                        "page_count": d["page_count"],
                        "is_scanned_low_text": bool(d["is_scanned_low_text"]),
                        "needs_manual_confirmation": bool(d["needs_manual_confirmation"]),
                    }
                    for d in docs
                ],
            }
        finally:
            conn.close()

    def render_page_on_demand(
        self,
        root: Path,
        pdf_relative_path: str,
        page_number: int,
        dpi: int = 150,
    ) -> Path:
        """Render a single 1-based PDF page to PNG on demand inside atlas_index/rendered_pages."""
        if page_number < 1:
            raise ValueError("page_number must be 1-based (>= 1).")
        pdf_path = root / pdf_relative_path
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        safe_stem = pdf_relative_path.replace("/", "__").replace("\\", "__").replace(" ", "_")
        out_path = self.render_cache_dir / f"{safe_stem}__p{page_number:04d}__dpi{dpi}.png"
        if out_path.is_file():
            return out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(pdf_path))
        try:
            if page_number > doc.page_count:
                raise ValueError(f"Page {page_number} out of range (1..{doc.page_count}) for {pdf_relative_path}.")
            page = doc[page_number - 1]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            tmp = out_path.with_suffix(".tmp.png")
            pix.save(str(tmp))
            tmp.replace(out_path)
            return out_path
        finally:
            doc.close()

    def load_inventory(self) -> dict[str, Any] | None:
        if not self.inventory_path.is_file():
            return None
        return json.loads(self.inventory_path.read_text(encoding="utf-8"))
