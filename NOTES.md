# Decision notes
- **Project name:** MarkVanta. "Mark" reflects the marks-based question generation
  (1/2/3/5 marks with marking points), which sets it apart from a basic "chat with PDF" app.
  Checked for conflicts: no study tool with the same name found; non-commercial portfolio project.
## Project name
- **MarkVanta:** "Mark" reflects the marks-based question generation (1/2/3/5 marks
  with marking points), which sets it apart from a basic "chat with PDF" app.
  Checked for conflicts: no study tool with the same name found. A marketing agency
  with a similar name exists; this is a non-commercial portfolio project and the
  README says it is not affiliated with any company of the same name.
## Day 1
- **pgvector instead of a separate vector database:** one database for users,
  documents, chunks and vectors; simpler to run and lets me use SQL for everything.
- **Vision model for images instead of OCR:** I tested 12 images (printed text,
  handwriting, a Mealy machine state diagram). Text came back in about 4 seconds per
  image, unreadable parts were flagged with [unclear], and the diagram worked well.
- **Model:** gemini-2.5-flash was retired, so I switched to gemini-3.5-flash-lite.
  Model names change, so the model is set in .env, not hardcoded.
- **Database port 5433:** port 5432 was already in use on my machine, so I mapped
  the container to 5433.
- **Secrets:** a real key ended up in .env.example and GitHub secret scanning
  blocked the push. Fixed it, rotated the key, and learned to check git status
  before every commit.
  ## Day 2: PDF text extraction

- **Library:** PyMuPDF. Extracts text page by page and keeps 1-based page numbers,
  so citations match what the user sees in a PDF viewer.
- **Image-only pages:** pages with fewer than 20 words are flagged `needs_vision`
  and will be sent to the Gemini vision model (Day 6). Two of my three test PDFs
  (a UUID-named PDF and "DBS Assignment") returned no text on any page, so they
  are scanned/image-only. (1 per page in one file, 2 per page in the other)
- **Bug found on a real PDF:** the Membrane Computing slides have three cards side
  by side. With line-level sorting (`get_text("text", sort=True)`), lines from
  different cards at the same height were merged into nonsense such as
  "Membranes split the cell into Each region holds a multiset of Rules rewrite...".
- **Fix:** extract by text blocks (`get_text("blocks")`) so each text box stays
  intact, and join blocks with blank lines. This also gives natural paragraph
  boundaries for the chunker. Added a regression test that builds a 3-column PDF
  and checks the sentences stay separate.
- **Cleanup kept light on purpose:** only removes null bytes, repeated spaces,
  extra blank lines, and joins words hyphenated across line breaks. No aggressive
  reflowing, because it breaks code, tables, and bullet lists.
- **Known limitations (Membrane Computing slides):**
  - Tables are flattened: each cell lands on its own line, so row/column
    relationships are lost (pages 6, 9, 11, 12, 15, 16). Affects Q&A on worked
    examples and quiz generation. To compare on Day 6: PyMuPDF find_tables()
    vs vision model with markdown table output.
  - Unicode maths (subscripts, superscripts, Greek letters, arrows) extracts correctly.
  - No page numbers or repeated headers in this deck; small section labels like
    "Cell-like P system" repeat, which is harmless.
  - Title slide has only 22 words, close to the 20-word vision threshold. Slide decks
    have low word counts, so the threshold may need tuning (e.g. flag only when
    words < 20 AND the page has images).
- **Testing:** 6 pytest tests pass (page numbers, blank-page flagging, missing
  file, text cleanup, column regression). PDFs for tests are generated on the fly,
  so no real study material is committed to the repo.

## Day 3: Chunking
- Chunks never cross page boundaries, so each has one correct page number for citations.
- Paragraph-aware packing: whole text blocks are packed up to a size limit; oversized
  paragraphs fall back to sentences, then words. Overlap only within a page.
- Corrected an earlier plan: all-MiniLM-L6-v2 truncates input at 256 tokens, so the
  target is ~150 words, not 500-800 tokens.
- Compared two settings on the Membrane Computing slides: 100/20 gave 23 chunks and
  split 7 worked-example slides in half; 150/30 gave 16 chunks, one per slide.
  Chose 150/30 for slide decks.
- To verify on Day 4: real token counts for maths-heavy chunks.
- **Result on the Membrane Computing slides:** 150/30 gives one chunk per slide with
  correct page numbers. 100/20 splits 7 slides, cutting worked-example tables so the
  second half has no header row.
- **Overlap hurts on flattened tables:** the overlap tail is joined into one line, so
  split table chunks start with an unreadable run of numbers. Overlap helps only on prose.
- **Ideas, not done yet:** prepend the slide title to each chunk; skip overlap on
  table-like text; fix tables at the source with table extraction (Day 6).
## Day 4: Embeddings and storage
- Model: all-MiniLM-L6-v2 (384 dims, reads max 256 tokens), run locally.
- Measured real token counts on the Membrane Computing slides: min 30, avg 133,
  max 194. All 16 chunks fit, so no truncation. Maths text runs at about 1.45
  tokens per word. Kept 150-word chunks.
- Fallback if long chunks appear on other PDFs: BAAI/bge-small-en-v1.5
  (same 384 dims, reads 512 tokens) via EMBEDDING_MODEL in .env.
- Vectors are normalised and sent as text with ::vector. The tsv column is filled at
  insert time for hybrid search later. Inserts are one transaction per document.
- Verified in DBeaver: 16 chunks, page numbers 1-16 match the slides, dims = 384.
- Tests: 22 pass; database tests roll back so they leave no data behind.