# Decision notes
- **Project name:** MarkVanta. "Mark" reflects the marks-based question generation
  (1/2/3/5 marks with marking points), which sets it apart from a basic "chat with PDF" app.
  Checked for conflicts: no study tool with the same name found; non-commercial portfolio project.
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