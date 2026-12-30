# Legal RAG: questions and answers over scanned Indonesian regulations

Ask a question in Indonesian or English and get a short answer that cites the exact article and page. The system reads the printed text **and** the visual marks on the scan: the state emblem, handwritten initials, stamps and signatures. Everything runs on your own computer with open models, with no API key and no GPU.

The sample document is [Perpres 76/2013](https://peraturan.bpk.go.id/Download/262265/Perpres%2076%202013.pdf) on handling public service complaints: 14 scanned pages.

```
$ uv run legalrag ask "Berapa lama batas waktu penyelenggara menyelesaikan pengaduan?"
Penyelenggara wajib menyelesaikan setiap pengaduan paling lambat 60 (enam puluh) hari
sejak berkas pengaduan dinyatakan lengkap. [Pasal 12 ayat (3), hal. 10]
```

![Web demo](docs/demo.png)

**Deliverables:** this repository, and the [production architecture](docs/architecture.md) ([diagram](docs/architecture.png)).

## Set up

You need 8 GB of free memory and an internet connection for the first run. Allow about 6 GB of disk space for option A, or 16 GB for Docker.

### Option A: on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download), make sure Ollama is running, then:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3-vl:4b-instruct
uv sync
uv run legalrag ask "Berapa lama batas waktu penyelenggara menyelesaikan pengaduan?"
```

The sample document is already processed, so you can ask questions straight away. The first question also builds the search index.

For the web demo, run these in two terminals and open <http://localhost:8501>:

```bash
uv run legalrag serve
uv run streamlit run app/demo.py
```

The API documentation is at <http://localhost:8000/docs>.

### Option B: Docker

```bash
docker compose up --build
```

The first start downloads about 8 GB: the Ollama image and the models. When `docker compose ps -a` shows `demo` as up, open <http://localhost:8501>. The API is at <http://localhost:8000/docs>. If you have been running option A, stop its API and demo first, because the ports are the same.

### Logs

The API logs each step of every question: what search found, the model's draft, the result of the second check, and why an answer was declined. Lines of the same question share a tag such as `[3fa1c2]`.

```bash
docker compose logs -f api                      # Docker; Ctrl+C stops watching, not the app
docker compose logs --no-log-prefix api > api.log   # save to a file
```

Without Docker, the logs appear in the terminal running `legalrag serve`. They include the text of questions, so set `LEGALRAG_LOG_LEVEL=WARNING` if questions may be sensitive; warnings can still contain parts of an answer. `docker compose down` deletes the logs, while `docker compose stop` keeps them.

## Test

```bash
uv run pytest                              # unit tests, seconds, no models needed
uv run legalrag eval --part ocr            # OCR accuracy, seconds, no models needed
uv run legalrag eval --part retrieval      # search quality, about a minute
uv run legalrag eval --part answers        # 32 questions end to end, about 25 minutes on a CPU
uv run legalrag eval --part answers --questions holdout   # the 15 fresh questions
```

To repeat the document processing from the PDF, or add another scanned regulation:

```bash
uv run legalrag ingest data/perpres-76-2013.pdf      # about 2 minutes
uv run legalrag ingest path/to/other.pdf
uv run legalrag ask "..." --doc other
```

Questions worth trying:

| Question | What it shows |
|---|---|
| Berapa lama batas waktu penyelenggara menyelesaikan pengaduan? | A fact with its article and page |
| Gambar apa yang terlihat pada stempel di halaman terakhir? | Needs the image on page 14, so it takes 2 to 3 minutes |
| How many days does a provider have to resolve a complaint? | English question, Indonesian source |
| Berapa denda bagi penyelenggara yang terlambat menyelesaikan pengaduan? | Not in the document, so it should decline |

## How it works

```mermaid
flowchart LR
  pdf[Scanned PDF] --> ocr["OCR<br/>text + positions"] --> parse["Clean and split<br/>by Pasal and ayat"] --> idx[("Qdrant<br/>dense + BM25")]
  pdf --> marks["Find non-text marks"] --> vlm["Vision model<br/>describes each one"] --> idx
  q[Question] --> search["Hybrid search"]
  idx --> search --> gen["Vision model answers<br/>from text + image crop"] --> check["Check quotes,<br/>then support"] --> a[Answer]
```

| Step | Choice | Reason |
|---|---|---|
| OCR | RapidOCR: PP-OCRv6 small finds the lines, PP-OCRv5 Latin reads them | Fast on CPU, and gives a position and confidence for each line |
| Finding marks | Ink left after removing OCR text | No training needed. Repeated marks, like the emblem on every page, are described once. |
| Splitting | By Pasal and ayat, joined across page breaks | Lawyers cite articles, so answers should too |
| Search | `qwen3-embedding:0.6b` + BM25, plus direct lookup when a question names a Pasal | Meaning and exact terms both matter in legal text |
| Descriptions and answers | `qwen3-vl:4b-instruct` | One small open model handles both images and text |

Three choices I would point out:

- **The PDF's hidden text layer is ignored.** It looks usable but has errors ("clisebut" for "disebut", "Rcpublik"), so the pages are read again from the images.
- **OCR text is never "corrected" by a language model.** A silently changed number in a law is worse than a visible typo. Doubtful lines are reported as warnings instead.
- **Answers are checked before they are shown.** The model must quote its evidence. Code confirms that the quote is in the source, and the model then checks separately that the source supports the answer. If either fails, the answer is withheld and the related articles are listed instead.

## Results

Measured on a laptop: Intel i7-1185G7, 4 cores, 32 GB memory, no GPU.

**Reading the scan**, compared with three pages transcribed from the images. Errors are the share of wrong characters:

| Page | PDF's hidden text | This system |
|---|---|---|
| 4 | 1.42% | **0.39%** |
| 8 | 2.37% | **0.47%** |
| 14 (stamp and signatures) | 8.75% | **0.34%** |

**Finding the right article**, 28 questions:

| Search | Right article in the top 4 | Right article first |
|---|---|---|
| Keywords only (BM25) | 75% | 61% |
| Meaning only (dense) | 82% | **79%** |
| **Both (used here)** | **93%** | 71% |
| Both, without the visual items | 82% | 61% |

**Full answers:**

| | Development set (32) | Fresh set (15) |
|---|---|---|
| Correct | 26 (81%) | 13 (87%) |
| Wrong or incomplete answer shown | **0** | 1 |
| Declined although the answer exists | 6 | 1 |
| Correctly declined, not in the document | 4 of 4 | 3 of 3 |
| Median time per question | 37 s | 36 s |

I used the development set to find and fix problems, so its score is optimistic. The fresh set was written before the final version and was not used for tuning. With 15 questions, one answer moves its score by 7 points, so read it as a rough check. After that run I changed only how declined answers are worded, how the question's language is detected (one English question was answered in Indonesian), and how titles are stored. Every answer is saved in `eval/results/`.

I also asked 10 questions through the web demo, 5 of them in neither set. Nine were handled correctly. One was declined although the answer exists: the draft wrongly added page 14 to the pages with initials, and the second check caught it.

What the evaluation changed:

- **A confident wrong answer turned out to be a retrieval bug.** The system said a complaint must be resolved within 30 days. That is the limit for *filing* one; resolving takes up to 60. The 60-day paragraph had never reached the model, so now short articles are always passed whole.
- **A second check removed the remaining false answers from the development set.** Before it, the system claimed that the President's handwritten signature is visible, though the page only has a printed "ttd.". Now the model re-reads the cited text and withholds an answer it does not support. The cost is about 9 seconds and some good answers declined, which I think is the right trade for legal text.
- **One idea was removed.** Making each list item searchable by itself lowered the top-4 score from 93% to 88%.

Known failures:

- **Wording matters.** "Berapa lama batas waktu penyelenggara menyelesaikan pengaduan?" is answered, but the shorter "Berapa lama batas waktu penyelesaian pengaduan?" is declined: the model mentions the filing limit as well, and the second check rejects the mix. The right article is still listed.
- "Apakah pengadu dikenai biaya?" is declined: search does not connect "dikenai biaya" with "tidak memungut biaya" in Pasal 13.
- "Dari mana pengelola pengaduan berasal?" gets a wrong answer from Pasal 20 instead of Pasal 7, and the second check misses it.
- "Siapa yang menandatangani salinan dokumen ini?" is sometimes declined, because the model names the office and the person together as the signer.

## Limits

- **One 14-page document is a small test.** With 72 searchable passages, finding the right one is much easier than in a large collection. These scores do not predict performance there.
- **The reference answers and page transcriptions were drafted with AI** from the scans and have not been fully checked by hand. If you find a mistake in `eval/`, the scores change with it.
- **The document has no charts or tables**, so those are untested. Such figures would be found and described, but not read cell by cell.
- **The structure rules expect the usual BAB / Pasal / ayat layout.** Missing or out-of-order articles produce a warning.
- **It does not know whether a law is still in force.**
- **No login or permissions.** The API is for local use; see the production design.

## Project layout

```
src/legalrag/   the pipeline: ocr, visual, structure, ingest, index, answer, evaluate, api, cli
app/demo.py     web demo
eval/           questions, reference transcriptions, results
tests/          unit tests
data/           sample PDF and its processed output
docs/           production architecture
```

Settings are in `src/legalrag/config.py` and can be changed through `.env`; see `.env.example`.

Built with help from Claude Code, as the brief allows.
