"""pdf_quiz_generator — PDF dispense → JSON quiz PegasoQuiz (con immagini).

Flusso completo
───────────────
1.  pdfminer  : estrae il testo pagina per pagina
2.  pypdf+PIL : estrae le immagini pagina per pagina (JPEG/PNG/etc.)
3.  chunking  : raggruppa testo e immagini in chunk per capitolo
4.  salvataggio immagini: ogni immagine estratta viene salvata in
       <pdf_stem>_images/<slug_capitolo>_N.png
    e il suo percorso assoluto (file://) viene memorizzato nel chunk
5.  modello OpenAI configurato (vision): per ogni chunk costruisce un messaggio multimodale
    (testo + immagini in base64 "detail:low") e chiede domande JSON
6.  validazione: scarta item malformati
7.  image_url assignment: ogni domanda generata riceve il campo image_url
    con il file:// dell'immagine a cui si riferisce (vuoto se nessuna)
8.  load_from_payload() + _cache_current_as_base()
    → da qui in poi tutto il flusso PegasoQuiz è invariato

Formato JSON prodotto (compatibile con _normalize_item esistente):
    {
      "question":    "...",
      "chapter":     "Capitolo 3",
      "choices":     [{"text": "...", "correct": false}, ...],
      "explanation": "...",
      "image_url":   "file:///Users/mario/Anatomia_images/cap3_0.png"
                     ← "" se la domanda non ha immagine
    }

Modifiche necessarie ai file esistenti
───────────────────────────────────────
  quiznova_backend.py   → +1 campo QuizItem  (image_url: str = "")
                        → _normalize_item legge image_url
                        → _as_raw_question  passa image_url
                        → current_quiz_payload passa image_url
                        → correct_all detail passa image_url
                        → +1 metodo load_from_pdf()
  main_quiznova.py      → +1 worker  LoadPdfWorker
                        → +1 slot    loadFromPdf()
  Main.qml              → Image{} nella quiz card  (quiz attivo)
                        → Image{} nella quiz card  (correzione)
                        → Image{} nello snapshot dialog
                        → FileDialog pdfFileDialog
                        → FancyButton "PDF → Quiz"

I diff esatti si trovano in fondo a questo file.

Dipendenze (già tutte presenti):
  pdfminer.six, pypdf, Pillow
"""
from __future__ import annotations

import base64
import json
import logging
import difflib
import os
import random
import re
import time
import shutil
import urllib.request
import urllib.error
import urllib.parse
from io import BytesIO
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_config import get_model, prompt_search_paths

if TYPE_CHECKING:
    from quiznova_backend import QuizNovaBackend

logger = logging.getLogger("quiznova.pdf_gen")

# ── Costanti ──────────────────────────────────────────────────────────────────

OPENAI_ENDPOINT      = "https://api.openai.com/v1/chat/completions"
TEMPERATURE          = 0.3
MAX_TOKENS           = 4096  # aumentato da 2200: evita troncamento JSON su chunk lunghi
QUESTIONS_PER_CHUNK  = 6     # fallback: domande per chunk
MAX_CHUNK_CHARS      = 4000   # caratteri max inviati all'LLM per chunk
MAX_PAGES_PER_CHUNK  = 10     # pagine max per chunk: evita capitoli enormi su PDF senza intestazioni
MAX_QUESTIONS_PER_PDF = 9999   # tetto di sicurezza (nessun limite pratico)
QUESTIONS_PER_PAGE    = 3      # budget domande calcolato in base al numero di pagine

# Limiti per modalità quick-check (se richiesta da UI)
PDF_QUICK_MAX_PAGES = 3
PDF_QUICK_MAX_CHUNKS = 3
PDF_QUICK_MAX_QUESTIONS = 12
MAX_IMAGES_PER_CHUNK = 2      # immagini max per chiamata API (costo)
MAX_IMAGE_SIDE_PX    = 640    # resize: lato lungo max prima dell'invio
MIN_IMAGE_SIDE_PX    = 80     # scarta immagini più piccole (icone/decorazioni)
HEADING_FONT_SIZE    = 13.5   # pt: soglia font per riconoscere intestazioni

# Keywords nella domanda che suggeriscono un riferimento visivo
_VISUAL_KW = re.compile(
    r"\b(figura|immagine|grafico|schema|diagramma|tabella|illustrazione"
    r"|foto|fotografia|disegno|mostra|raffigura|rappresenta)\b",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(r"\b(placeholder|lorem ipsum|lorem|ipsum|dummy|xxx|todo|tbd)\b|\[\.\.\.\]", re.IGNORECASE)
_LOW_SIGNAL_RE = re.compile(r"\b(quale immagine|figura seguente|in figura|nell'immagine|diagramma seguente|tabella seguente|si osserva|placeholder)\b", re.IGNORECASE)

# Pattern testuale per intestazioni di capitolo
_HEADING_RE = re.compile(
    r"^(cap(itolo)?|lezione|modulo|sezione|parte|unit[aà]|argomento"
    r"|chapter|lecture|topic)\s*[\d.IVXivx]+",
    re.IGNORECASE,
)


# ═════════════════════════════════════════════════════════════════════════════
# FASE 1 — estrazione testo per pagina
# ═════════════════════════════════════════════════════════════════════════════

def _char_max_fontsize(el: Any) -> float:
    # Legacy stub: with pypdf text extraction we no longer depend on pdfminer layout objects.
    return 0.0


def _extract_text_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Ritorna [(page_index_0based, testo_pagina), ...] usando pypdf (bundle-safe)."""
    from pypdf import PdfReader

    pages: list[tuple[int, str]] = []
    try:
        reader = PdfReader(pdf_path)
        for pnum, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            txt = txt.replace("\r", "").strip()
            pages.append((pnum, txt))
    except Exception as e:
        raise RuntimeError(f"Errore estrazione testo: {e}") from e
    return pages


# ═════════════════════════════════════════════════════════════════════════════
# FASE 2 — estrazione immagini per pagina
# ═════════════════════════════════════════════════════════════════════════════

def _extract_image_pages(pdf_path: str, progress_cb=None) -> dict[int, list[bytes]]:
    """Ritorna {page_index: [png_bytes, ...]} per le immagini significative."""
    result: dict[int, list[bytes]] = {}
    try:
        from pypdf import PdfReader
        from PIL import Image

        reader = PdfReader(pdf_path)
        total_pages = len(reader.pages)
        for pnum, page in enumerate(reader.pages):
            if callable(progress_cb):
                try:
                    progress_cb(f"PDF: estrazione immagini pagina {pnum + 1}/{total_pages}…")
                except Exception:
                    pass
            page_imgs: list[bytes] = []
            try:
                for img_obj in page.images:
                    try:
                        pil: Image.Image = img_obj.image
                        if pil is None:
                            continue
                        w, h = pil.size
                        if w < MIN_IMAGE_SIDE_PX or h < MIN_IMAGE_SIDE_PX:
                            continue                     # scarta icone
                        if max(w, h) > MAX_IMAGE_SIDE_PX:
                            ratio = MAX_IMAGE_SIDE_PX / max(w, h)
                            pil = pil.resize(
                                (int(w * ratio), int(h * ratio)), Image.LANCZOS)
                        if pil.mode not in ("RGB", "L"):
                            pil = pil.convert("RGB")
                        buf = BytesIO()
                        pil.save(buf, format="PNG", optimize=True)
                        page_imgs.append(buf.getvalue())
                    except Exception:
                        continue
            except Exception:
                continue
            if page_imgs:
                result[pnum] = page_imgs
    except Exception as e:
        logger.warning("Estrazione immagini fallita (%s) — continuo solo testo", e)
    return result


# ═════════════════════════════════════════════════════════════════════════════
# FASE 3 — chunking testo + immagini per capitolo
# ═════════════════════════════════════════════════════════════════════════════

def _build_chunks(
    text_pages: list[tuple[int, str]],
    image_pages: dict[int, list[bytes]],
) -> list[dict[str, Any]]:
    """Ritorna lista di chunk:
       {"chapter": str, "text": str, "raw_images": [png_bytes, ...]}

    Strategia di suddivisione (in ordine di priorità):
      1. Nuova intestazione di capitolo rilevata → flush e nuovo chunk.
      2. Chunk corrente supera MAX_PAGES_PER_CHUNK pagine → flush forzato,
         anche senza intestazione. Evita chunk enormi su PDF privi di indice.
      3. Chunk corrente supera MAX_CHUNK_CHARS caratteri → split per paragrafi.
    """
    chunks: list[dict[str, Any]] = []
    cur_chapter = "Generale"
    cur_lines:  list[str] = []
    cur_images: list[bytes] = []
    cur_pages:  int = 0

    def _flush() -> None:
        nonlocal cur_lines, cur_images, cur_pages
        body = "\n".join(cur_lines).strip()
        if body or cur_images:
            chunks.append({
                "chapter":    cur_chapter,
                "text":       body,
                "raw_images": list(cur_images),
            })
        cur_lines  = []
        cur_images = []
        cur_pages  = 0

    for pnum, page_text in text_pages:
        for img_bytes in image_pages.get(pnum, []):
            if len(cur_images) < MAX_IMAGES_PER_CHUNK:
                cur_images.append(img_bytes)

        new_heading: str | None = None
        page_lines: list[str] = []

        for line in page_text.splitlines():
            line = line.strip()
            if not line:
                continue
            clean = re.sub(r"\s+", " ", line)
            is_h  = (bool(_HEADING_RE.match(clean))
                     or _char_max_fontsize_line(line) >= HEADING_FONT_SIZE)
            if is_h and len(clean) <= 120:
                if new_heading is None:
                    new_heading = clean
            else:
                page_lines.append(line)

        if new_heading is not None:
            # Nuova intestazione: flush e cambia capitolo
            _flush()
            cur_chapter = new_heading
        elif cur_pages >= MAX_PAGES_PER_CHUNK and cur_lines:
            # Troppo lungo senza intestazione: flush forzato
            _flush()

        cur_lines.extend(page_lines)
        cur_pages += 1

    _flush()

    if not chunks:
        raise RuntimeError(
            "Nessun testo estraibile dal PDF. "
            "I PDF scansionati richiedono OCR preventivo."
        )

    # Dividi chunk ancora troppo lunghi per caratteri (split per paragrafi)
    final: list[dict[str, Any]] = []
    for chunk in chunks:
        text = chunk["text"]
        if len(text) <= MAX_CHUNK_CHARS:
            final.append(chunk)
            continue
        paras = re.split(r"\n{2,}", text)
        part, part_len, idx = [], 0, 1
        imgs_used = False
        for para in paras:
            if part_len + len(para) > MAX_CHUNK_CHARS and part:
                label = (f"{chunk['chapter']} (parte {idx})"
                         if idx > 1 else chunk["chapter"])
                final.append({
                    "chapter":    label,
                    "text":       "\n\n".join(part),
                    "raw_images": chunk["raw_images"] if not imgs_used else [],
                })
                imgs_used = True
                idx += 1
                part, part_len = [], 0
            part.append(para)
            part_len += len(para)
        if part:
            label = (f"{chunk['chapter']} (parte {idx})"
                     if idx > 1 else chunk["chapter"])
            final.append({
                "chapter":    label,
                "text":       "\n\n".join(part),
                "raw_images": chunk["raw_images"] if not imgs_used else [],
            })

    return final


def _char_max_fontsize_line(line: str) -> float:
    """Fallback: stima la font size da un singolo testo senza layout object."""
    return 0.0   # usato solo come fallback nel chunking puro-testo


def _build_image_only_chunks(
    image_pages: dict[int, list[bytes]],
) -> list[dict[str, Any]]:
    """Fallback OCR-vision: costruisce chunk per pagina quando il PDF non ha testo estraibile."""
    chunks: list[dict[str, Any]] = []
    for pnum in sorted(image_pages.keys()):
        imgs = image_pages.get(pnum, [])[:MAX_IMAGES_PER_CHUNK]
        if not imgs:
            continue
        chunks.append(
            {
                "chapter": f"Pagina {pnum + 1}",
                "text": (
                    "Documento scansionato senza testo estraibile. "
                    "Ricava i concetti didattici direttamente dalle immagini della pagina."
                ),
                "raw_images": imgs,
            }
        )
    return chunks


# ═════════════════════════════════════════════════════════════════════════════
# FASE 4 — salvataggio immagini su disco
# ═════════════════════════════════════════════════════════════════════════════

def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower())
    return s.strip("_")[:40] or "chunk"


def _save_chunk_images(
    raw_images: list[bytes],
    images_dir: Path,
    chapter_slug: str,
) -> list[str]:
    """Salva PNG su disco, ritorna lista di URI file://."""
    images_dir.mkdir(parents=True, exist_ok=True)
    uris: list[str] = []
    for i, png in enumerate(raw_images):
        out = images_dir / f"{chapter_slug}_{i}.png"
        try:
            out.write_bytes(png)
            uris.append(out.resolve().as_uri())
        except Exception as e:
            logger.warning("Impossibile salvare immagine %s: %s", out.name, e)
    return uris


# ═════════════════════════════════════════════════════════════════════════════
# FASE 5 — chiamata al modello OpenAI configurato (testo + vision)
# ═════════════════════════════════════════════════════════════════════════════

# ── Prompt: caricamento da file esterno con fallback inline ───────────────────
#
# Percorso ricercato (in ordine):
#   1. $QUIZNOVA_PROMPT_FILE  (variabile d'ambiente, percorso assoluto)
#   2. ~/.quiznova/prompts.toml
#   3. <directory di questo file>/prompts.toml
#
# Formato prompts.toml:
#   [quiz]
#   system = "..."
#   user   = "..."   # usa {n}, {chapter}, {image_uris_list}, {text} come placeholder
#
# Se il file non esiste o è malformato, vengono usati i prompt inline qui sotto.

_PROMPT_SEARCH_PATHS: list[Path] = prompt_search_paths()

_FALLBACK_SYSTEM_PROMPT = (
    "Sei un professore universitario che prepara esami scritti di alto livello. "
    "Il tuo obiettivo è verificare la comprensione profonda, non la memoria meccanica. "
    "Rispondi SOLO con un array JSON valido, zero testo fuori dall'array."
)

_FALLBACK_USER_PROMPT = """\
Dal materiale seguente genera esattamente {n} domande a risposta multipla in italiano.

═══ QUALITÀ DELLE DOMANDE ═══

Tipologie preferite (varia tra di esse):
- Applicazione: "In quale situazione X è preferibile a Y?"
- Meccanismo: "Perché il parametro X influenza Y in questo modo?"
- Confronto: "Qual è la differenza fondamentale tra X e Y?"
- Conseguenza: "Se X aumenta, cosa succede a Y e perché?"
- Eccezione: "In quale condizione la regola X non vale?"
Evita domande puramente definitorie ("Cos'è X?") a meno che la definizione sia non ovvia.

═══ QUALITÀ DEI DISTRATTORI ═══

I 3 distrattori devono essere:
- Plausibili: usano la terminologia corretta del dominio e sembrano ragionevoli
- Specifici: mai risposte generiche come "Nessuna delle precedenti", "Dipende dal contesto",
  "Non è rilevante", "Aumenta la complessità", "Riduce le prestazioni" senza dettaglio
- Differenziati tra loro: non varianti della stessa idea sbagliata
- Ancorati al testo: idealmente confondono concetti che appaiono nello stesso paragrafo
  (errori classici che uno studente potrebbe fare leggendo superficialmente)

Esempi di distrattori VIETATI (troppo facili o generici):
  ✗ "Nessuna delle precedenti"   ✗ "Non è rilevante"   ✗ "Dipende"
  ✗ "Aumenta il costo"          ✗ "Migliora le prestazioni"   ✗ "Estetica"

═══ REGOLE FORMALI ═══

- Esattamente 4 scelte; le scelte NON devono contenere tag o marcatori
- "correct_index" è l'indice (0–3) della scelta corretta
- Varia la posizione della risposta corretta: non sempre 0, non sempre ultima
- Domande su concetti DIVERSI, nessuna ripetizione
- Domande testuali e autosufficienti (no riferimenti a figure/grafici/tabelle)
- Vietato usare placeholder (es. "Lorem ipsum", "[...]")
- chapter: "{chapter}" — image_url: sempre ""
- L'explanation (2-3 frasi) deve spiegare perché la scelta corretta è giusta
  E brevemente perché almeno uno dei distrattori principali è sbagliato

FORMATO — array JSON puro, NIENTE markdown, NIENTE testo fuori:
[
  {{
    "question":      "Domanda articolata che richiede ragionamento?",
    "chapter":       "{chapter}",
    "image_url":     "",
    "correct_index": 2,
    "choices": [
      "Distrattore plausibile che confonde concetto A con B",
      "Distrattore plausibile che inverte causa ed effetto",
      "Risposta corretta con terminologia precisa",
      "Distrattore plausibile che generalizza troppo"
    ],
    "explanation": "La risposta corretta è C perché [meccanismo specifico]. Il distrattore A è errato perché [motivo preciso]."
  }}
]

PERCORSI IMMAGINI DISPONIBILI PER QUESTO CAPITOLO:
{image_uris_list}

TESTO:
{text}"""


def _load_prompts() -> tuple[str, str]:
    """Carica system e user prompt da file TOML esterno.

    Cerca in ordine: $QUIZNOVA_PROMPT_FILE → ~/.quiznova/prompts.toml
    → <dir modulo>/prompts.toml.  Se nessun file è trovato o è malformato,
    restituisce i prompt inline (_FALLBACK_*).

    Returns:
        (system_prompt, user_prompt)
    """
    for path in _PROMPT_SEARCH_PATHS:
        if not path.exists():
            continue
        try:
            import tomllib  # Python 3.11+
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                logger.warning(
                    "prompts.toml trovato in %s ma tomllib/tomli non disponibile "
                    "(richiede Python 3.11+ o pip install tomli). Uso prompt inline.",
                    path,
                )
                return _FALLBACK_SYSTEM_PROMPT, _FALLBACK_USER_PROMPT

        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            section = data.get("quiz", {})
            system = str(section.get("system", "")).strip()
            user   = str(section.get("user",   "")).strip()
            if not system or not user:
                logger.warning(
                    "prompts.toml in %s: sezione [quiz] incompleta (system=%s, user=%s). "
                    "Uso prompt inline.",
                    path, bool(system), bool(user),
                )
                return _FALLBACK_SYSTEM_PROMPT, _FALLBACK_USER_PROMPT
            logger.info("Prompt caricati da %s", path)
            return system, user
        except Exception as e:
            logger.warning("Errore lettura prompts.toml (%s): %s. Uso prompt inline.", path, e)
            return _FALLBACK_SYSTEM_PROMPT, _FALLBACK_USER_PROMPT

    logger.debug("Nessun prompts.toml trovato — uso prompt inline.")
    return _FALLBACK_SYSTEM_PROMPT, _FALLBACK_USER_PROMPT


_SYSTEM_PROMPT, _USER_PROMPT = _load_prompts()


# Codici HTTP OpenAI considerati transienti (meritano retry)
_OPENAI_TRANSIENT_CODES = {"429", "500", "502", "503", "504"}

_OPENAI_MAX_RETRIES = 3          # tentativi totali (incluso il primo)
_OPENAI_RETRY_BASE_DELAY = 2.0   # secondi base per backoff esponenziale


def _call_openai_with_retry(
    api_key: str,
    chapter: str,
    text: str,
    image_uris: list[str],
    n: int,
    urlopen_fn: Any,
) -> list[dict[str, Any]]:
    """Wrapper con retry e backoff esponenziale attorno a ``_call_openai``.

    Riprova solo su errori transienti (429, 5xx).  Gli errori permanenti
    (401, 400, risposta malformata, rete non disponibile) vengono rilanciati
    immediatamente senza ulteriori tentativi.
    """
    last_exc: Exception | None = None
    for attempt in range(_OPENAI_MAX_RETRIES):
        try:
            return _call_openai(api_key, chapter, text, image_uris, n, urlopen_fn)
        except RuntimeError as e:
            err_str = str(e)
            is_transient = any(f"OpenAI {code}" in err_str for code in _OPENAI_TRANSIENT_CODES)
            if not is_transient:
                raise
            last_exc = e
            if attempt < _OPENAI_MAX_RETRIES - 1:
                delay = _OPENAI_RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0.0, 1.0)
                logger.warning(
                    "OpenAI errore transiente (tentativo %d/%d) per chunk '%s': %s — "
                    "attendo %.1fs prima di riprovare",
                    attempt + 1, _OPENAI_MAX_RETRIES, chapter, e, delay,
                )
                time.sleep(delay)

    raise RuntimeError(
        f"OpenAI: {_OPENAI_MAX_RETRIES} tentativi falliti per chunk '{chapter}': {last_exc}"
    )


def _parse_json_response(raw: str, chapter: str = "") -> list[dict[str, Any]]:
    """Parsifica la risposta JSON di OpenAI con recovery robusto.

    Gestisce tre casi di risposta malformata:
      1. JSON valido → parse diretto.
      2. JSON troncato nel mezzo di un oggetto → recupera gli oggetti
         completi già presenti nell'array prima del troncamento.
      3. JSON con array parziale ma senza ] finale → aggiunge la
         chiusura e riprova.

    In tutti i casi di troncamento restituisce le domande già complete
    invece di scartare l'intero chunk.
    """
    # Caso 1: JSON valido
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        # Se OpenAI ha restituito un oggetto singolo invece di un array
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass

    # Estrai il sottostringa che inizia con '['
    start = raw.find("[")
    if start == -1:
        # Nessun array trovato: prova a interpretare come oggetto singolo
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            pass
        raise RuntimeError(f"JSON non trovato nella risposta per chunk '{chapter}'")

    raw_arr = raw[start:]

    # Caso 2: array completo ma con testo extra dopo ']'
    end = raw_arr.rfind("]")
    if end != -1:
        try:
            result = json.loads(raw_arr[: end + 1])
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # Caso 3: array troncato — recupera oggetti completi uno a uno
    # Strategia: scansiona cercando oggetti { } bilanciati dall'inizio dell'array
    recovered: list[dict[str, Any]] = []
    depth = 0
    in_string = False
    escape_next = False
    obj_start: int | None = None

    for i, ch in enumerate(raw_arr):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                candidate = raw_arr[obj_start : i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        recovered.append(obj)
                except json.JSONDecodeError:
                    pass
                obj_start = None

    if recovered:
        logger.warning(
            "JSON troncato per chunk '%s': recuperate %d domande complete su risposta parziale.",
            chapter, len(recovered),
        )
        return recovered

    raise RuntimeError(
        f"Impossibile recuperare JSON valido dalla risposta per chunk '{chapter}'. "
        f"Anteprima: {raw[:200]}"
    )


def _call_openai(
    api_key: str,
    chapter: str,
    text: str,
    image_uris: list[str],
    n: int,
    urlopen_fn: Any,
) -> list[dict[str, Any]]:
    uris_list = "\n".join(image_uris) if image_uris else "(nessuna)"
    prompt = _USER_PROMPT.format(
        n=n, chapter=chapter,
        text=text[:MAX_CHUNK_CHARS],
        image_uris_list=uris_list,
    )

    # Se ci sono immagini, inviale solo per supporto interno (output resta senza image_url).
    if image_uris:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for uri in image_uris:
            try:
                png = Path(urllib.request.url2pathname(urllib.parse.urlsplit(uri).path)).read_bytes()
                b64 = base64.b64encode(png).decode()
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": "low",
                    },
                })
            except Exception as e:
                logger.debug("Impossibile leggere immagine per API: %s", e)
    else:
        user_content = prompt  # type: ignore[assignment]

    payload = {
        "model":       get_model("quiz_model"),
        "temperature": TEMPERATURE,
        "max_completion_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
    }

    req = urllib.request.Request(
        OPENAI_ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        },
        method="POST",
    )
    try:
        with urlopen_fn(req, timeout=90) as r:
            obj = json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            msg = json.loads(body).get("error", {}).get("message", body)
        except Exception:
            msg = body
        raise RuntimeError(f"OpenAI {e.code}: {msg}") from e
    except Exception as e:
        raise RuntimeError(f"Rete OpenAI: {e}") from e

    raw = (
        ((obj.get("choices") or [{}])[0].get("message") or {})
        .get("content", "")
        .strip()
    )
    if not raw:
        raise RuntimeError("Risposta OpenAI vuota")

    # Controlla finish_reason: "length" = risposta troncata per MAX_TOKENS
    finish_reason = (
        ((obj.get("choices") or [{}])[0]).get("finish_reason", "")
    )
    if finish_reason == "length":
        logger.warning(
            "OpenAI ha troncato la risposta per il chunk '%s' (finish_reason=length). "
            "Tento recovery parziale del JSON.",
            chapter,
        )

    # Rimuove eventuale fence markdown ```json … ```
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()

    items = _parse_json_response(raw, chapter)
    if not isinstance(items, list):
        raise RuntimeError(f"Risposta non è un array (tipo: {type(items).__name__})")
    return items


# ═════════════════════════════════════════════════════════════════════════════
# FASE 6 — validazione e arricchimento image_url
# ═════════════════════════════════════════════════════════════════════════════

def _normalize_question_text(q: str) -> str:
    q = (q or "").strip().lower()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[^a-z0-9àèéìíîòóùúçñ ]+", "", q)
    return q


def _is_near_duplicate_question(question: str, seen_norm: set[str]) -> bool:
    nq = _normalize_question_text(question)
    if not nq:
        return True
    if nq in seen_norm:
        return True
    for prev in seen_norm:
        if abs(len(prev) - len(nq)) > 30:
            continue
        if difflib.SequenceMatcher(None, prev, nq).ratio() >= 0.9:
            return True
    return False


def _has_text_overlap(question: str, source_text: str) -> bool:
    src = _normalize_question_text(source_text)
    qn = _normalize_question_text(question)
    if not src or not qn:
        return False
    q_tokens = [t for t in qn.split() if len(t) >= 5]
    if not q_tokens:
        return True
    hits = sum(1 for t in set(q_tokens) if t in src)
    # Richiede almeno un ancoraggio lessicale al contenuto sorgente.
    return hits >= 1


def _validate_and_enrich(
    raw: Any,
    image_uris: list[str],
) -> dict[str, Any] | None:
    """Valida l'item e assegna image_url se mancante ma implicito.

    Ordine di priorità per determinare la risposta corretta:
      1. Campo ``correct_index`` (intero 0-3) — nuovo formato prompt
      2. Marker ``§§§[OK]`` inline nelle scelte — formato legacy / fallback
      3. Campi alternativi ``correctIndex`` / ``answerIndex``
    """
    if not isinstance(raw, dict):
        return None
    question = str(raw.get("question") or "").strip()
    if not question:
        return None
    # Niente domande dipendenti da immagini o placeholder.
    if _VISUAL_KW.search(question):
        return None
    if _PLACEHOLDER_RE.search(question):
        return None
    if _LOW_SIGNAL_RE.search(question):
        return None

    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) < 2:
        return None

    parsed_choices: list[str] = []
    marker_correct_idx: int | None = None  # da §§§[OK] inline
    seen_choice = set()

    for i, c in enumerate(choices):
        is_ok = False
        if isinstance(c, dict):
            txt = str(c.get("text", c.get("label", c.get("value", c.get("answer", c.get("risposta", ""))))) or "").strip()
            is_ok = bool(c.get("correct", c.get("isCorrect", c.get("ok", False))))
        else:
            txt = str(c or "").strip()

        if re.search(r"§§§\s*\[OK\]", txt, re.IGNORECASE) or re.search(r"\[OK\]", txt, re.IGNORECASE):
            is_ok = True
        txt = re.sub(r"§§§\s*\[OK\]", "", txt, flags=re.IGNORECASE).strip()
        txt = re.sub(r"\[OK\]", "", txt, flags=re.IGNORECASE).strip()

        if not txt:
            return None
        if _PLACEHOLDER_RE.search(txt):
            return None
        key = txt.lower()
        if key in seen_choice:
            return None
        seen_choice.add(key)
        parsed_choices.append(txt)

        if is_ok:
            if marker_correct_idx is not None:
                return None  # piu di un §§§[OK]: item malformato
            marker_correct_idx = i

    # Scarta domande con distrattori generici/invalidi vietati dal prompt.
    # Vengono controllati solo i distrattori (non la risposta corretta), che
    # verranno determinati dopo. Per ora controlliamo tutti: se la risposta
    # corretta fosse una di queste stringhe la domanda sarebbe comunque scadente.
    _WEAK_DISTRACTOR_RE = re.compile(
        r"\b(nessuna delle (precedenti|opzioni|risposte)|non [èe] rilevante"
        r"|dipende dal contesto|rende il sensore pi[uù] estetico"
        r"|non ha alcun (impatto|effetto)|estetica|aumenta il costo"
        r"|migliora le prestazioni|riduce le prestazioni)\b",
        re.IGNORECASE,
    )
    for ch in parsed_choices:
        if _WEAK_DISTRACTOR_RE.search(ch):
            logger.debug("Scartata domanda con distrattore generico: '%s…'", question[:50])
            return None
    correct_idx: int | None = None

    # 1. Campo esplicito correct_index dal prompt
    ci_field = raw.get("correct_index", raw.get("correctIndex", raw.get("answerIndex", raw.get("risposta_corretta"))))
    ci_from_field: int | None = None
    if ci_field is not None:
        try:
            ci_int = int(ci_field)
            if 0 <= ci_int < len(parsed_choices):
                ci_from_field = ci_int
        except (TypeError, ValueError):
            pass

    # 2. Marker §§§[OK] inline
    ci_from_marker = marker_correct_idx  # None se assente

    # 3. Lettera citata nell'explanation ("risposta corretta è A/B/C/D")
    explanation = str(raw.get("explanation") or "").strip()
    ci_from_expl: int | None = None
    _letter_map = {"a": 0, "b": 1, "c": 2, "d": 3}
    _expl_letter_re = re.compile(
        r"risposta\s+corretta\s+[èe]\s+(?:la\s+)?(?:scelta\s+)?([A-Da-d])\b",
        re.IGNORECASE,
    )
    m = _expl_letter_re.search(explanation)
    if m:
        ci_from_expl = _letter_map.get(m.group(1).lower())

    # Strategia di risoluzione:
    # - Se tutti e tre concordano → usa quello
    # - Se correct_index e marker discordano → usa il marker (più affidabile:
    #   il modello lo scrive inline mentre compone la scelta)
    # - Se l'explanation indica una lettera diversa da correct_index ma uguale
    #   al marker → ulteriore conferma del marker
    # - Se solo correct_index è disponibile → usalo
    # - Se la discordanza è totale e irrisolvibile → scarta la domanda

    sources = [s for s in [ci_from_field, ci_from_marker, ci_from_expl] if s is not None]
    if not sources:
        return None

    if len(sources) == 1:
        correct_idx = sources[0]
    else:
        # Conta i voti per ogni indice
        from collections import Counter
        votes = Counter(sources)
        top_two = votes.most_common(2)
        if top_two[0][1] > 1:
            # Maggioranza: almeno due fonti concordano
            correct_idx = top_two[0][0]
        else:
            # Tutte discordano: marker > explanation > correct_index
            if ci_from_marker is not None:
                correct_idx = ci_from_marker
            elif ci_from_expl is not None:
                correct_idx = ci_from_expl
            else:
                correct_idx = ci_from_field

        if ci_from_field is not None and correct_idx != ci_from_field:
            logger.warning(
                "correct_index corretto: domanda '%s…' campo=%d → scelto=%d "
                "(marker=%s, expl=%s)",
                question[:50], ci_from_field, correct_idx,
                ci_from_marker, ci_from_expl,
            )

    if correct_idx is None or not (0 <= correct_idx < len(parsed_choices)):
        return None

    legacy_choices = [
        (txt + " §§§[OK]") if i == correct_idx else txt
        for i, txt in enumerate(parsed_choices)
    ]

    image_url = str(raw.get("image_url") or "").strip()

    # Se l'LLM non ha compilato image_url ma la domanda fa riferimento
    # a una figura E ci sono immagini nel chunk, usa la prima
    if not image_url and image_uris and _VISUAL_KW.search(question):
        image_url = image_uris[0]

    return {
        "question":    question,
        "chapter":     str(raw.get("chapter") or "Generale").strip() or "Generale",
        "image_url":   image_url,
        "choices":     legacy_choices,
        "explanation": explanation,
    }


def _to_legacy_output_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items, 1):
        out.append(
            {
                "id": f"Q{i:03d}",
                "question": str(it.get("question") or "").strip(),
                "choices": [str(x) for x in (it.get("choices") or [])],
                "chapter": str(it.get("chapter") or "Generale").strip() or "Generale",
                "explanation": str(it.get("explanation") or "").strip(),
                "img_domanda": str(it.get("image_url") or ""),
            }
        )
    return out


def _write_json_snapshot(path: Path, items: list[dict[str, Any]]) -> None:
    """Salva snapshot incrementale del JSON; best-effort."""
    try:
        path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning("Impossibile aggiornare JSON parziale %s: %s", path, e)


_SNAPSHOT_KEEP = 3   # numero massimo di snapshot da conservare per stem PDF


def _cleanup_old_json_snapshots(pdf_path: Path, keep: int = _SNAPSHOT_KEEP) -> None:
    """Mantiene solo i ``keep`` snapshot JSON più recenti per questo PDF.

    Gli snapshot vengono identificati dal pattern ``<stem>_YYYYMMDD_HHMMSS.json``
    nella stessa directory del PDF.  Il file ``<stem>.json`` (senza timestamp)
    non viene toccato perché è il file principale dell'esecuzione corrente.

    Chiamare questa funzione *prima* di creare il nuovo snapshot, in modo che
    il conteggio non includa il file che sta per essere scritto.
    """
    parent = pdf_path.parent
    stem = pdf_path.stem
    # Pattern: stem + underscore + 8 cifre data + underscore + 6 cifre ora + .json
    import re as _re
    _ts_pattern = _re.compile(
        r"^" + _re.escape(stem) + r"_\d{8}_\d{6}\.json$"
    )
    candidates = sorted(
        (f for f in parent.iterdir() if f.is_file() and _ts_pattern.match(f.name)),
        key=lambda f: f.name,   # ordine lessicografico = ordine cronologico
    )
    to_delete = candidates[: max(0, len(candidates) - keep + 1)]
    for old in to_delete:
        try:
            old.unlink()
            logger.debug("Rimosso snapshot obsoleto: %s", old)
        except Exception as e:
            logger.warning("Impossibile rimuovere snapshot %s: %s", old, e)


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def load_from_pdf_module(
    backend: "QuizNovaBackend",
    path: str,
    progress_cb=None,
    run_mode: str = "complete",
    overwrite: bool | None = None,
) -> tuple[bool, str]:
    """Chiamato da QuizNovaBackend.load_from_pdf().

    Genera un dataset quiz testuale da un PDF e lo carica via load_from_payload().
    Se ``overwrite`` è None e un JSON esiste già, restituisce
    ("__ask_overwrite__", <percorso_json>) senza generare nulla, così
    l'UI può chiedere conferma all'utente e richiamare con overwrite=True/False.
    Salva JSON accanto al PDF originale per riuso senza nuove API call.
    """
    pdf_path = Path(path)
    if not pdf_path.exists():
        return False, f"File non trovato: {path}"
    if pdf_path.suffix.lower() != ".pdf":
        return False, "Il file non è un PDF"

    api_key = str(backend.get_pref("openai_api_key", "") or "").strip()
    if not api_key:
        return False, "Chiave OpenAI mancante — inseriscila nell'Easter Egg"

    # ── Gestione JSON esistente ────────────────────────────────────────────────
    base_json = pdf_path.with_suffix(".json")
    if base_json.exists() and overwrite is None:
        # Comportamento default: aggiungi domande al JSON esistente (come overwrite=True)
        pass
    # overwrite=False → nuovo file con nome diverso (non tocca base_json come seed)
    _use_seed = overwrite is not False

    logger.info("load_from_pdf: '%s'", pdf_path.name)
    quick_mode = (str(run_mode or "complete").strip().lower() == "quick")

    # Timer per ogni fase: sovrascrive il tempo della fase precedente
    _phase_start: list[float] = [time.time()]

    def _reset_phase_timer() -> None:
        _phase_start[0] = time.time()

    def _elapsed_str() -> str:
        secs = int(time.time() - _phase_start[0])
        if secs < 60:
            return f"{secs}s"
        return f"{secs // 60}m{secs % 60:02d}s"

    def _progress(msg: str) -> None:
        if callable(progress_cb):
            try:
                progress_cb(str(msg or ""))
            except Exception:
                pass

    _progress("PDF: lettura testo…")

    # Fase 1: testo
    try:
        text_pages = _extract_text_pages(str(pdf_path))
    except RuntimeError as e:
        return False, str(e)

    no_extractable_text = not any(t.strip() for _, t in text_pages)

    # TEMP quick check: limita subito le pagine processate.
    if quick_mode and len(text_pages) > PDF_QUICK_MAX_PAGES:
        text_pages = text_pages[:PDF_QUICK_MAX_PAGES]
        _progress(f"PDF: quick-check ON — pagine limitate a {len(text_pages)}")

    # Fase 2: chunking
    _progress("PDF: preparazione chunk…")
    if no_extractable_text:
        _progress("PDF: scansione rilevata, uso immagini per analisi…")
        image_pages = _extract_image_pages(str(pdf_path), progress_cb=_progress)
        if not image_pages:
            return False, "PDF senza testo estraibile e senza immagini utilizzabili"
        if quick_mode and len(image_pages) > PDF_QUICK_MAX_PAGES:
            keep = sorted(image_pages.keys())[:PDF_QUICK_MAX_PAGES]
            image_pages = {k: image_pages[k] for k in keep}
            _progress(f"PDF: quick-check ON — pagine immagini limitate a {len(image_pages)}")
        chunks = _build_image_only_chunks(image_pages)
        if not chunks:
            return False, "PDF senza testo estraibile: OCR automatico non riuscito"

        images_dir = pdf_path.parent / f"{pdf_path.stem}_images"
        if images_dir.exists():
            try:
                shutil.rmtree(images_dir)
            except Exception:
                pass
        for chunk in chunks:
            if chunk.get("raw_images"):
                slug = _slug(chunk["chapter"])
                chunk["image_uris"] = _save_chunk_images(chunk["raw_images"], images_dir, slug)
            else:
                chunk["image_uris"] = []
            if "raw_images" in chunk:
                del chunk["raw_images"]
    else:
        try:
            chunks = _build_chunks(text_pages, {})
        except RuntimeError as e:
            return False, str(e)
        if not chunks:
            return False, "Nessun contenuto utile trovato nel PDF"

        for chunk in chunks:
            chunk["image_uris"] = []
            if "raw_images" in chunk:
                del chunk["raw_images"]

    # Stima domande: pagine × QUESTIONS_PER_PAGE × 0.75 (fattore scarto filtri), tetto 400.
    if no_extractable_text:
        pages_for_budget = max(1, len(image_pages))
    else:
        non_empty_pages = sum(1 for _, t in text_pages if t.strip())
        pages_for_budget = max(1, non_empty_pages)
    target_questions = min(MAX_QUESTIONS_PER_PDF, int(pages_for_budget * QUESTIONS_PER_PAGE * 0.75))

    # Se i chunk sono più del budget, riduci i chunk processati.
    if len(chunks) > target_questions:
        chunks = chunks[:target_questions]

    # TEMP quick check: riduzione ulteriore per test rapido.
    if quick_mode:
        target_questions = min(target_questions, PDF_QUICK_MAX_QUESTIONS)
        if len(chunks) > PDF_QUICK_MAX_CHUNKS:
            chunks = chunks[:PDF_QUICK_MAX_CHUNKS]
        _progress(
            f"PDF: quick-check ON — stima ~{target_questions} domande (indicativa), "
            f"max {len(chunks)} chunk"
        )

    # Output JSON: file temporaneo con timestamp durante la generazione,
    # poi copiato su base_json al termine (oppure su un file nuovo se overwrite=False).
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if overwrite is False:
        # Crea un file nuovo con suffisso timestamp — non tocca il precedente
        base_json = pdf_path.with_name(f"{pdf_path.stem}_{ts}.json")
    out_json = pdf_path.with_name(f"{pdf_path.stem}_tmp_{ts}.json")
    _cleanup_old_json_snapshots(pdf_path, keep=_SNAPSHOT_KEEP)
    _write_json_snapshot(out_json, [])

    # ── Carica domande già generate come seed (solo se overwrite=True) ─────────
    existing_items: list[dict[str, Any]] = []
    if _use_seed and base_json.exists():
        try:
            raw_seed = json.loads(base_json.read_text(encoding="utf-8"))
            if isinstance(raw_seed, list) and raw_seed:
                for item in raw_seed:
                    q = str(item.get("question") or "").strip()
                    if q:
                        existing_items.append({
                            "question": q,
                            "chapter": str(item.get("chapter") or "Generale").strip(),
                            "image_url": str(item.get("img_domanda") or ""),
                            "choices": item.get("choices", []),
                            "explanation": str(item.get("explanation") or "").strip(),
                        })
                _progress(
                    f"PDF: trovate {len(existing_items)} domande esistenti — "
                    f"verranno mantenute, ne genero di nuove"
                )
                logger.info("Seed da '%s': %d domande", base_json.name, len(existing_items))
        except Exception:
            logger.warning("Impossibile leggere seed JSON '%s'", base_json, exc_info=True)
            existing_items = []

    _reset_phase_timer()

    # Quante domande nuove servono
    new_target = max(0, target_questions - len(existing_items))

    if new_target == 0:
        _progress(
            f"PDF: già {len(existing_items)} domande disponibili, "
            f"nessuna nuova generazione necessaria"
        )
    else:
        _progress(
            f"PDF: generazione quiz… stima ~{new_target} domande nuove"
            + (f" (già {len(existing_items)} esistenti)" if existing_items else "")
            + f" · {'quick' if quick_mode else 'complete'}"
        )

    urlopen_fn = backend._urlopen_with_ssl_fallback

    # Parte dal seed: le domande esistenti sono già in all_items
    all_items: list[dict[str, Any]] = list(existing_items)
    seen_questions_norm: set[str] = {
        _normalize_question_text(it["question"]) for it in existing_items
    }
    errors: list[str] = []
    chunks_done: list[int] = [0]
    items_seen: list[int] = [0]

    if new_target == 0:
        # Niente da generare: salta direttamente al salvataggio
        pass
    else:
        # Distribuisce il budget di domande nuove uniformemente su TUTTI i chunk,
        # così il PDF viene sempre coperto per intero.
        n_chunks = len(chunks)
        base_q = new_target // n_chunks
        extra_q = new_target % n_chunks
        chunk_budgets = [base_q + (1 if i < extra_q else 0) for i in range(n_chunks)]

        # ── Ticker: aggiorna status ogni secondo ──────────────────────────────
        import threading

        _ticker_stop = threading.Event()
        _ticker_label: list[str] = ["…"]

        def _ticker_fn() -> None:
            new_count = max(0, len(all_items) - len(existing_items))
            while not _ticker_stop.wait(timeout=1.0):
                new_count = max(0, len(all_items) - len(existing_items))
                pct_discrete = ((min(99, int(chunks_done[0] * 100 / max(1, n_chunks)))) // 5) * 5
                elapsed = _elapsed_str()
                _progress(
                    f"PDF: {_ticker_label[0]} — {new_count} dom. nuove"
                    + (f" + {len(existing_items)} esistenti" if existing_items else "")
                    + f" (~{new_target} stima) · {pct_discrete}% · {elapsed}"
                )

        _ticker = threading.Thread(target=_ticker_fn, daemon=True)
        _ticker.start()

        try:
            for idx, chunk in enumerate(chunks, 1):
                chapter = chunk["chapter"]
                text = chunk["text"]
                image_uris: list[str] = list(chunk.get("image_uris") or [])

                if len(all_items) - len(existing_items) >= MAX_QUESTIONS_PER_PDF:
                    break
                q_per_chunk = max(1, chunk_budgets[idx - 1])

                label = f"pagina {idx}/{len(chunks)}" if chapter.startswith("Pagina ") else f"chunk {idx}/{len(chunks)}"
                _ticker_label[0] = label

                logger.info(
                    "Chunk %d/%d — '%s' (%d car) q=%d",
                    idx,
                    len(chunks),
                    chapter,
                    len(text),
                    q_per_chunk,
                )
                try:
                    raw_items = _call_openai_with_retry(
                        api_key,
                        chapter,
                        text,
                        image_uris,
                        q_per_chunk,
                        urlopen_fn,
                    )
                except RuntimeError as e:
                    logger.warning("Chunk '%s' fallito definitivamente: %s", chapter, e)
                    errors.append(f"{chapter}: {e}")
                    chunks_done[0] += 1
                    _ticker_label[0] = f"{label} [fallito]"
                    continue

                before_chunk_count = len(all_items)
                for raw in raw_items:
                    items_seen[0] += 1
                    item = _validate_and_enrich(raw, image_uris)
                    if not item:
                        continue

                    qtxt = item.get("question", "")
                    if _is_near_duplicate_question(qtxt, seen_questions_norm):
                        continue

                    if not no_extractable_text and not _has_text_overlap(qtxt, text):
                        continue

                    item["image_url"] = ""
                    all_items.append(item)
                    seen_questions_norm.add(_normalize_question_text(qtxt))

                chunks_done[0] += 1
                if len(all_items) > before_chunk_count:
                    _write_json_snapshot(out_json, _to_legacy_output_items(all_items))

        finally:
            _ticker_stop.set()
            _ticker.join(timeout=2.0)

        # ── Retry: se non si è raggiunto il target, rifai un altro giro ──────
        MAX_RETRY_PASSES = 3
        retry_pass = 0
        while retry_pass < MAX_RETRY_PASSES:
            new_so_far = len(all_items) - len(existing_items)
            if new_so_far >= new_target:
                break
            still_needed = new_target - new_so_far
            retry_pass += 1
            logger.info(
                "Retry pass %d/%d — domande mancanti: %d",
                retry_pass, MAX_RETRY_PASSES, still_needed,
            )
            _progress(
                f"PDF: target non raggiunto ({new_so_far}/{new_target}) — "
                f"passo {retry_pass}/{MAX_RETRY_PASSES}…"
            )

            # Ridistribuisce il budget mancante su tutti i chunk
            n_chunks_r = len(chunks)
            base_q_r = still_needed // n_chunks_r
            extra_q_r = still_needed % n_chunks_r
            chunk_budgets_r = [base_q_r + (1 if i < extra_q_r else 0) for i in range(n_chunks_r)]

            chunks_done[0] = 0
            _ticker_stop_r = threading.Event()
            _ticker_label[0] = "retry…"

            def _ticker_fn_r() -> None:
                while not _ticker_stop_r.wait(timeout=1.0):
                    new_count_r = max(0, len(all_items) - len(existing_items))
                    pct_r = ((min(99, int(chunks_done[0] * 100 / max(1, n_chunks_r)))) // 5) * 5
                    elapsed_r = _elapsed_str()
                    _progress(
                        f"PDF: {_ticker_label[0]} — {new_count_r} dom. nuove"
                        + (f" + {len(existing_items)} esistenti" if existing_items else "")
                        + f" (~{new_target} stima) · passo {retry_pass} · {pct_r}% · {elapsed_r}"
                    )

            _ticker_r = threading.Thread(target=_ticker_fn_r, daemon=True)
            _ticker_r.start()
            try:
                for idx, chunk in enumerate(chunks, 1):
                    if len(all_items) - len(existing_items) >= new_target:
                        break
                    q_per_chunk_r = max(1, chunk_budgets_r[idx - 1])
                    chapter = chunk["chapter"]
                    text = chunk["text"]
                    image_uris = list(chunk.get("image_uris") or [])
                    label = f"pagina {idx}/{len(chunks)}" if chapter.startswith("Pagina ") else f"chunk {idx}/{len(chunks)}"
                    _ticker_label[0] = label
                    try:
                        raw_items = _call_openai_with_retry(
                            api_key, chapter, text, image_uris, q_per_chunk_r, urlopen_fn,
                        )
                    except RuntimeError as e:
                        errors.append(f"retry-{retry_pass} {chapter}: {e}")
                        chunks_done[0] += 1
                        continue
                    before = len(all_items)
                    for raw in raw_items:
                        items_seen[0] += 1
                        item = _validate_and_enrich(raw, image_uris)
                        if not item:
                            continue
                        qtxt = item.get("question", "")
                        if _is_near_duplicate_question(qtxt, seen_questions_norm):
                            continue
                        if not no_extractable_text and not _has_text_overlap(qtxt, text):
                            continue
                        item["image_url"] = ""
                        all_items.append(item)
                        seen_questions_norm.add(_normalize_question_text(qtxt))
                    chunks_done[0] += 1
                    if len(all_items) > before:
                        _write_json_snapshot(out_json, _to_legacy_output_items(all_items))
            finally:
                _ticker_stop_r.set()
                _ticker_r.join(timeout=2.0)

            new_after = len(all_items) - len(existing_items)
            if new_after == new_so_far:
                # Nessuna domanda nuova trovata: inutile riprovare
                logger.info("Retry pass %d: nessuna nuova domanda, interrompo", retry_pass)
                break

    if not all_items:
        detail = "; ".join(errors[:3]) if errors else "risposta non valida"
        return False, f"Nessuna domanda generata. Dettaglio: {detail}"

    # Struttura JSON retrocompatibile (HTML/parser legacy):
    # id, question, choices(string con §§§[OK]), chapter, explanation, img_domanda
    output_items = _to_legacy_output_items(all_items)

    _progress(f"PDF: salvataggio JSON… ({len(all_items)} domande generate)")
    _write_json_snapshot(out_json, output_items)
    # Copia il risultato finale su base_json e rimuove il file temporaneo
    try:
        import shutil as _shutil
        _shutil.copy2(out_json, base_json)
        out_json.unlink(missing_ok=True)
        logger.info("JSON finale salvato su '%s'", base_json)
    except Exception:
        logger.warning("Impossibile copiare su base_json '%s'", base_json, exc_info=True)

    _progress(f"PDF: caricamento dataset in app… ({len(output_items)} domande)")

    ok, msg = backend.load_from_payload(output_items, pdf_path.stem)
    if ok:
        backend.current_source_mode = "local"
        backend.current_json_file_path = base_json if base_json.exists() else None
        backend.current_json_url = ""
        backend._cache_current_as_base()

        new_count = len(output_items) - len(existing_items)
        parts = [
            f"{len(output_items)} domande totali",
            f"{new_count} nuove" if existing_items else f"{new_count} generate",
            f"stima {target_questions}",
            f"pagine {pages_for_budget}",
            "quiz senza immagini",
        ]
        if existing_items:
            parts.append(f"{len(existing_items)} già esistenti mantenute")
        if no_extractable_text:
            parts.append("analisi scansione")
        if quick_mode:
            parts.append("quick-check")
        else:
            parts.append("complete")
        if errors:
            parts.append(f"{len(errors)} chunk non elaborati")
        parts.append(f"JSON: {out_json.name}")
        total_elapsed = _elapsed_str()
        _progress(f"PDF: completato — {len(output_items)} domande in {total_elapsed}")
        return True, "PDF elaborato: " + " · ".join(parts)

    return ok, msg


# ═══════════════════════════════════════════════════════════════════════════════
# DIFF DA APPLICARE AI FILE ESISTENTI
# ═══════════════════════════════════════════════════════════════════════════════

# ── quiznova_backend.py  ── (5 modifiche) ─────────────────────────────────────
#
# 1. QuizItem dataclass — aggiungi campo image_url:
#
#    @dataclass
#    class QuizItem:
#        id:            str
#        question:      str
#        choices:       list[str]
#        correct_index: int
#        chapter:       str
#        explanation:   str = ""
#  →    image_url:     str = ""      ← AGGIUNGI questa riga
#
#
# 2. _normalize_item() — leggi image_url dal raw dict:
#
#    return QuizItem(
#        id          = ...,
#        question    = q,
#        choices     = choices,
#        correct_index = ci,
#        chapter     = ...,
#        explanation = ...,
#  →    image_url   = str(row.get("image_url", "") or "").strip(),  ← AGGIUNGI
#    )
#
#
# 3. _as_raw_question() — includi image_url nell'output:
#
#    return {
#        "id":           ...,
#        "question":     ...,
#        "chapter":      ...,
#        "choices":      [...],
#        "correctIndex": ...,
#        "explanation":  ...,
#  →    "image_url":    str(it.image_url or ""),   ← AGGIUNGI
#    }
#
#
# 4. current_quiz_payload() — passa image_url al QML:
#
#    out.append({
#        "index":        idx,
#        "chapter":      it.chapter,
#        "question":     it.question,
#        "choices":      it.choices,
#        "correctIndex": it.correct_index,
#  →    "image_url":    it.image_url,   ← AGGIUNGI
#    })
#
#
# 5. correct_all() — includi image_url nel detail (per la vista correzione):
#
#    detail.append({
#        "index":        i,
#        "selected":     sel,
#        "correctIndex": it.correct_index,
#        "chapter":      it.chapter,
#        "question":     it.question,
#        "correctText":  it.choices[it.correct_index],
#        "isCorrect":    is_ok,
#  →    "image_url":    it.image_url,   ← AGGIUNGI
#        "choices":      [...],
#    })
#
#
# 6. Metodo load_from_pdf() — aggiungi dopo load_from_paste():
#
#    def load_from_pdf(self, path: str) -> tuple[bool, str]:
#        """Genera quiz da PDF dispense tramite modello OpenAI configurato (vision)."""
#        from pdf_quiz_generator import load_from_pdf_module
#        return load_from_pdf_module(self, path)
#
#
# ── main_quiznova.py  ── (2 modifiche) ────────────────────────────────────────
#
# 1. Worker — aggiungi dopo LoadUrlWorker:
#
#    class LoadPdfWorker(_NetWorker):
#        def __init__(self, backend: QuizNovaBackend, path: str) -> None:
#            super().__init__()
#            self._backend = backend
#            self._path = path
#
#        def run(self) -> None:
#            ok, msg = self._backend.load_from_pdf(self._path)
#            self._emit(ok, msg)
#
#
# 2. Slot bridge — aggiungi dopo loadFromPaste():
#
#    @Slot(str)
#    def loadFromPdf(self, path: str) -> None:
#        self._set_status("Generazione quiz dal PDF in corso… (1-2 min)")
#        worker = LoadPdfWorker(self.backend, path)
#        def _done(ok: bool, msg: str) -> None:
#            self._set_loading(False)
#            self._sync_dataset()
#            self._set_status(msg)
#        self._start_worker(worker, _done)
#
#
# ── Main.qml  ── (5 modifiche) ────────────────────────────────────────────────
#
# 1. FileDialog — aggiungi subito dopo il fileDialog esistente:
#
#    FileDialog {
#        id: pdfFileDialog
#        title: "Seleziona PDF dispense"
#        nameFilters: ["PDF files (*.pdf)"]
#        onAccepted: {
#            const p = selectedFile.toString().replace("file://", "")
#            if (!p || p.length === 0) { isLoading = false; return }
#            userInitiatedLoad = true
#            datasetSelectionInProgress = true
#            showMainArea = false
#            isLoading = true
#            quizBridge.loadFromPdf(decodeURIComponent(p))
#        }
#        onRejected: {
#            isLoading = false
#            datasetSelectionInProgress = false
#            showMainArea = (inQuizMode || (hasDataset && sessionDatasetChosen))
#        }
#    }
#
#
# 2. Pulsante toolbar — aggiungi dopo il pulsante "Scegli file":
#
#    FancyButton {
#        id: loadPdfBtn
#        text: "PDF \u2192 Quiz"
#        Layout.fillWidth: true
#        Layout.minimumWidth: 170
#        Layout.preferredHeight: 48
#        font.pixelSize: 19
#        font.bold: true
#        enabled: quizBridge.aiKey !== ""
#        opacity: enabled ? 1.0 : 0.5
#        ToolTip.visible: hovered && !enabled
#        ToolTip.text: "Richiede chiave OpenAI (Easter Egg)"
#        onClicked: {
#            showUrlBox = false; showPasteBox = false
#            datasetSelectionInProgress = true
#            showMainArea = false; isLoading = true
#            pdfFileDialog.open()
#        }
#    }
#
#
# 3. Quiz card — immagine domanda (modalità quiz attivo):
#    Aggiungi DOPO il Rectangle{} del titolo domanda e PRIMA di Text{rowChapter}
#    (circa riga 956):
#
#    Image {
#        Layout.fillWidth: true
#        Layout.maximumHeight: 260
#        fillMode: Image.PreserveAspectFit
#        source: (!corrected && modelData.image_url) ? modelData.image_url : ""
#        visible: source !== ""
#        smooth: true; mipmap: true
#        layer.enabled: true
#        layer.effect: null
#    }
#
#
# 4. Quiz card — immagine domanda (modalità correzione, corrected == true):
#    Aggiungi NELLO STESSO POSTO ma con sorgente da resultRow:
#    (sostituisce o affianca il blocco precedente con logica unificata)
#
#    Image {
#        Layout.fillWidth: true
#        Layout.maximumHeight: 260
#        fillMode: Image.PreserveAspectFit
#        source: corrected
#                ? (resultRow.image_url || "")
#                : (modelData.image_url || "")
#        visible: source !== ""
#        smooth: true; mipmap: true
#    }
#    // Questo blocco UNICO sostituisce i due sopra.
#
#
# 5. Snapshot dialog — immagine nel riquadro domanda:
#    Aggiungi DENTRO il ColumnLayout dello snapshot (snapCol),
#    DOPO il Rectangle{} con il testo della domanda (~riga 1775):
#
#    Image {
#        Layout.fillWidth: true
#        Layout.maximumHeight: 220
#        fillMode: Image.PreserveAspectFit
#        source: (modelData.image_url || "")
#        visible: source !== ""
#        smooth: true; mipmap: true
#    }
#
#
# ── PegasoQuiz.spec  ── (1 modifica) ──────────────────────────────────────────
#
# Aggiungi in hiddenimports:
#    "pdf_quiz_generator",
#    "pdfminer", "pdfminer.high_level", "pdfminer.layout",
#    "pdfminer.pdfpage", "pdfminer.pdfinterp", "pdfminer.converter",
#    "pypdf", "pypdf._page", "pypdf.filters",
#    "PIL", "PIL.Image",
#
# ═══════════════════════════════════════════════════════════════════════════════
