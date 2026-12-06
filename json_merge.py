"""Fusione locale di archivi quiz senza modificare gli originali."""
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

WRAPPERS = ('questions', 'items', 'domande', 'quiz', 'data')
IMG_KEYS = ('image_url', 'img_domanda', 'img', 'image')


def shape(value):
    if isinstance(value, dict):
        return ('object', tuple((k, shape(v)) for k, v in sorted(value.items())))
    if isinstance(value, list):
        return ('array', frozenset(shape(v) for v in value))
    return type(value).__name__


def norm(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Chiave JSON ripetuta: {key}')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f'Valore JSON non valido: {value}')


def resolve_image(value, source):
    if not value or value.startswith(('https://', 'http://', 'file://', 'data:')):
        return value
    p = Path(value)
    candidates = [source.parent / p, source.parent.parent / p]
    candidates += [source.parent.parent / d / p.name for d in ('Images','images','img','Img')]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve().as_uri()
    # Mantiene il riferimento alla posizione originaria anche se non disponibile.
    return (source.parent / p).resolve().as_uri()


def merge_files(paths, normalize_item):
    paths = [Path(p).expanduser().resolve() for p in paths]
    if len(set(paths)) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Selezionare almeno due file JSON distinti.')
    result, seen, summaries = [], {}, []
    reference = None
    first_meta = None
    first_wrapper = None
    total = duplicates = 0
    for p in paths:
        try:
            payload = json.loads(p.read_text(encoding='utf-8-sig'), object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant)
        except (OSError, ValueError) as exc:
            raise ValueError(f'{p.name}: {exc}') from exc
        if isinstance(payload, list):
            wrapper, meta, rows = None, None, payload
        elif isinstance(payload, dict):
            keys = [k for k in WRAPPERS if isinstance(payload.get(k), list)]
            if len(keys) != 1:
                raise ValueError(f'{p.name}: contenitore domande assente o ambiguo.')
            wrapper = keys[0]
            rows = payload[wrapper]
            meta = {k:v for k,v in payload.items() if k != wrapper}
        else:
            raise ValueError(f'{p.name}: atteso array o oggetto contenente domande.')
        if not rows:
            raise ValueError(f'{p.name}: nessuna domanda; struttura non verificabile.')
        if reference is None:
            first_wrapper, first_meta = wrapper, meta
        elif wrapper != first_wrapper or shape(meta) != shape(first_meta) or meta != first_meta:
            raise ValueError(f'{p.name}: contenitore o metadati differenti dal primo file.')
        removed = 0
        for i, row in enumerate(rows, 1):
            label = f'{p.name}, domanda {i}'
            if not isinstance(row, dict):
                raise ValueError(f'{label}: atteso oggetto JSON.')
            signature = shape(row)
            if reference is None:
                reference = signature
            elif signature != reference:
                raise ValueError(f'{label}: struttura diversa dal primo record (campi o tipi).')
            item = normalize_item(row)
            if item is None or not all(c.strip() for c in item.choices):
                raise ValueError(f'{label}: domanda o risposta corretta non valida.')
            row = dict(row)
            for k in IMG_KEYS:
                if isinstance(row.get(k), str) and row[k]:
                    row[k] = resolve_image(row[k], p)
            item = normalize_item(row)
            key = (norm(item.question), item.image_url)
            answer = norm(item.choices[item.correct_index])
            total += 1
            if key in seen:
                previous, origin = seen[key]
                if previous != answer:
                    raise ValueError(f'{label}: risposta corretta discordante rispetto a {origin}. Domanda: {item.question}')
                duplicates += 1
                removed += 1
                continue
            seen[key] = (answer, label)
            result.append(row)
        summaries.append(f'{p.name}: {len(rows)} domande, {removed} duplicati rimossi')
    # Gli ID Q001 ecc. si ripetono normalmente tra dispense generate separatamente.
    for k in ('id', 'qid'):
        if k not in result[0]:
            continue
        values = [r[k] for r in result]
        if all(isinstance(v, str) and re.fullmatch(r'Q\d+', v) for v in values):
            for i, r in enumerate(result, 1):
                r[k] = f'Q{i:03d}'
        elif all(type(v) is int for v in values):
            used = set(); next_id = max(values) + 1
            for r in result:
                if r[k] in used:
                    r[k] = next_id; next_id += 1
                used.add(r[k])
        elif all(isinstance(v, str) for v in values):
            reserved = set(values); used = set()
            for r in result:
                if r[k] in used:
                    base = r[k]; n = 2
                    while f'{base}_{n}' in reserved or f'{base}_{n}' in used:
                        n += 1
                    r[k] = f'{base}_{n}'
                used.add(r[k])
        elif len({json.dumps(v, sort_keys=True) for v in values}) != len(values):
            raise ValueError(f'Identificativi {k} duplicati di tipo non gestibile.')
    payload = result if first_wrapper is None else {**first_meta, first_wrapper: result}
    report = f'File: {len(paths)}\nDomande iniziali: {total}\nDuplicati eliminati: {duplicates}\nDomande finali: {len(result)}\n\n' + '\n'.join(summaries)
    return payload, report


def save_merged(payload, target, sources):
    target = Path(target).expanduser()
    if target.suffix.lower() != '.json':
        target = target.with_name(target.name + '.json')
    target = target.resolve()
    if target in {Path(p).expanduser().resolve() for p in sources} or any(target.exists() and os.path.samefile(target, p) for p in sources):
        raise ValueError('Il file finale non può coincidere con un file sorgente.')
    fd, temp = tempfile.mkstemp(prefix='.merge-', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return target
