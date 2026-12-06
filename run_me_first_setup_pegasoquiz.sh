#!/usr/bin/env bash
# Configurazione locale PegasoQuiz (macOS, Bash 3.2+).
set -euo pipefail
umask 077
if ! command -v python3 >/dev/null 2>&1; then
  echo 'Python 3 non trovato. Installarlo prima di eseguire questo script.' >&2
  exit 1
fi
python3 - <<'PY'
import os, re, sys, tempfile
from pathlib import Path
from urllib.parse import urlparse
from getpass import getpass

root = Path.home() / '.quiznova'
root.mkdir(mode=0o700, exist_ok=True)
path = root / '.env'
if path.is_symlink():
    sys.exit('Il file .env è un collegamento simbolico: configurazione interrotta.')
lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
existing = {}
for line in lines:
    k, sep, v = line.partition('=')
    if sep and not k.lstrip().startswith('#'):
        existing[k.strip()] = v.strip()

def valid_url(v):
    try:
        p = urlparse(v)
        return p.scheme == 'https' and bool(p.hostname) and not p.username and not p.password and not any(c.isspace() for c in v)
    except ValueError:
        return False

def valid_key(v):
    return bool(v) and not any(c.isspace() for c in v)

def valid_hex(v):
    return re.fullmatch(r'[0-9a-fA-F]{64}', v) is not None

fields = [
    ('QUIZNOVA_SUPABASE_URL', 'URL Supabase', valid_url, 'URL HTTPS valido', False),
    ('QUIZNOVA_SUPABASE_ANON_KEY', 'Chiave pubblica anon/publishable Supabase (NON service_role)', valid_key, 'chiave senza spazi', True),
    ('QUIZNOVA_ENC_KEY', 'Chiave di cifratura originale', valid_hex, '64 caratteri esadecimali', True),
    ('QUIZNOVA_MAC_KEY', 'Chiave MAC originale', valid_hex, '64 caratteri esadecimali', True),
]
print('=== Configurazione PegasoQuiz ===')
print('Invio mantiene il valore esistente; se assente, lascia la funzione non configurata.')
print('Per gli asset protetti usa le chiavi originali: nuove chiavi non decifrano i vecchi asset.')
print('Non inserire la chiave OpenAI: va configurata nell’app (Easter Egg).')
updates = {}
with open('/dev/tty', 'r+', encoding='utf-8') as tty:
    for key, label, check, expected, secret in fields:
        old = existing.get(key) or os.environ.get(key, '')
        while True:
            prompt = f'{label} [{"presente" if old else "non configurata"}]: '
            if secret:
                value = getpass(prompt, stream=tty).strip()
            else:
                tty.write(prompt); tty.flush()
                line = tty.readline()
                if not line: sys.exit('Input interrotto; nessuna modifica.')
                value = line.strip()
            value = value or old
            if not value or check(value):
                if value: updates[key] = value
                break
            print(f'Valore non valido: richiesto {expected}.')
    tty.write('Percorso prompts.toml personalizzato (Invio: lascia invariato): '); tty.flush()
    line = tty.readline()
    if not line: sys.exit('Input interrotto; nessuna modifica.')
    custom = line.strip()
    if custom:
        p = Path(custom).expanduser().resolve()
        if not p.is_file(): sys.exit('File dei prompt non trovato; nessuna modifica.')
        print('Nota: il percorso viene salvato in .env per build.sh; per usarlo a runtime occorre esportarlo anche nel processo di avvio.')
        updates['QUIZNOVA_PROMPT_FILE'] = str(p)

# Mantiene commenti e variabili non gestite; elimina duplicati delle variabili aggiornate.
result = []
for line in lines:
    k, sep, _ = line.partition('=')
    if sep and k.strip() in updates:
        continue
    result.append(line)
result.extend(f'{k}={v}' for k,v in updates.items())
if updates:
    fd, tmp = tempfile.mkstemp(prefix='.env.', dir=root)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            out.write('\n'.join(result) + '\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
if path.exists(): path.chmod(0o600)
print('\nRiepilogo (valori nascosti):')
for key, _, check, _, _ in fields:
    print(f'  {key}: {"OK" if check(updates.get(key, existing.get(key, ""))) else "NON CONFIGURATA"}')
print(f'File: {path}')
print('Riavvia PegasoQuiz dopo aver modificato le credenziali.')
print('Le variabili già esportate nella shell possono avere precedenza sul file .env.')
PY
