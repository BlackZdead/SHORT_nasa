"""Shorts « espace » : images de la bibliothèque NASA + voix de femme + sous-titres + musique douce.

Pipeline : API images NASA -> IA de texte (Gemini ou autre) -> voix edge-tts -> FFmpeg -> Telegram.
"""
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageStat

# --------------------------------------------------------------------------
# Configuration (tout se change par variables d'environnement)
# --------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Plusieurs modèles séparés par des virgules : on passe au suivant si l'un est introuvable ou sans quota.
GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODEL", "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    ).split(",")
    if m.strip()
]
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
VIDEOS_PER_RUN = int(os.environ.get("VIDEOS_PER_RUN", "3"))
LANGUAGE = os.environ.get("LANGUAGE", "français")
# Voix de femme : la première qui fonctionne est utilisée (listes séparées par des virgules).
VOICES = [
    v.strip()
    for v in os.environ.get(
        "TTS_VOICE",
        "fr-FR-VivienneMultilingualNeural,fr-FR-DeniseNeural,fr-FR-EloiseNeural,fr-BE-CharlineNeural",
    ).split(",")
    if v.strip()
]
FOOTER = os.environ.get("FOOTER_TEXT", "Dis-le en commentaire")
MUSIC_VOLUME = float(os.environ.get("MUSIC_VOLUME", "0.18"))

W, H = 1080, 1920
FPS = 30
SUB_H = 420
SUB_Y = 1300
OUT = Path("output")
HISTORY = Path("history_space.json")
MUSIC_DIR = Path("music")

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "arialbd.ttf",
]



# --------------------------------------------------------------------------
# Outils communs : IA de texte avec repli, sous-titres, envoi Telegram
# --------------------------------------------------------------------------
def ask_gemini(prompt):
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 1.1, "responseMimeType": "application/json"},
    }
    errors = []
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(3):
            try:
                r = requests.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body, timeout=120)
                if r.status_code == 404:
                    errors.append(f"{model} : introuvable (404)")
                    break  # modèle suivant
                if r.status_code == 429:
                    errors.append(f"{model} : quota atteint (429)")
                    break  # modèle suivant, puis autre fournisseur
                if r.status_code in (500, 502, 503, 504):
                    errors.append(f"{model} : surchargé ({r.status_code})")
                    time.sleep(15 * (attempt + 1))
                    continue  # on réessaie le même modèle : c'est temporaire
                if not r.ok:
                    errors.append(f"{model} : erreur {r.status_code} {r.text[:300]}")
                    break
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                data = json.loads(text)
                print(f"  modèle utilisé : {model}")
                return data[0] if isinstance(data, list) else data
            except Exception as e:  # noqa: BLE001
                errors.append(f"{model} : {e}")
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("Gemini a échoué : " + " | ".join(errors[-6:]))


def parse_json(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def ask_openai_compatible(prompt, base, key, model):
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {key}"}
    errors = []
    for json_mode in (True, False):  # certains services refusent le mode JSON : on réessaie sans
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0,
            "max_tokens": 8000,  # laisse la place de finir le JSON (et de « réfléchir » pour les modèles qui le font)
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(2):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=180)
                if r.status_code == 429:
                    errors.append("quota atteint (429)")
                    time.sleep(20)
                    continue
                if r.status_code in (500, 502, 503, 504):
                    errors.append(f"service surchargé ({r.status_code})")
                    time.sleep(15)
                    continue
                if r.status_code == 400 and "failed_generation" in r.text:
                    # Le service juge le JSON invalide mais renvoie le texte produit : on tente de le réparer.
                    try:
                        data = parse_json(r.json()["error"]["failed_generation"])
                        print(f"  modèle utilisé : {model} (JSON récupéré)")
                        return data[0] if isinstance(data, list) else data
                    except Exception:  # noqa: BLE001
                        errors.append("JSON invalide, essai sans mode JSON")
                        break
                if not r.ok:
                    errors.append(f"erreur {r.status_code} {r.text[:300]}")
                    break
                data = parse_json(r.json()["choices"][0]["message"]["content"])
                print(f"  modèle utilisé : {model}")
                return data[0] if isinstance(data, list) else data
            except Exception as e:  # noqa: BLE001
                errors.append(str(e))
                time.sleep(5)
    try:  # aide au diagnostic : liste des modèles proposés par le service
        ids = [m["id"] for m in requests.get(f"{base}/models", headers=headers, timeout=30).json()["data"]]
        errors.append("modèles disponibles : " + ", ".join(ids[:40]))
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError(" | ".join(errors[-5:]))


def llm_providers():
    """Liste ordonnée des IA à essayer : Gemini, puis LLM_*, puis LLM2_*."""
    providers = []
    if GEMINI_API_KEY:
        providers.append(("Gemini", ask_gemini))
    for tag in ("LLM", "LLM2"):
        base = os.environ.get(f"{tag}_BASE_URL", "").strip().rstrip("/")
        key = os.environ.get(f"{tag}_API_KEY", "").strip()
        model = os.environ.get(f"{tag}_MODEL", "").strip()
        if base and key and model:
            providers.append(
                (f"{tag} ({model})", lambda p, b=base, k=key, m=model: ask_openai_compatible(p, b, k, m))
            )
    return providers


def ask_llm(prompt):
    providers = llm_providers()
    if not providers:
        raise RuntimeError("Aucune IA configurée : ajoute GEMINI_API_KEY ou LLM_API_KEY, LLM_BASE_URL et LLM_MODEL.")
    errors = []
    for name, fn in providers:
        try:
            return fn(prompt)
        except Exception as e:  # noqa: BLE001
            print(f"  {name} indisponible, on passe à la suivante : {str(e)[:200]}", file=sys.stderr)
            errors.append(f"{name} : {str(e)[:200]}")
    raise RuntimeError("Aucune IA n'a répondu : " + " || ".join(errors))


def audio_duration(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]
    )
    return float(out)


def load_font(size):
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_lines(d, lines, font, size, y, fill="white", stroke=6, gap=14):
    for line in lines:
        tw = d.textlength(line, font=font)
        d.text(((W - tw) / 2, y), line, font=font, fill=fill, stroke_width=stroke, stroke_fill="black")
        y += size + gap
    return y


def chunk_text(text, max_words=7):
    chunks, cur = [], []
    for w in text.split():
        cur.append(w)
        if len(cur) >= max_words or (re.search(r"[.!?…:;,]$", w) and len(cur) >= 3):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if len(cur) == 1 and chunks:  # un mot isolé est rattaché au morceau précédent
            chunks[-1] += " " + cur[0]
        else:
            chunks.append(" ".join(cur))
    return chunks


def subtitle_png(text, path, speaker=None):
    size = 66
    font = load_font(size)
    img = Image.new("RGBA", (W, SUB_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lines = wrap(d, text, font, W - 140)
    label_h = 62 if speaker else 0
    block = label_h + len(lines) * (size + 14)
    y = max(0, (SUB_H - block) // 2)
    if speaker:
        draw_lines(d, [speaker.upper()], load_font(44), 44, y, fill="#cccccc", stroke=5)
        y += label_h
    draw_lines(d, lines, font, size, y)
    img.save(path)


HOOK_Y = 200
HOOK_H = 640


def hook_png(text, path, size=92):
    """Grosse question d'accroche, texte blanc sur fond sombre arrondi, placée en haut de l'écran."""
    text = re.sub(r"\s+([?!])", r"\1", text)  # le « ? » reste collé au dernier mot
    font = load_font(size)
    img = Image.new("RGBA", (W, HOOK_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lines = wrap(d, text.upper() if len(text) < 40 else text, font, W - 200)
    while len(lines) > 5 and size > 60:
        size -= 8
        font = load_font(size)
        lines = wrap(d, text, font, W - 200)
    block = len(lines) * (size + 18)
    top = max(20, (HOOK_H - block) // 2)
    d.rounded_rectangle([40, top - 36, W - 40, top + block + 18], radius=44, fill=(0, 0, 0, 150))
    draw_lines(d, lines, font, size, top, stroke=9, gap=18)
    img.save(path)


def word_timings(text, events, dur):
    """Début et fin de chaque mot. Utilise les instants donnés par la voix s'ils correspondent au texte,
    sinon répartit le temps selon la longueur des mots."""
    tokens = text.split()
    if events and len(events) == len(tokens):
        return [(t, min(a, dur), min(b, dur)) for t, (_, a, b) in zip(tokens, events)]
    total = sum(len(t) + 1 for t in tokens)
    out, t = [], 0.0
    for tok in tokens:
        d = dur * (len(tok) + 1) / total
        out.append((tok, t, t + d))
        t += d
    return out


def group_words(n, tokens, max_words=4):
    """Découpe les mots en petits groupes affichés ensemble (coupe après la ponctuation)."""
    groups, cur = [], []
    for i in range(n):
        cur.append(i)
        if len(cur) >= max_words or (re.search(r"[.!?…:;,]$", tokens[i]) and len(cur) >= 2):
            groups.append(cur)
            cur = []
    if cur:
        if len(cur) == 1 and groups:
            groups[-1] += cur
        else:
            groups.append(cur)
    return groups


def karaoke_png(words, active, path, size=72):
    """Un groupe de mots, le mot `active` est en jaune."""
    font = load_font(size)
    img = Image.new("RGBA", (W, SUB_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    space = d.textlength(" ", font=font)
    lines, cur, cur_w = [], [], 0
    for i, w in enumerate(words):
        tw = d.textlength(w, font=font)
        if cur and cur_w + space + tw > W - 140:
            lines.append((cur, cur_w))
            cur, cur_w = [], 0
        cur_w += (space if cur else 0) + tw
        cur.append((i, w, tw))
    if cur:
        lines.append((cur, cur_w))
    y = max(0, (SUB_H - len(lines) * (size + 16)) // 2)
    for line, lw in lines:
        x = (W - lw) / 2
        for i, w, tw in line:
            d.text((x, y), w, font=font, fill="#FFD400" if i == active else "white", stroke_width=7, stroke_fill="black")
            x += tw + space
        y += size + 16
    img.save(path)


def send_telegram(video, caption):
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("  Telegram non configuré : vidéo disponible dans les artifacts GitHub.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVideo"
    with open(video, "rb") as f:
        r = requests.post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1000], "supports_streaming": "true"},
            files={"video": f},
            timeout=300,
        )
    r.raise_for_status()


# --------------------------------------------------------------------------
# Sujets et formats
# --------------------------------------------------------------------------
# Mots-clés en anglais (la bibliothèque de la NASA est en anglais). Pas de sujets avec des personnes.
TOPICS = [
    # Planètes et lunes
    "Jupiter", "Jupiter Great Red Spot", "Saturn rings", "Mars surface", "Mars dust storm", "Mars Olympus Mons",
    "Mars Valles Marineris", "Moon craters", "Moon far side", "Mercury planet", "Venus", "Neptune", "Uranus",
    "Pluto", "Charon", "Europa moon", "Titan moon", "Io volcano", "Ganymede", "Callisto", "Enceladus",
    "Triton", "Phobos", "Mimas", "Iapetus", "Miranda moon", "Ceres", "Vesta asteroid",
    # Soleil et phénomènes proches
    "Sun solar flare", "Sun corona", "solar eclipse", "sunspot", "aurora from space", "Earth from space",
    "Earth night lights", "hurricane from space", "transit of Venus", "Earth Moon Earthrise",
    # Petits corps
    "comet", "asteroid", "Bennu asteroid", "Ryugu asteroid", "Halley comet", "meteor shower", "Kuiper belt",
    # Nébuleuses
    "Hubble nebula", "Orion nebula", "Pillars of Creation", "Crab nebula", "Ring nebula", "Carina nebula",
    "Cat's Eye nebula", "Eagle nebula", "Horsehead nebula", "Helix nebula", "Lagoon nebula", "Butterfly nebula",
    "Tarantula nebula", "planetary nebula", "supernova remnant", "Cassiopeia A", "Veil nebula",
    # Galaxies et amas
    "spiral galaxy", "Andromeda galaxy", "Milky Way", "Sombrero galaxy", "Whirlpool galaxy", "Pinwheel galaxy",
    "Cartwheel galaxy", "Antennae galaxies", "galaxy cluster", "gravitational lensing", "globular cluster",
    "Pleiades", "James Webb deep field", "Stephan's Quintet", "Large Magellanic Cloud", "Centaurus A",
    # Objets extrêmes
    "black hole", "pulsar", "neutron star", "magnetar", "quasar", "supernova", "white dwarf", "Wolf-Rayet star",
    "star forming region", "protoplanetary disk",
    # Missions et engins
    "International Space Station", "Voyager", "Cassini Saturn", "Perseverance rover", "Curiosity rover",
    "Juno Jupiter", "New Horizons", "Parker Solar Probe", "Hubble Space Telescope", "James Webb telescope",
    "Chandra X-ray", "Spitzer infrared", "OSIRIS-REx", "Ingenuity helicopter", "Apollo lunar surface",
    "Space Shuttle", "Dawn spacecraft", "Rosetta comet", "Mars Reconnaissance Orbiter", "Lucy asteroid mission",
    # Exoplanètes
    "exoplanet", "exoplanet atmosphere", "TRAPPIST-1", "habitable zone",
]
PEOPLE_WORDS = ("astronaut", "crew", "commander", "portrait", "cosmonaut")

FORMATS = {
    "decouverte": (
        "« Ce que tu regardes vraiment » : explique ce que l'image montre et que l'œil ne voit pas "
        "(taille réelle, distance, nature de l'objet, ce qui s'y passe). La scène 1 pose une énigme sur l'image."
    ),
    "echelle": (
        "« L'échelle » : compare des tailles ou des distances avec des repères du quotidien (ballon, ville, "
        "trajet en voiture, avion...). N'utilise que des chiffres présents dans les descriptions fournies ou des "
        "valeurs très connues et sûres ; arrondis-les et dis « environ »."
    ),
    "quiz": (
        "« Quiz » : pose une question surprenante dans la scène 1, donne des indices dans les scènes 2 à 4, "
        "révèle la réponse dans l'avant-dernière scène et finis par une ouverture."
    ),
}

PROMPT = """Tu es auteur de shorts verticaux de vulgarisation scientifique sur l'espace (environ 50 secondes), \
racontés par une voix de femme posée et curieuse.
Langue : __LANG__. Tutoie le spectateur.
Sujet : __TOPIC__
Format imposé : __FORMAT__

Images disponibles (utilise leur numéro dans « image ») :
__IMAGES__

Histoires déjà faites (ne pas répéter) : __HISTORY__

Règles :
- Exactement 10 scènes. Chaque scène a une narration de 10 à 16 mots, phrases courtes, claires, sans jargon inutile. Le rythme est rapide.
- Chaque scène est associée à une image (numéro). Utilise un maximum d'images différentes : deux scènes qui se suivent n'ont jamais la même image.
- « hook » : une question courte et intrigante (9 mots maximum) affichée en gros au début. La narration de la scène 1 commence
  par poser cette même question à voix haute, puis enchaîne.
- « mouvement » de la caméra pour chaque scène, à choisir avec soin selon ce que dit la narration :
  « zoom_in » seulement quand la narration attire l'attention sur un détail ou un objet précis (3 scènes maximum) ;
  « zoom_out » quand elle parle de taille, de distance ou d'immensité, pour révéler l'ensemble ;
  « pan » pour une image large ou un déplacement ; « calme » le reste du temps (mouvement très léger).
  Ne mets jamais deux scènes de suite avec le même mouvement, sauf « calme ».
- N'invente AUCUN chiffre, date ou nom. Appuie-toi sur les descriptions fournies et sur des faits très connus et certains.
  En cas de doute, reste qualitatif.
- N'écris jamais « selon la NASA » ni « la NASA dit » : les explications sont les tiennes. Ne parle d'aucun logo.
- Termine par une question ouverte qui donne envie de répondre en commentaire (avec deux choix courts).

Réponds uniquement avec ce JSON :
{
  "title": "titre court et accrocheur",
  "hook": "question d'accroche très courte, 9 mots maximum",
  "scenes": [{"image": 0, "narration": "texte lu à voix haute", "mouvement": "zoom_in"}],
  "question": {"question": "question finale courte", "option_a": "choix A court", "option_b": "choix B court"},
  "description": "description courte pour la vidéo",
  "hashtags": ["#shorts", "#espace"]
}"""


# --------------------------------------------------------------------------
# 1. Images de la bibliothèque NASA (sans clé)
# --------------------------------------------------------------------------
NASA_SEARCH = "https://images-api.nasa.gov/search"
NASA_ASSET = "https://images-api.nasa.gov/asset/"


def nasa_get(url, params=None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
            print(f"  NASA : statut {r.status_code}, nouvel essai", file=sys.stderr)
        except requests.RequestException as e:
            print(f"  NASA : {e}, nouvel essai", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"La bibliothèque NASA ne répond pas ({url}).")


def clean_text(html):
    text = re.sub(r"<[^>]+>", " ", html or "")
    return re.sub(r"\s+", " ", text).strip()


def nasa_search(topic):
    raw = []
    for page in (1, 2):  # deux pages de résultats : plus de choix, donc moins de répétitions
        try:
            r = nasa_get(NASA_SEARCH, {"q": topic, "media_type": "image", "page_size": 60, "page": page})
            raw += r.json().get("collection", {}).get("items", [])
        except Exception as e:  # noqa: BLE001
            if page == 1:
                raise
            print(f"  page {page} indisponible : {e}", file=sys.stderr)
    found, seen = [], set()
    for it in raw:
        d = (it.get("data") or [{}])[0]
        nasa_id = d.get("nasa_id")
        desc = clean_text(d.get("description"))
        title = clean_text(d.get("title"))
        low = (title + " " + desc).lower()
        if not nasa_id or len(desc) < 80 or nasa_id in seen:
            continue
        seen.add(nasa_id)
        if "©" in desc or "copyright" in low:  # image possiblement d'un tiers
            continue
        if any(w in low for w in PEOPLE_WORDS):  # personnes identifiables : on évite
            continue
        found.append({"id": nasa_id, "title": title, "description": desc, "date": (d.get("date_created") or "")[:10]})
    return found


def best_asset(nasa_id):
    r = nasa_get(NASA_ASSET + urllib.parse.quote(nasa_id))
    hrefs = [
        i["href"] for i in r.json().get("collection", {}).get("items", [])
        if str(i.get("href", "")).lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    for tag in ("~large", "~medium", "~small", "~orig"):
        for h in hrefs:
            if tag in h:
                return h.replace("http://", "https://")
    return hrefs[0].replace("http://", "https://") if hrefs else None


def download_image(url, path):
    r = nasa_get(url)
    path.write_bytes(r.content)
    with Image.open(path) as im:
        return im.size


def ahash(path):
    """Empreinte visuelle 8x8 : deux photos presque identiques ont des empreintes très proches."""
    with Image.open(path) as im:
        g = im.convert("L").resize((8, 8))
    px = list(g.getdata())
    mean = sum(px) / 64
    return [1 if v > mean else 0 for v in px]


def too_similar(h, others, limit=9):
    return any(sum(a != b for a, b in zip(h, o)) <= limit for o in others)


def colorfulness(path):
    """Saturation moyenne (0 à 255) : une image en noir et blanc est proche de 0."""
    with Image.open(path) as im:
        small = im.convert("RGB").resize((64, 64))
    return ImageStat.Stat(small.convert("HSV")).mean[1]


MIN_COLOR = 25  # en dessous, l'image est considérée comme grise / noir et blanc


def collect_images(topic, used_ids, work, want=10):
    items = nasa_search(topic)
    random.shuffle(items)
    color, gray, hashes = [], [], []
    n = 0
    for it in items[:90]:
        if it["id"] in used_ids:
            continue
        try:
            url = best_asset(it["id"])
            if not url:
                continue
            n += 1
            path = work / f"nasa_{n}.jpg"
            w, h = download_image(url, path)
        except Exception as e:  # noqa: BLE001
            print(f"  image ignorée ({it['id']}) : {e}", file=sys.stderr)
            continue
        if min(w, h) < 600:
            continue
        h = ahash(path)
        if too_similar(h, hashes):  # presque la même photo qu'une déjà gardée
            continue
        hashes.append(h)
        item = {**it, "path": path}
        (color if colorfulness(path) >= MIN_COLOR else gray).append(item)
        if len(color) >= want:
            break
        time.sleep(0.3)
    chosen = color[:want]
    if len(chosen) < 5:  # pas assez d'images en couleur : on complète avec des grises
        chosen += gray[: 5 - len(chosen)]
    print(f"  {len(color)} image(s) en couleur, {len(gray)} grise(s) ignorée(s) ou en renfort")
    if len(chosen) < 3:
        raise RuntimeError(f"Pas assez d'images utilisables pour « {topic} » ({len(chosen)} trouvée(s)).")
    return chosen


def to_vertical(src, dst):
    """Image entière au centre d'un fond flou et assombri (les photos de l'espace sont souvent en paysage)."""
    img = Image.open(src).convert("RGB")
    img = ImageEnhance.Color(img).enhance(1.35)  # couleurs plus vives
    img = ImageEnhance.Contrast(img).enhance(1.08)
    bg = ImageOps.fit(img, (W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(30))
    bg = bg.point(lambda v: int(v * 0.45))
    w, h = img.size
    if w / h >= W / H:
        nw, nh = W, max(1, int(h * W / w))
    else:
        nw, nh = max(1, int(w * H / h)), H
    bg.paste(img.resize((nw, nh), Image.LANCZOS), ((W - nw) // 2, (H - nh) // 2))
    bg.save(dst)


# --------------------------------------------------------------------------
# 2. Scénario
# --------------------------------------------------------------------------
def story_is_valid(s, n_images):
    try:
        return (
            len(s["scenes"]) >= 8
            and all(sc["narration"] and isinstance(sc["image"], int) for sc in s["scenes"])
            and s["title"]
            and s["question"]["question"]
            and s["question"]["option_a"]
            and s["question"]["option_b"]
        )
    except (KeyError, TypeError):
        return False


def spread_images(scenes, n):
    """Chaque image sert une seule fois tant qu'il en reste ; jamais la même deux scènes de suite."""
    used = {}
    prev = None
    for sc in scenes:
        k = sc["image"]
        if used.get(k, 0) > 0 or k == prev:
            order = sorted(range(n), key=lambda j: (used.get(j, 0), (j - k) % n))
            k = next((j for j in order if j != prev), k)
        sc["image"] = k
        used[k] = used.get(k, 0) + 1
        prev = k


def fix_moves(scenes):
    """Mouvements de caméra valides ; pas deux fois le même d'affilée (sauf « calme ») ; 3 zoom_in maximum."""
    if scenes:
        scenes[0]["mouvement"] = "zoom_in"  # l'accroche démarre par un mouvement vers l'image
    prev, zoom_ins = None, 0
    for sc in scenes:
        m = sc.get("mouvement")
        if m not in MOVES:
            m = "calme"
        if m != "calme" and m == prev:
            m = "calme"
        if m == "zoom_in":
            zoom_ins += 1
            if zoom_ins > 3:
                m = "calme"
        sc["mouvement"] = m
        prev = m


def write_story(fmt, topic, imgs, history):
    listing = "\n".join(
        f"[{k}] {im['title']} ({im['date']}) : {im['description'][:500]}" for k, im in enumerate(imgs)
    )
    prompt = (
        PROMPT.replace("__LANG__", LANGUAGE)
        .replace("__TOPIC__", topic)
        .replace("__FORMAT__", FORMATS[fmt])
        .replace("__IMAGES__", listing)
        .replace("__HISTORY__", "; ".join(history[-30:]) or "aucune")
    )
    for _ in range(3):
        story = ask_llm(prompt)
        if story_is_valid(story, len(imgs)):
            for k, sc in enumerate(story["scenes"]):
                sc["image"] = sc["image"] % len(imgs)
                sc["narration"] = str(sc["narration"]).strip()
            story["scenes"] = story["scenes"][:10]
            spread_images(story["scenes"], len(imgs))
            fix_moves(story["scenes"])
            story["hook"] = str(story.get("hook") or story["title"]).strip()
            return story
    raise RuntimeError("Le LLM n'a pas renvoyé un scénario valide.")


# --------------------------------------------------------------------------
# 3. Voix de femme, carte finale, montage
# --------------------------------------------------------------------------
async def tts(text, path):
    """Écrit la voix dans `path` et renvoie les instants de chaque mot [(mot, début, fin)] si la voix les donne."""
    last = None
    for voice in list(VOICES):
        try:
            try:
                com = edge_tts.Communicate(text, voice, rate="-3%", boundary="WordBoundary")
            except TypeError:  # ancienne version d'edge-tts : pas de paramètre boundary
                com = edge_tts.Communicate(text, voice, rate="-3%")
            words = []
            with open(path, "wb") as f:
                async for chunk in com.stream():
                    if chunk["type"] == "audio":
                        f.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        a = chunk["offset"] / 1e7
                        words.append((chunk["text"], a, a + chunk["duration"] / 1e7))
            if path.stat().st_size == 0:
                raise RuntimeError("fichier audio vide")
            if voice != VOICES[0]:  # la voix qui marche passe en premier
                VOICES.remove(voice)
                VOICES.insert(0, voice)
            return words
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  voix {voice} indisponible : {e}", file=sys.stderr)
    raise RuntimeError(f"Aucune voix n'a fonctionné ({last}). Liste : edge-tts --list-voices")


def endcard_png(question, credit, path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 185))
    d = ImageDraw.Draw(img)
    fq, fo, ff, fc = load_font(72), load_font(62), load_font(54), load_font(40)
    y = 330
    y = draw_lines(d, wrap(d, question["question"], fq, W - 160), fq, 72, y) + 60
    for tag, opt in (("A", question["option_a"]), ("B", question["option_b"])):
        lines = wrap(d, f"{tag} : {opt}", fo, W - 240)
        h = len(lines) * (62 + 14) + 60
        d.rounded_rectangle([70, y, W - 70, y + h], radius=24, outline="white", width=5, fill=(0, 0, 0, 200))
        draw_lines(d, lines, fo, 62, y + 30)
        y += h + 50
    y = draw_lines(d, wrap(d, FOOTER, ff, W - 160), ff, 54, y + 30)
    bx0, by0, bx1, by1 = 240, y + 50, W - 240, y + 190
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=70, fill="#E62117", outline="white", width=5)
    fb = load_font(64)
    label = "ABONNE-TOI"
    tw = d.textlength(label, font=fb)
    d.text(((W - tw) / 2, by0 + 32), label, font=fb, fill="white")
    draw_lines(d, [credit], fc, 40, H - 220, fill="#cccccc", stroke=4)
    img.save(path)


MOVES = ("zoom_in", "zoom_out", "pan", "calme")


def focus_point(path):
    """Endroit le plus lumineux et coloré de l'image (fraction de la largeur et de la hauteur) :
    c'est là que la caméra zoome, pour viser l'objet intéressant plutôt que le vide."""
    with Image.open(path) as im:
        small = im.convert("RGB").resize((54, 96))
    hsv = small.convert("HSV")
    px, hp = small.load(), hsv.load()
    sx = sy = tot = 0.0
    for y in range(96):
        for x in range(54):
            lum = sum(px[x, y]) / 765.0
            wgt = (lum * (0.4 + hp[x, y][1] / 255.0)) ** 2
            sx, sy, tot = sx + wgt * x, sy + wgt * y, tot + wgt
    if tot <= 0:
        return 0.5, 0.5
    fx, fy = sx / tot / 53.0, sy / tot / 95.0
    return min(max(fx, 0.3), 0.7), min(max(fy, 0.35), 0.65)


def camera(move, frames, focus, idx):
    """Expressions zoompan (zoom, x, y) : mouvements doux avec départ et arrivée ralentis."""
    fx, fy = focus
    p = f"(on/{max(frames - 1, 1)})"
    ease = f"(3*pow({p},2)-2*pow({p},3))"
    cx = f"max(0,min(iw-iw/zoom,{fx:.3f}*iw-iw/zoom/2))"
    cy = f"max(0,min(ih-ih/zoom,{fy:.3f}*ih-ih/zoom/2))"
    if move == "zoom_in":
        return f"1.0+0.4*{ease}", cx, cy
    if move == "zoom_out":
        return f"1.4-0.4*{ease}", cx, cy
    if move == "pan":
        direction = f"{ease}" if idx % 2 == 0 else f"(1-{ease})"
        return "1.25", f"(iw-iw/zoom)*{direction}", cy
    return f"1.0+0.08*{ease}", cx, cy


def build_clip(img, audio, overlays, total, out, idx, move="calme", focus=(0.5, 0.5)):
    """Mouvement de caméra choisi pour la scène, sous-titres, fondus."""
    frames = int(total * FPS) + 1
    z, x, y = camera(move, frames, focus, idx)
    parts = [
        f"[0:v]scale=1620:2880,zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={W}x{H}:fps={FPS}[v0]"
    ]
    cur = "v0"
    for k, (_, a, b, oy) in enumerate(overlays):
        parts.append(f"[{cur}][{k + 1}:v]overlay=x=0:y={oy}:enable='between(t,{a:.2f},{b:.2f})'[s{k}]")
        cur = f"s{k}"
    parts.append(
        f"[{cur}]fade=t=in:st=0:d=0.25,fade=t=out:st={max(total - 0.25, 0):.2f}:d=0.25,format=yuv420p[vout]"
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(img)]
    for png, *_ in overlays:
        cmd += ["-i", str(png)]
    cmd += ["-i", str(audio)]
    cmd += [
        "-filter_complex", ";".join(parts),
        "-map", "[vout]", "-map", f"{len(overlays) + 1}:a",
        "-af", "apad", "-t", f"{total:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
        str(out),
    ]
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------
# 4. Musique de fond
# --------------------------------------------------------------------------
def make_ambient(path, duration):
    """Nappe douce « spatiale » générée par FFmpeg : aucun droit d'auteur, aucun téléchargement."""
    freqs = (110.0, 164.81, 246.94, 293.66)  # accord ouvert, calme
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for f in freqs:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={f}:duration={duration:.1f}:sample_rate=44100"]
    chain = (
        "[0:a][1:a][2:a][3:a]amix=inputs=4:duration=longest,volume=3,tremolo=f=0.15:d=0.5,"
        "lowpass=f=900,aecho=0.8:0.88:700|1300:0.35|0.25,aformat=channel_layouts=stereo[out]"
    )
    cmd += ["-filter_complex", chain, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "128k", str(path)]
    subprocess.run(cmd, check=True)
    return path


def pick_music(work, duration):
    tracks = []
    if MUSIC_DIR.is_dir():
        tracks = [p for p in MUSIC_DIR.iterdir() if p.suffix.lower() in (".mp3", ".wav", ".ogg", ".m4a")]
    if tracks:
        choice = random.choice(tracks)
        print(f"  musique : {choice.name}")
        return choice
    print("  musique : nappe générée (aucun fichier dans music/)")
    return make_ambient(work / "ambient.mp3", duration + 4)


def mix_music(video, music, out):
    """Musique en boucle, fondu d'entrée/sortie, baissée automatiquement quand la voix parle."""
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video)]
    ))
    chain = (
        f"[1:a]volume={MUSIC_VOLUME},afade=t=in:st=0:d=2,afade=t=out:st={max(dur - 2.5, 0):.2f}:d=2.5[m];"
        "[0:a]asplit=2[voice][sc];"
        "[m][sc]sidechaincompress=threshold=0.03:ratio=10:attack=30:release=600[duck];"
        "[voice][duck]amix=inputs=2:duration=first:dropout_transition=0,volume=2,alimiter=limit=0.95[a]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-stream_loop", "-1", "-i", str(music),
         "-filter_complex", chain, "-map", "0:v", "-map", "[a]", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.2f}", str(out)],
        check=True,
    )


# --------------------------------------------------------------------------
# 5. Rendu, historique, programme principal
# --------------------------------------------------------------------------
def render(story, imgs, work, final):
    work.mkdir(parents=True, exist_ok=True)
    verticals = []
    for k, im in enumerate(imgs):
        v = work / f"vertical_{k}.png"
        to_vertical(im["path"], v)
        verticals.append(v)
    credit = "Images : NASA"
    scenes = story["scenes"]
    foci = [focus_point(v) for v in verticals]
    clips = []
    for i, sc in enumerate(scenes):
        last = i == len(scenes) - 1
        print(f"  scène {i + 1}/{len(scenes)}")
        audio = work / f"voice_{i}.mp3"
        events = asyncio.run(tts(sc["narration"], audio))
        dur = audio_duration(audio)
        total = dur + (5.0 if last else 0.4)

        overlays = []
        timing = word_timings(sc["narration"], events, dur)
        tokens = [w for w, _, _ in timing]
        for g, grp in enumerate(group_words(len(tokens), tokens)):
            gwords = [tokens[j] for j in grp]
            nxt = timing[grp[-1] + 1][1] if grp[-1] + 1 < len(timing) else dur + 0.3
            for pos, j in enumerate(grp):
                a = timing[j][1]
                b = timing[grp[pos + 1]][1] if pos + 1 < len(grp) else min(max(timing[j][2] + 0.2, a + 0.15), nxt)
                if j == len(timing) - 1:
                    b = dur + 0.3
                png = work / f"kar_{i}_{g}_{pos}.png"
                karaoke_png(gwords, pos, png)
                overlays.append((png, a, b, SUB_Y))
        if i == 0:  # grosse question d'accroche pendant toute la première scène
            png = work / "hook.png"
            hook_png(story["hook"], png)
            overlays.append((png, 0.0, total, HOOK_Y))
        if last:
            png = work / "endcard.png"
            endcard_png(story["question"], credit, png)
            overlays.append((png, dur + 0.4, total, 0))

        clip = work / f"clip_{i}.mp4"
        build_clip(verticals[sc["image"]], audio, overlays, total, clip, i, sc["mouvement"], foci[sc["image"]])
        clips.append(clip)

    lst = work / "list.txt"
    lst.write_text("".join(f"file '{c.name}'\n" for c in clips))
    bare = work / "sans_musique.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(bare)],
        check=True,
    )
    try:
        dur = float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(bare)]
        ))
        mix_music(bare, pick_music(work, dur), final)
    except Exception as e:  # noqa: BLE001
        print(f"  musique impossible ({e}) : vidéo sans musique", file=sys.stderr)
        bare.replace(final)


def load_history():
    try:
        return json.loads(HISTORY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_history(history):
    HISTORY.write_text(json.dumps(history[-20000:], ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    history = load_history()
    used_ids = {h["id"] for h in history if "id" in h}
    titles = list(dict.fromkeys(h["title"] for h in history if "title" in h))
    n = VIDEOS_PER_RUN
    topics = random.sample(TOPICS, min(n, len(TOPICS)))
    formats = list(FORMATS)
    random.shuffle(formats)

    made = 0
    for i in range(n):
        topic, fmt = topics[i % len(topics)], formats[i % len(formats)]
        print(f"Short {i + 1}/{n} : {topic} ({fmt})")
        work = OUT / f"work_{i + 1}"
        try:
            work.mkdir(parents=True, exist_ok=True)
            imgs = collect_images(topic, used_ids, work)
            story = write_story(fmt, topic, imgs, titles)
            print(f"  « {story['title']} »")
            final = OUT / f"space_{i + 1}.mp4"
            render(story, imgs, work, final)
            ids = ", ".join(im["id"] for im in imgs)
            caption = (
                f"{story['title']}\n\n{story.get('description', '')}\n\n{' '.join(story.get('hashtags', []))}"
                f"\n\nImages : NASA ({ids})"
            )
            send_telegram(final, caption)
            for im in imgs:
                history.append({"id": im["id"], "title": story["title"], "topic": topic})
                used_ids.add(im["id"])
            titles.append(story["title"])
            save_history(history)
            made += 1
        except Exception as e:  # noqa: BLE001
            print(f"[!] Short {i + 1} échoué : {e}", file=sys.stderr)
    print(f"{made}/{n} shorts générés.")
    if made == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
