# Shorts « espace » (images NASA, voix de femme, musique douce)

Chaque jour, GitHub Actions génère 3 shorts verticaux : des images de la bibliothèque de la NASA, une voix
de femme en français, des sous-titres, une musique douce en fond, et une question finale à laquelle répondre en
commentaire. Les vidéos arrivent sur Telegram ; tu les regardes et tu publies toi-même.

Trois formats alternent : « Ce que tu regardes vraiment », « L'échelle » (comparaisons du quotidien) et « Quiz ».

## Mise en place (nouveau dépôt GitHub public)

1. Crée un dépôt public (par exemple `shorts-espace`).
2. Dépose à la racine : `space.py`, `requirements.txt`, `README.md`.
3. Crée le fichier `.github/workflows/space.yml` (« Add file > Create new file », tape ce chemin dans la case du nom,
   colle le contenu de `space.yml`).
4. Facultatif : dossier `music/` pour tes propres musiques (voir `LISEZMOI.txt`). Sans fichier, une nappe douce est générée.
5. **Secrets** (Settings > Secrets and variables > Actions, onglet Secrets) — à recréer, ils ne se copient pas d'un dépôt à l'autre :
   - `GEMINI_API_KEY`
   - `TELEGRAM_BOT_TOKEN` et `TELEGRAM_CHAT_ID`
   - facultatif, IA de secours : `LLM_API_KEY` (+ variables `LLM_BASE_URL`, `LLM_MODEL`), puis `LLM2_...`
6. Test : onglet Actions > « Shorts espace » > Run workflow. Compter 10 à 20 minutes.

Aucune clé d'images n'est nécessaire : la bibliothèque de la NASA est ouverte.

## Réglages (variables d'environnement, à ajouter dans `env:` du workflow)

| Variable | Défaut | Rôle |
|---|---|---|
| `VIDEOS_PER_RUN` | `3` | nombre de shorts par exécution |
| `TTS_VOICE` | `fr-FR-DeniseNeural,fr-FR-VivienneMultilingualNeural,...` | voix de femme, la première qui marche est utilisée (liste : `edge-tts --list-voices`) |
| `MUSIC_VOLUME` | `0.18` | volume de la musique (0 = aucune) |
| `LANGUAGE` | `français` | langue des textes |
| `FOOTER_TEXT` | `Dis-le en commentaire` | texte sous la question finale |

## Règles d'usage des images NASA (à respecter)

- Les images NASA ne sont généralement pas protégées par le droit d'auteur aux États-Unis, mais **la NASA doit être citée
  comme source** (la carte finale l'indique).
- Pas de logos NASA, et ne pas laisser croire que la NASA soutient la chaîne.
- Certaines images appartiennent à des tiers : le programme ignore celles qui portent « © » ou « copyright » et celles qui
  montrent des astronautes ou des équipages, mais **vérifie toujours** avant de publier.
- N'écris pas « selon la NASA » pour des explications écrites par une IA.
- Les autres agences (ESA, etc.) ont d'autres licences : ce programme n'utilise que la bibliothèque NASA.

## Qualité et monétisation

- Une IA peut se tromper sur des faits. Le texte s'appuie sur les descriptions de la NASA, mais **relis chaque vidéo**
  avant de publier, et jette celles qui sont fausses ou faibles.
- Pour la monétisation YouTube, du contenu répétitif sans apport personnel risque d'être refusé. Garde un angle à toi :
  titres, nom de série, réponses aux commentaires, sujets choisis par toi.
