# `researcher` — Analisi del progetto, gap verso il prodotto finito e strategia di lancio

*Analisi generata il 2026-07-13 sulla base del codice su `main` (commit `cb5ed18`).*

---

## 1. L'obiettivo dichiarato del progetto

Dal README: *"Turn a raw idea into a formal, citation-backed research synthesis — deterministically."*

Scomposto, l'obiettivo promette quattro cose:

1. **Input libero → documento formale**: da un pensiero grezzo a una sintesi accademica strutturata.
2. **Ogni claim citato e verificabile**: citazioni da letteratura peer-reviewed, recuperate live da 4 API accademiche.
3. **Determinismo/riproducibilità**: run come *artefatto*, non conversazione — trace completa, stessi input ⇒ stessi output.
4. **Auditabilità**: il documento può essere difeso (literature review, due diligence, grant application).

---

## 2. Stato attuale del lavoro — inventario

| Componente | Righe | Stato | Note |
|---|---|---|---|
| `research_pipeline.py` | 1.538 | ✅ Funzionante | Pipeline completa: decomposizione → retrieval → scoring → sintesi → validazione |
| `expansion_pipeline.py` | 852 | ✅ Funzionante | Espansione via citation graph di una sintesi esistente |
| `web2pdf/` (package) | ~1.150 | ✅ Funzionante | Crawler async → PDF, ben strutturato (8 moduli, pydantic, tracing) |
| Test automatici | 0 | ❌ Assenti | Nessun test, nessuna CI |
| Packaging | — | ❌ Assente | Solo `requirements.txt`; non installabile come pacchetto |
| UI | — | ❌ Assente | Solo CLI + `input()` interattivo |
| Documentazione | — | ⚠️ Parziale | README ottimo (livello portfolio), ma nessuna guida utente/troubleshooting |
| Run di esempio | 4+1 | ✅ Committate | Tutte del 3 maggio — poco dogfooding da allora |

**Verdetto sintetico**: il *motore* è a un livello sorprendentemente avanzato (~75% dell'obiettivo tecnico), ma il *guscio di prodotto* attorno al motore è a ~10%. Nel complesso il progetto è un **prototipo avanzato / pre-alpha**, non un prodotto: lo può usare solo chi è disposto a leggere il sorgente.

### Valutazione rispetto ai 4 punti dell'obiettivo

| Promessa | Raggiunta? | Evidenza |
|---|---|---|
| Input libero → documento formale | ✅ Sì | Le run in `runs/` producono survey strutturate multi-sezione con bibliografia |
| Ogni claim citato e verificabile | ⚠️ In parte | Le citazioni esistono e vengono validate come *raggiungibili*, ma **non viene verificato che il paper citato sostenga davvero il claim** (il vero problema delle allucinazioni) |
| Determinismo | ⚠️ Sovradichiarato | `temperature=0` + embeddings fissi + cache aiutano, ma: gli endpoint LLM condivisi non sono bit-deterministici; le API live cambiano risultati nel tempo (la cache mitiga solo entro il TTL); e la pipeline **muta `CONFIG` globale a runtime** (v. §5.1), quindi due run consecutive nello stesso processo possono differire. Più onesto: "riproducibile e auditabile" |
| Auditabilità | ✅ Sì | `trace.jsonl` + `papers_all.json` + `outline.json` + metadati LLM per run: è il punto più forte del progetto |

---

## 3. Punti di forza

### 3.1 Proposta di valore differenziante e reale
La combinazione **trace completa + run riproducibile + fonti verificabili + self-hosted** non ce l'ha nessuno dei "deep research" mainstream (ChatGPT, Gemini, Perplexity). È una nicchia difendibile: *"la deep research che puoi allegare a un audit"*.

### 3.2 Ingegneria del retrieval sopra la media
- 4 fonti gratuite con schema normalizzato (`Paper` TypedDict).
- Deduplicazione a 3 livelli (DOI → arXiv ID → titolo normalizzato), scelta del duplicato con più citazioni.
- Scoring composito con **normalizzazione logaritmica delle citazioni** (robusta agli outlier), recency, similarità semantica con embeddings locali.
- **MMR** per diversificare i top-K (evita 25 paper quasi identici).
- **Citation graph expansion** via Semantic Scholar batch API: recupera i paper seminali che le keyword-search mancano.
- **Query rewriting** automatico per i subtopic con pochi risultati.

Sono tecniche da sistema di information retrieval serio, applicate correttamente.

### 3.3 Sintesi gerarchica
Outline → scrittura per sezione → merge (+ self-reflection opzionale) risolve il problema della "piattezza" delle sintesi single-shot ed era esattamente ciò che il documento di ottimizzazione (`Ottimizzazione_Research_Pipeline.md`) prescriveva: le raccomandazioni di quel documento **sono state implementate quasi tutte** (singleton embedding, log-scaling citazioni, regex JSON extraction, tenacity/backoff, MECE nel prompt, sintesi gerarchica). Buon segnale di esecuzione disciplinata.

### 3.4 Controllo dei costi e osservabilità di base
`LLMStats` traccia chiamate/token/tempo per run e li scrive nei metadati del documento; troncamento configurabile degli abstract; fallback model su 429; cache SQLite con TTL. Il costo marginale di una run è ~zero (GitHub Models free tier + embeddings locali).

### 3.5 web2pdf è un buon cittadino
Crawler educato (robots.txt, rate limit, user-agent dichiarato), config validata con pydantic, architettura modulare pulita, stessa disciplina run-folder + trace. Qualità del codice superiore alla pipeline principale.

### 3.6 Riuso reale tra le pipeline
`expansion_pipeline.py` importa l'infrastruttura da `research_pipeline.py` invece di duplicarla. DRY rispettato.

---

## 4. Punti deboli

### 4.1 Critici (da sistemare prima di qualunque pubblicazione)

1. **Email personale hard-coded** — `CONFIG["pubmed_email"] = "itg.ekin@gmail.com"` (`research_pipeline.py:66`). Va in ogni richiesta NCBI ed è nel repo pubblico. Deve diventare variabile d'ambiente obbligatoria.
2. **Leak della API key nella trace** — `save_run()` serializza l'intero `CONFIG` dentro `trace.jsonl`, e `CONFIG` contiene `semantic_scholar_api_key` letta dall'ambiente. Chiunque abbia una key configurata e condivida una run **pubblica la propria key**. Le run sono perfino committate nel repo. Va redatto il config prima della serializzazione.
3. **Artefatti committati in git** — `cache.db` (5,2 MB di risposte API), `__pycache__/*.pyc` e l'intera cartella `runs/` sono tracciati. Il `.gitignore` li elenca ma è stato aggiunto *dopo*: i file restano tracciati (`git rm --cached` mai eseguito). Repo gonfio e cache stantia distribuita a chi clona.
4. **Zero test, zero CI** — 3.500 righe di logica non banale (dedup, scoring, MMR, parsing Markdown, diff-mode) senza una sola verifica automatica. Ogni refactor è una roulette.
5. **Configurazione = editare il sorgente** — il README stesso istruisce: *"Set your email in research_pipeline.py"*. Per un prodotto è squalificante: serve config file + flag CLI + env var.

### 4.2 Architetturali

6. **Stato globale mutabile** — `CONFIG` è un dict globale che viene mutato a runtime: il retry loop fa `CONFIG["min_year"] -= 5` e non lo ripristina mai; i flag CLI mutano `CONFIG` e `EXPANSION_CONFIG`; `LLM_STATS` è un singleton non thread-safe. Questo contraddice direttamente la promessa di determinismo e impedisce run parallele o l'uso come libreria.
7. **Monolite** — 1.538 righe in un file: client API, cache, scoring, prompt, orchestrazione, CLI tutti insieme. Ostacola test, riuso e onboarding di contributor.
8. **Lock-in su GitHub Models** — endpoint (`models.inference.ai.azure.com`) in corso di deprecazione a favore di `models.github.ai`, e il free tier ha rate limit severi (poche richieste/minuto e budget giornaliero): per uso pubblico è insufficiente. Serve un'astrazione provider (OpenAI / Anthropic / Ollama / LiteLLM).
9. **web2pdf non è integrato** — il README lo vende come "companion" per la grey literature, ma **i PDF crawlati non entrano mai nella pipeline di ricerca**: nessun ingestion, nessun indice. Oggi sono due prodotti separati che condividono solo lo stile.
10. **Connessioni SQLite mai chiuse** — `_init_cache()` apre una connessione nuova a ogni chiamata e nessuno fa `close()`. Con i thread pool si accumulano decine di connessioni aperte.

### 4.3 Di qualità dell'output (i più importanti per il valore percepito)

11. **Solo abstract, troncati a 300 caratteri** — la sintesi si basa su titolo + 300 caratteri di abstract. Per una "research synthesis" difendibile è poco: alto rischio di claim superficiali o sottilmente sbagliati. (Il full-text è in roadmap, correttamente.)
12. **Nessuna verifica claim↔citazione** — `validate_citations()` controlla che l'URL esista, non che il paper dica ciò che il testo gli attribuisce. È *il* problema di fiducia dei tool di questo tipo, e anche il più grande differenziatore possibile (v. §7, Fase 2).
13. **Rilevanza debole su temi non accademici** — la run demo su "lead generation con API e agenti AI" cita NumPy, il framework etico di Floridi e survey XAI: paper veri ma tangenti al tema. Su argomenti business/applicativi i database accademici restituiscono materiale laterale e la sintesi "stira" le fonti. Limite da dichiarare (o mitigare con fonti non accademiche — che è esattamente ciò che web2pdf potrebbe fare, v. punto 9).
14. **Scoring semantico contro il macro-topic, non il subtopic** — un paper perfetto per la sotto-domanda S4 ma lessicalmente lontano dal macro-argomento viene penalizzato. Meglio: similarità contro la domanda del proprio subtopic.
15. **Lingua incoerente** — prompt di sistema in italiano ⇒ output in italiano, paper in inglese, query "in inglese se possibile" solo nel rewrite. Serve un parametro `--lang`.
16. **Validazione via HTTP HEAD fragile** — molti publisher bloccano HEAD (403) ⇒ falsi negativi che sporcano il report citazioni. Meglio risolvere via Crossref/OpenAlex per DOI.

### 4.4 Minori
- `arxiv.Search.results()` è deprecato nella libreria `arxiv` (va usato `Client.results()`) — rischio rottura a un upgrade.
- Parsing JSON via regex `\{.*\}` invece di structured outputs / `response_format=json_object`.
- `already_fps` in `find_related_papers()` è calcolato e mai usato (dead code, con commento `# stub`).
- MMR ricalcola `cos_sim` coppia per coppia in loop Python: O(k·n) chiamate — va vettorizzato.
- Nessun supporto `NCBI_API_KEY` (senza key: 3 req/s su Entrez).
- `--list` e help della CLI funzionano, ma niente comando per riaprire/esportare una run.
- Nessun file `LICENSE` (il README dice "All rights reserved" — coerente ma da formalizzare).

---

## 5. Analisi del workflow

### 5.1 Workflow di sviluppo (com'è oggi)
- Tutto su `main`, commit misti (wip, feature, docs), nessuna PR, nessuna review, nessuna CI.
- Artefatti di run e cache committati insieme al codice.
- Documento di ottimizzazione tenuto nel repo come guida evolutiva: buona pratica, e le sue raccomandazioni risultano implementate.

**Da adottare**: branch + PR anche da soli (auto-review con diff), GitHub Actions con `ruff` + `pytest` a ogni push, pre-commit hook (ruff, controllo file > 1MB), `git rm --cached` per gli artefatti e — se il peso della history importa — `git filter-repo` per estirpare `cache.db`.

### 5.2 Workflow utente (com'è oggi)

```
clone → pip install -r requirements.txt → gh auth login → export GITHUB_TOKEN
      → EDITARE IL SORGENTE (email PubMed)            ← attrito grave
      → python research_pipeline.py "idea"
      → (primo avvio: download silenzioso di ~90MB di modello embeddings) ← sorpresa
      → attesa a log scorrevoli, senza stima di durata/costo
      → aprire runs/<ts>/synthesis.md a mano
      → (opzionale) python expansion_pipeline.py runs/<ts>/synthesis.md
```

Attriti principali: modifica del sorgente come configurazione, doppio requirements (`requirements.txt` + `requirements-web2pdf.txt` + playwright install), nessuna barra di progresso, nessuna stima pre-run, output raggiungibile solo via filesystem, nessun modo di riprendere una run interrotta.

**Il workflow target** (v. roadmap): `pipx install researcher` → `researcher config init` → `researcher run "idea" --lang en` → progress bar con stima token/tempo → `researcher open last` / `researcher export last --bibtex`.

---

## 6. Cosa manca per un "prodotto finito" — gap list prioritizzata

### P0 — Igiene e sicurezza (1–2 giorni, da fare comunque)
- [ ] Rimuovere da git `cache.db`, `__pycache__/`, `runs/` (`git rm -r --cached`) e valutare riscrittura history per il 5MB di cache.
- [ ] Email PubMed → `PUBMED_EMAIL` env var (errore chiaro se assente); supporto `NCBI_API_KEY`.
- [ ] **Redigere le chiavi dal `CONFIG` serializzato in `trace.jsonl`.**
- [ ] Ripristinare `CONFIG["min_year"]` dopo il retry loop (o meglio: config immutabile per-run).
- [ ] Aggiungere `LICENSE` (decisione: v. §8).

### P1 — Fondamenta da prodotto (1–2 settimane)
- [ ] `pyproject.toml` + console entry point (`researcher run|list|expand|export|config`); struttura a package (`researcher/{sources,scoring,synthesis,cli}.py`).
- [ ] Config: file TOML/YAML + override CLI + env var. Fine dell'editing del sorgente.
- [ ] Astrazione provider LLM (LiteLLM o wrapper proprio): GitHub Models, OpenAI, Anthropic, Ollama. Structured outputs dove disponibili.
- [ ] Test: unit (dedup, scoring, MMR, parse_synthesis, _apply_diff_to_content — sono funzioni pure, facili da coprire), integrazione con API mockate (`responses`/`vcrpy`), golden run su cache pre-registrata. CI GitHub Actions.
- [ ] Progress UI (`rich`), stima token/costo pre-run, run riprendibili (checkpoint per step su disco — la struttura run-folder già lo permette).
- [ ] Parametro lingua (`--lang it|en`), prompt esternalizzati in file template.
- [ ] Fix deprecation `arxiv`, chiusura connessioni SQLite (context manager o connessione per-thread).

### P2 — Valore differenziante (2–4 settimane)
- [ ] **Full-text open-access**: Unpaywall + arXiv PDF + PubMed Central OA, chunking per sezione. Sblocca sintesi profonde.
- [ ] **Verifica claim↔citazione**: per ogni frase citata, check di entailment (stesso LLM o modello NLI locale) contro l'abstract/full-text del paper citato; badge per claim ("verificato" / "debole" / "non supportato") nel documento. *Questa è la feature che nessun competitor consumer offre e che giustifica il posizionamento "difendibile in audit".*
- [ ] Contradiction detection tra fonti (già in roadmap) — si appoggia alla stessa infrastruttura NLI.
- [ ] Export: BibTeX + DOCX/LaTeX + RIS (Zotero/Mendeley).
- [ ] **Integrare web2pdf**: i PDF crawlati diventano una quinta sorgente ("grey literature") con ingestion testo → embedding → scoring nello stesso pool. Risolve anche la debolezza sui temi non accademici (§4.3.13).
- [ ] Harness di valutazione qualità: 10–15 topic golden, metriche (precision citazioni, coverage sotto-domande, % claim verificati) tracciate a ogni release.

### P3 — Superficie di prodotto (4–8 settimane)
- [ ] Web UI locale (FastAPI + HTMX o React) sopra `runs/`: lista run, viewer sintesi con citazioni cliccabili e stato di verifica, diff original/expanded, bottone "expand". La struttura a run-folder è già perfetta per questo (era in roadmap).
- [ ] Poi, eventualmente: versione hosted (auth, coda job, billing Stripe, limiti per piano).
- [ ] Docs: guida utente, galleria di esempi (3–4 sintesi pubbliche di qualità su temi accademici), troubleshooting, FAQ sulle limitazioni.
- [ ] Nome/brand: "researcher" è generico e non cercabile. Serve un nome proprio (dominio + PyPI + GitHub disponibili).

---

## 7. Per quale pubblico — e con quale posizionamento

### Segmenti target, in ordine di fit

| # | Segmento | Job-to-be-done | Disponibilità a pagare | Note |
|---|---|---|---|---|
| 1 | **Dottorandi / ricercatori / studenti magistrali** | Literature review preliminare, related-work scouting, esplorare un campo nuovo | Bassa (ma volume alto) | Il fit naturale: temi accademici = dove la pipeline rende meglio. Canale di adozione e credibilità |
| 2 | **Consulenti R&D / innovation manager / grant writer** | Stato dell'arte per proposte (Horizon EU, PNRR, SBIR), due diligence tecnologica, perizie | **Alta** | Qui l'audit trail vale denaro: il documento va *difeso* davanti a un valutatore. Segmento da monetizzare |
| 3 | **Analisti VC / technology scouting** | Validare rapidamente lo stato scientifico dietro una startup deep-tech | Alta | Run veloci + fonti verificabili = esattamente il loro flusso |
| 4 | **Medical writer / regulatory affairs** | Background scientifico per dossier (non clinico) | Alta | PubMed già integrato; richiede però la verifica claim↔citazione (P2) come prerequisito di credibilità |
| 5 | Giornalisti scientifici / divulgatori | Fact-checking e background con fonti | Media | Buon canale di visibilità |

**Anti-target** (da dichiarare esplicitamente): revisioni sistematiche formali (PRISMA/Cochrane) — la pipeline non fa screening dichiarato, criteri di inclusione, doppio revisore. Prometterlo distruggerebbe la credibilità; *assisterle* può essere una direzione futura.

### Posizionamento

> **"La deep research che puoi allegare a un audit."**
> Open, self-hosted, ogni claim tracciato fino alla fonte, ogni run riproducibile e ispezionabile.

Competitor: Elicit, Consensus, SciSpace, Scite, Undermind + le funzioni "deep research" di OpenAI/Google/Perplexity. Tutti chiusi, hosted, non riproducibili, senza trace. Il posizionamento realistico non è batterli in qualità di sintesi (impossibile da soli), ma essere **l'alternativa open e auditabile** — come Plausible vs Google Analytics. La verifica claim↔citazione (P2) è l'unica feature con cui si può anche *superarli* su una dimensione che conta.

### Modello di distribuzione consigliato

Dato che sei un solo sviluppatore con un portfolio da alimentare:

1. **Core open source** (Apache-2.0, oppure BSL se temi il free-riding) → trazione, stelle GitHub, credibilità, lead per consulenza. Il progetto è già scritto per essere mostrato (README portfolio-grade); tenerlo "all rights reserved" ne azzera il potenziale di distribuzione senza creare ricavi alternativi.
2. **Monetizzazione successiva**, solo se la trazione c'è: hosted tier (paghi per run, nessun setup), oppure feature "pro" (verifica claim, export DOCX, team workspace) a pagamento.
3. **Canali**: Show HN, r/PhD + r/AskAcademia, Twitter/X academico, un blog post tecnico "how it works" (la parte MMR + citation graph + determinismo è genuinamente interessante), 2–3 pilot con dottorandi/uffici grant universitari.

### Rischi principali

- **Rate limit / ToS delle API gratuite** (Semantic Scholar in primis) se l'uso scala → serve caching aggressivo, key registrate, eventualmente mirror OpenAlex.
- **Deprecazione GitHub Models endpoint** → risolto dall'astrazione provider (P1).
- **Rischio reputazionale da citazioni tangenti** (§4.3.13): una demo pubblica su un tema sbagliato può bruciare il posizionamento "verificabile". Mitigazione: esempi pubblici solo su temi accademici + disclaimer di dominio + verifica claim.
- **Costo LLM per l'hosted tier**: la sintesi gerarchica fa molte chiamate; il lavoro già fatto su troncamento/diff-mode aiuta, ma serve un budget per-run esplicito.

---

## 8. Riassunto esecutivo

**Cosa funziona**: il motore. Retrieval multi-fonte con dedup e scoring seri, sintesi gerarchica, citation graph, trace completa per run. La proposta di valore (riproducibilità + auditabilità) è reale e differenziante, e le raccomandazioni del documento di ottimizzazione interno sono state quasi tutte implementate.

**Cosa manca**: tutto ciò che sta attorno al motore. Packaging, test, configurazione senza toccare il sorgente, astrazione dal provider LLM, UI, export, e — sul piano del valore — full-text e verifica claim↔citazione. Più tre falle da chiudere subito: email personale nel codice, chiavi API serializzate nelle trace, artefatti (cache 5MB, run, pycache) committati.

**La mossa con il miglior rapporto valore/sforzo**: P0 (igiene, 2 giorni) → packaging + config + provider abstraction (P1) → **verifica claim↔citazione + integrazione web2pdf come quinta sorgente** (P2). A quel punto il progetto non è più "un altro tool di deep research", ma l'unico che dimostra che ogni frase è supportata dalla fonte citata — ed è esattamente ciò che il pubblico pagante (grant writer, due diligence, regulatory) compra.

**Stima onesta di maturità**: motore 75%, prodotto 10–15%. Con le fasi P0–P2 (≈4–6 settimane di lavoro focalizzato) si arriva a una beta pubblica credibile per il segmento 1; la monetizzazione (segmenti 2–4) ha senso solo dopo trazione e con la verifica claim come feature bandiera.
