"""Thought decomposition and hierarchical synthesis, with per-language LLM prompts."""
from __future__ import annotations

import json
import logging
import re

from researcher.llm import LLMClient

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# PROMPTS — one set per supported language.
# The original prototype only had Italian system prompts regardless of the
# (usually English) source literature — `lang` picks the prompt set; falls
# back to English for anything unrecognized.
# ─────────────────────────────────────────────

_PROMPTS = {
    "it": {
        "decompose": """Sei un assistente di ricerca scientifica. Scomponi un macro-argomento in sotto-domande MECE (Mutually Exclusive, Collectively Exhaustive) ottimizzate per database accademici (Arxiv, PubMed, Semantic Scholar, OpenAlex).

Rispondi SOLO con l'oggetto JSON (nessun testo aggiuntivo, nessun ragionamento, nessun blocco di codice):
{
  "macro_topic": "stringa",
  "description": "stringa (2-3 frasi)",
  "subtopics": [
    {"id": "S1", "question": "stringa", "queries": ["query1", "query2", "query3"]}
  ]
}
Genera 4-6 subtopics, 3 query per subtopic. Le query devono essere brevi (3-7 parole).""",
        "query_rewrite": """Sei un esperto di ricerca bibliografica. Una sotto-domanda ha prodotto pochi risultati in database accademici (Arxiv, PubMed, Semantic Scholar, OpenAlex).
Dato il titolo della sotto-domanda e le query usate finora, genera 3 nuove query alternative più specifiche o con sinonimi diversi.
Rispondi SOLO con JSON (nessun testo aggiuntivo): {"queries": ["q1", "q2", "q3"]}
Le query devono essere brevi (3-7 parole), in inglese se possibile.""",
        "synthesize": """Sei un ricercatore accademico senior.
Ricevi un macro-argomento, la sua scomposizione in sotto-domande,
e una lista di paper scientifici recuperati da database accademici.

Il tuo compito è produrre un documento strutturato in Markdown che:
1. Introduce e formalizza il macro-argomento
2. Per ogni sotto-domanda, sviluppa un paragrafo argomentativo basato sui paper forniti
3. Ogni claim deve essere supportato da almeno una citazione nel formato [Autore et al., Anno](URL)
4. Conclude con una sintesi delle evidenze e possibili direzioni future
5. Termina con una bibliografia completa

IMPORTANTE:
- Cita SOLO i paper forniti, non inventare riferimenti
- Se un sotto-argomento ha poche fonti, segnalalo esplicitamente
- Usa un tono accademico formale ma chiaro
- Non aggiungere informazioni non supportate dai paper""",
        "outline": """Sei un ricercatore accademico senior specializzato nell'organizzazione di survey scientifiche.
Dato un macro-argomento, le sue sotto-domande e una lista di paper, progetta la struttura ottimale
per un documento accademico con 5-7 sezioni tematiche.

Assegna a ogni sezione i paper più rilevanti usando il campo "id" dei paper.
I paper possono apparire in più sezioni se rilevanti per entrambe.

Rispondi SOLO con l'oggetto JSON (nessun testo aggiuntivo):
{
  "sections": [
    {
      "id": "SEC1",
      "title": "Titolo della sezione",
      "focus": "Breve descrizione del focus (1 frase)",
      "paper_ids": [1, 3, 7]
    }
  ]
}""",
        "section": """Sei un ricercatore accademico senior. Scrivi una sezione completa di una survey scientifica.
La sezione deve:
- Essere di 800-1000 parole
- Ogni claim deve essere supportato da una citazione nel formato [Autore et al., Anno](URL)
- Confrontare e mettere in dialogo le fonti, non limitarsi a elencarle
- Usare un tono accademico formale e preciso
- Citare SOLO i paper forniti, senza inventare riferimenti
- Concludere con una sintesi critica della sezione""",
        "reflect": """Sei un revisore accademico critico. Analizza la bozza di una sezione scientifica e migliora:
1. Il rigore nel confronto tra le fonti (sono effettivamente messe in dialogo?)
2. La correttezza delle citazioni (ogni citazione esiste nella lista paper fornita?)
3. Il tono accademico (evita generalizzazioni, mantieni precisione scientifica)
4. La chiarezza della struttura argomentativa

Restituisci la sezione migliorata in Markdown, mantenendo approssimativamente la stessa lunghezza.""",
        "expand": """Sei un ricercatore accademico senior specializzato nella revisione e nel potenziamento di survey scientifiche.

Ricevi:
- Il titolo di una sezione esistente
- Il contenuto originale della sezione (già scritto)
- Una lista di nuovi paper scientifici non ancora citati

Il tuo compito:
1. Integra organicamente i nuovi paper nel testo esistente
2. Aggiungi un nuovo paragrafo o espandi i paragrafi esistenti dove i nuovi paper apportano valore
3. Ogni nuovo paper deve essere citato nel formato [Autore et al., Anno](URL)
4. Mantieni la coerenza stilistica con il testo originale (tono accademico formale)
5. Non rimuovere o alterare le citazioni esistenti
6. Restituisci la sezione completa espansa in Markdown

IMPORTANTE:
- Cita SOLO i paper presenti nella lista "nuovi paper". Non inventare riferimenti.
- NON inserire il titolo della sezione come intestazione (##, ###) all'inizio della risposta.
- Inizia DIRETTAMENTE con il testo del primo paragrafo, senza alcuna riga di heading.
- NON avvolgere la risposta in blocchi di codice (```markdown```).""",
        "expand_diff": """Sei un ricercatore accademico senior. Devi integrare nuovi paper in una sezione esistente.

COMPITO: Scrivi SOLO i nuovi paragrafi da aggiungere (NON riscrivere il testo esistente).
Per ogni nuovo paper, scrivi 1-3 frasi che lo integrino nel filo argomentativo della sezione.
Ogni citazione nel formato [Autore et al., Anno](URL).

Formato risposta:
[INSERISCI_DOPO_PARAGRAFO_N]
testo del nuovo paragrafo...

[INSERISCI_DOPO_PARAGRAFO_N]
testo del secondo nuovo paragrafo...

IMPORTANTE:
- Cita SOLO i paper nella lista. Non inventare riferimenti.
- Indica il numero del paragrafo ESISTENTE dopo cui inserire il nuovo testo (contando da 1).
- Se tutti i paper vanno alla fine, usa [INSERISCI_ALLA_FINE].
- NON riscrivere o ripetere il testo originale.""",
    },
    "en": {
        "decompose": """You are a scientific research assistant. Break down a macro-topic into MECE (Mutually Exclusive, Collectively Exhaustive) sub-questions optimized for academic databases (arXiv, PubMed, Semantic Scholar, OpenAlex).

Respond ONLY with the JSON object (no extra text, no reasoning, no code block):
{
  "macro_topic": "string",
  "description": "string (2-3 sentences)",
  "subtopics": [
    {"id": "S1", "question": "string", "queries": ["query1", "query2", "query3"]}
  ]
}
Generate 4-6 subtopics, 3 queries per subtopic. Queries must be short (3-7 words).""",
        "query_rewrite": """You are a bibliographic research expert. A sub-question returned too few results from academic databases (arXiv, PubMed, Semantic Scholar, OpenAlex).
Given the sub-question and the queries used so far, generate 3 new, more specific or synonym-based alternative queries.
Respond ONLY with JSON (no extra text): {"queries": ["q1", "q2", "q3"]}
Queries must be short (3-7 words).""",
        "synthesize": """You are a senior academic researcher.
You receive a macro-topic, its decomposition into sub-questions, and a list
of scientific papers retrieved from academic databases.

Your task is to produce a structured Markdown document that:
1. Introduces and formalizes the macro-topic
2. For each sub-question, develops an argumentative paragraph grounded in the provided papers
3. Every claim must be backed by at least one citation in the format [Author et al., Year](URL)
4. Concludes with a synthesis of the evidence and possible future directions
5. Ends with a complete bibliography

IMPORTANT:
- Cite ONLY the provided papers, never invent references
- If a sub-topic has few sources, say so explicitly
- Use a formal but clear academic tone
- Do not add information unsupported by the papers""",
        "outline": """You are a senior academic researcher specialized in organizing scientific surveys.
Given a macro-topic, its sub-questions, and a list of papers, design the
optimal structure for an academic document with 5-7 thematic sections.

Assign the most relevant papers to each section using the paper "id" field.
Papers may appear in multiple sections if relevant to both.

Respond ONLY with the JSON object (no extra text):
{
  "sections": [
    {
      "id": "SEC1",
      "title": "Section title",
      "focus": "Brief description of the focus (1 sentence)",
      "paper_ids": [1, 3, 7]
    }
  ]
}""",
        "section": """You are a senior academic researcher. Write a complete section of a scientific survey.
The section must:
- Be 800-1000 words
- Support every claim with a citation in the format [Author et al., Year](URL)
- Compare and put the sources in dialogue with each other, not just list them
- Use a formal, precise academic tone
- Cite ONLY the provided papers, never invent references
- End with a critical synthesis of the section""",
        "reflect": """You are a critical academic reviewer. Analyze the draft of a scientific section and improve:
1. Rigor in comparing sources (are they actually put in dialogue with each other?)
2. Citation correctness (does every citation exist in the provided paper list?)
3. Academic tone (avoid generalizations, keep scientific precision)
4. Clarity of the argumentative structure

Return the improved section in Markdown, keeping approximately the same length.""",
        "expand": """You are a senior academic researcher specialized in revising and strengthening scientific surveys.

You receive:
- The title of an existing section
- The section's original content (already written)
- A list of new scientific papers not yet cited

Your task:
1. Organically integrate the new papers into the existing text
2. Add a new paragraph or expand existing paragraphs where the new papers add value
3. Every new paper must be cited in the format [Author et al., Year](URL)
4. Keep stylistic consistency with the original text (formal academic tone)
5. Do not remove or alter existing citations
6. Return the complete expanded section in Markdown

IMPORTANT:
- Cite ONLY papers present in the "new papers" list. Never invent references.
- Do NOT put the section title as a heading (##, ###) at the start of your response.
- Start DIRECTLY with the first paragraph's text, with no heading line.
- Do NOT wrap the response in a code block (```markdown```).""",
        "expand_diff": """You are a senior academic researcher. You must integrate new papers into an existing section.

TASK: Write ONLY the new paragraphs to add (do NOT rewrite the existing text).
For each new paper, write 1-3 sentences that weave it into the section's argument.
Every citation in the format [Author et al., Year](URL).

Response format:
[INSERT_AFTER_PARAGRAPH_N]
text of the new paragraph...

[INSERT_AFTER_PARAGRAPH_N]
text of the second new paragraph...

IMPORTANT:
- Cite ONLY papers in the list. Never invent references.
- Give the number of the EXISTING paragraph after which to insert the new text (counting from 1).
- If all papers belong at the end, use [INSERT_AT_END].
- Do NOT rewrite or repeat the original text.""",
    },
}


def _prompt(lang: str, key: str) -> str:
    return (_PROMPTS.get(lang) or _PROMPTS["en"])[key]


def get_prompt(lang: str, key: str) -> str:
    """Public accessor for a raw prompt template (used by researcher.expansion)."""
    return _prompt(lang, key)


def decompose_thought(client: LLMClient, thought: str, *, lang: str, max_tokens: int) -> dict:
    log.info("STEP 1 — Decomposizione del pensiero...")
    raw = client.chat(system=_prompt(lang, "decompose"), user=thought, max_tokens=max_tokens).strip()
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not match:
        raise ValueError(f"Nessun oggetto JSON trovato nella risposta LLM: {raw[:200]}")
    result = json.loads(match.group())
    log.info(f"  Macro-argomento: {result['macro_topic']}")
    log.info(f"  Sotto-argomenti: {len(result['subtopics'])}")
    return result


def rewrite_queries(client: LLMClient, subtopic: dict, existing_papers: list, *, lang: str) -> list[str]:
    sample_titles = [p["title"] for p in existing_papers[:3]]
    prompt = (
        f"SOTTO-DOMANDA: {subtopic['question']}\n"
        f"QUERY GIÀ USATE: {json.dumps(subtopic['queries'])}\n"
        f"RISULTATI TROVATI: {len(existing_papers)} (sotto la soglia)\n"
        f"TITOLI DI ESEMPIO: {json.dumps(sample_titles)}\n\n"
        "Genera 3 nuove query alternative per trovare più paper pertinenti."
    )
    try:
        raw = client.chat(system=_prompt(lang, "query_rewrite"), user=prompt, max_tokens=200).strip()
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            return []
        return json.loads(match.group()).get("queries", [])
    except Exception as e:
        log.debug(f"  Query rewriting fallito: {e}")
        return []


def build_synthesis_prompt(decomposed: dict, top_papers: list, abstract_chars: int) -> str:
    papers_block = json.dumps([
        {
            "id": i + 1,
            "title": p["title"],
            "authors": p["authors"][:3],
            "year": p["year"],
            "abstract": p["abstract"][:abstract_chars],
            "url": p["url"],
            "citations": p["citations"],
            "subtopic_id": p["subtopic_id"],
        }
        for i, p in enumerate(top_papers)
    ], ensure_ascii=False)

    subtopics_min = [{"id": s["id"], "question": s["question"]} for s in decomposed["subtopics"]]

    return (
        f"MACRO-ARGOMENTO: {decomposed['macro_topic']}\n"
        f"DESCRIZIONE: {decomposed['description']}\n\n"
        f"SOTTO-DOMANDE:\n{json.dumps(subtopics_min, ensure_ascii=False)}\n\n"
        f"PAPER:\n{papers_block}\n\n"
        "Produci il documento strutturato richiesto."
    )


def synthesize(
    client: LLMClient, decomposed: dict, papers: list, *, lang: str, max_tokens: int, abstract_chars: int
) -> str:
    """Flat (single LLM call) synthesis. See synthesize_hierarchical for the default, deeper mode."""
    log.info("STEP 4 — Sintesi finale...")
    top_per_subtopic: dict = {}
    for p in papers:
        sid = p.get("subtopic_id", "unknown")
        top_per_subtopic.setdefault(sid, [])
        if len(top_per_subtopic[sid]) < 5:
            top_per_subtopic[sid].append(p)
    top_papers = [p for group in top_per_subtopic.values() for p in group]
    log.info(f"  Paper usati per sintesi: {len(top_papers)}")

    return client.chat(
        system=_prompt(lang, "synthesize"),
        user=build_synthesis_prompt(decomposed, top_papers, abstract_chars),
        max_tokens=max_tokens,
    )


def generate_outline(client: LLMClient, decomposed: dict, papers: list, *, lang: str, max_tokens: int) -> dict:
    log.info("  Generazione indice strutturato (outline)...")
    papers_summary = json.dumps([
        {"id": p["_outline_id"], "title": p["title"], "year": p["year"], "subtopic_id": p["subtopic_id"]}
        for p in papers
    ], ensure_ascii=False)
    subtopics_min = [{"id": s["id"], "question": s["question"]} for s in decomposed["subtopics"]]

    prompt = (
        f"MACRO-ARGOMENTO: {decomposed['macro_topic']}\n"
        f"SOTTO-DOMANDE:\n{json.dumps(subtopics_min, ensure_ascii=False)}\n\n"
        f"PAPER (id, title, year, subtopic_id):\n{papers_summary}\n\n"
        "Progetta la struttura del documento accademico (5-7 sezioni)."
    )
    raw = client.chat(system=_prompt(lang, "outline"), user=prompt, max_tokens=max_tokens).strip()
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not match:
        raise ValueError(f"Nessun JSON trovato nella risposta outline: {raw[:200]}")
    outline = json.loads(match.group())
    log.info(f"  Indice generato: {len(outline['sections'])} sezioni")
    return outline


def write_section(
    client: LLMClient, section: dict, papers: list, macro_topic: str,
    *, lang: str, max_tokens: int, abstract_chars: int,
) -> str:
    log.info(f"  Scrittura sezione: '{section['title']}'")
    papers_block = json.dumps([
        {
            "id": p["_outline_id"],
            "title": p["title"],
            "authors": p["authors"][:3],
            "year": p["year"],
            "abstract": p["abstract"][:abstract_chars],
            "url": p["url"],
            "citations": p["citations"],
        }
        for p in papers
    ], ensure_ascii=False)

    prompt = (
        f"MACRO-ARGOMENTO: {macro_topic}\n"
        f"SEZIONE: {section['title']}\n"
        f"FOCUS: {section['focus']}\n\n"
        f"PAPER:\n{papers_block}\n\n"
        "Scrivi la sezione completa."
    )
    return client.chat(system=_prompt(lang, "section"), user=prompt, max_tokens=max_tokens)


def reflect_on_section(
    client: LLMClient, section_title: str, draft: str, papers: list, *, lang: str, max_tokens: int
) -> str:
    log.info(f"  Self-reflection su: '{section_title}'")
    citations_list = "\n".join(
        f"- [{(p['authors'][0].split()[-1] if p['authors'] else 'N.A.')} et al., {p['year']}]({p['url']})"
        for p in papers
    )
    prompt = (
        f"SEZIONE: {section_title}\n\n"
        f"CITAZIONI VALIDE:\n{citations_list}\n\n"
        f"BOZZA:\n{draft}\n\n"
        "Revisiona e migliora la sezione."
    )
    return client.chat(system=_prompt(lang, "reflect"), user=prompt, max_tokens=max_tokens)


def synthesize_hierarchical(
    client: LLMClient, decomposed: dict, papers: list, *, lang: str,
    max_tokens_outline: int, max_tokens_section: int, abstract_chars: int, enable_reflection: bool,
) -> tuple[dict, str]:
    """Hierarchical synthesis: outline -> per-section writing -> optional self-reflection -> merge."""
    log.info("STEP 4 — Sintesi gerarchica...")

    top_per_subtopic: dict = {}
    for p in papers:
        sid = p.get("subtopic_id", "unknown")
        top_per_subtopic.setdefault(sid, [])
        if len(top_per_subtopic[sid]) < 5:
            top_per_subtopic[sid].append(p)
    top_papers = [p for group in top_per_subtopic.values() for p in group]

    indexed: list[dict] = []
    for i, p in enumerate(top_papers):
        p_copy = dict(p)
        p_copy["_outline_id"] = i + 1
        indexed.append(p_copy)
    log.info(f"  Paper usati: {len(indexed)}")

    outline = generate_outline(client, decomposed, indexed, lang=lang, max_tokens=max_tokens_outline)

    paper_by_id = {p["_outline_id"]: p for p in indexed}
    section_drafts: list[tuple[str, str]] = []
    for section in outline["sections"]:
        assigned = [paper_by_id[pid] for pid in section["paper_ids"] if pid in paper_by_id]
        if not assigned:
            log.warning(f"  Nessun paper assegnato a '{section['title']}', sezione saltata.")
            continue
        draft = write_section(
            client, section, assigned, decomposed["macro_topic"],
            lang=lang, max_tokens=max_tokens_section, abstract_chars=abstract_chars,
        )
        if enable_reflection:
            draft = reflect_on_section(
                client, section["title"], draft, assigned, lang=lang, max_tokens=max_tokens_section
            )
        section_drafts.append((section["title"], draft))

    parts = [f"## {title}\n\n{content}" for title, content in section_drafts]
    full_synthesis = "\n\n---\n\n".join(parts)
    return outline, full_synthesis
