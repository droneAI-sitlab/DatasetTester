# Guida Rapida - dataset_interpreter

Questo script testa un dataset JSONL inviando ogni input utente a FunctionGemma via Ollama, parsea i comandi restituiti e li confronta con i comandi attesi presenti nel dataset (assistant.tool_calls).

## Cosa fa

- Legge il dataset dalla cartella `datasets`.
- Esegue test da una riga iniziale specificata.
- Testa un numero definito di righe (oppure tutto il file).
- Mostra risultati in tempo reale nel terminale con colori + emoji.
- Salva sempre un report testuale in `RisultatiTest`.
- Supporta interruzione con Ctrl+C: completa la chiamata in corso e poi termina.

## Prerequisiti

### Modalita online

- Ollama attivo e raggiungibile.
- Modello FunctionGemma configurato in `.env` (tramite `OLLAMA_FUNCTIONGEMMA_MODEL` o fallback su `OLLAMA_MODEL`).
- Dataset JSONL presente in `datasets`.

### Modalita offline

- Nessun server richiesto.
- Dataset JSONL presente in `datasets`.
- La risposta del modello viene simulata a partire dai comandi attesi del dataset.

## Esecuzione

Dalla root del progetto:

```bash
python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 1 --num-lines 50 --report test_run_01.txt
```

Per test senza server Ollama disponibile:

```bash
python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 1 --num-lines 50 --report test_run_offline.txt --offline
```

In offline puoi simulare una latenza diversa:

```bash
python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 1 --num-lines 50 --report test_run_offline_slow.txt --offline --offline-delay-ms 120
```

## Parametri CLI

- `--dataset` (obbligatorio): nome file nella cartella `datasets`.
- `--start-line` (opzionale, default `1`): riga 1-based da cui iniziare.
- `--num-lines` (opzionale, default `0`): quante righe testare.
  - `0` significa: da `start-line` fino a fine file.
- `--report` (obbligatorio): nome file report da salvare in `RisultatiTest`.
  - Se non metti estensione, viene aggiunto `.txt`.
- `--offline` (opzionale): non chiama Ollama, simula la risposta FunctionGemma dai comandi attesi del dataset.
- `--offline-delay-ms` (opzionale, default `20`): ritardo simulato per ogni richiesta in offline.

## Comportamento durante l'esecuzione

- Output realtime nel terminale con stato riga per riga (`MATCH`, `MISMATCH`, `errore`), tempo in ms e input testato.
- Con `Ctrl+C` lo script non interrompe brutalmente la richiesta in corso: completa l'entry corrente e poi si ferma.
- Il report viene sempre scritto su disco in `RisultatiTest`, anche in caso di interruzione manuale.

## Esempi

Test da inizio file fino alla fine:

```bash
python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 1 --num-lines 0 --report report_completo
```

Test di un blocco specifico (100 righe da riga 201):

```bash
python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 201 --num-lines 100 --report report_blocco_201_300.txt
```

## Contenuto report

Per ogni riga testata il report include:

- Numero riga dataset.
- Input parsato (testo utente inviato al modello).
- Input raw (riga JSONL completa).
- Istruzioni attese (dal training dataset).
- Istruzioni ricevute (da FunctionGemma, dopo parsing).
- Esito confronto: MATCH/MISMATCH.
- Timestamp richiesta a Ollama.
- Durata chiamata in millisecondi.
- Eventuale errore.

In coda viene aggiunto un riepilogo finale con conteggi di match, mismatch, errori e stato PASS/FAIL.

## Exit code

- `0`: test conclusi senza mismatch/errori.
- `1`: nessuna riga processata oppure presenti mismatch/errori.

## Note pratiche

- In offline e normale aspettarsi molti `MATCH`, perche la risposta e costruita dai comandi attesi: e utile per validare pipeline, parsing, report e gestione interruzioni.
- In online il confronto misura davvero il comportamento del modello su quel dataset.
- Il parametro `--dataset` accetta il nome file presente nella cartella `datasets` (non il path assoluto).
