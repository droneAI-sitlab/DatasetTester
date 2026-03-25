"""
Dataset Interpreter per test FunctionGemma su dataset JSONL.

Funzionalita principali:
- legge righe da datasets/<nome_file>
- invia l'input utente a FunctionGemma via ollama_client
- parse della risposta in istruzioni eseguibili
- confronto con le istruzioni attese nel dataset (tool_calls assistant)
- output realtime su terminale con colori + emoji
- salvataggio report testuale in RisultatiTest/<nome_file_report>

Uso esempio:
  python dataset_interpreter.py --dataset tello_dataset_FINAL.jsonl --start-line 1 --num-lines 50 --report report_test.txt
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from drone.ollama_client import (
	call_functiongemma_from_text,
	map_function_to_command,
	parse_model_output_to_executor_commands,
)


# ANSI colors
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_GREEN = "\033[92m"
ANSI_RED = "\033[91m"
ANSI_YELLOW = "\033[93m"
ANSI_CYAN = "\033[96m"


stop_requested = False


def handle_sigint(_signum, _frame) -> None:
	"""
	Richiesta di stop: non interrompe brutalmente la chiamata in corso.
	La richiesta viene applicata dopo il completamento dell'entry corrente.
	"""
	global stop_requested
	stop_requested = True
	print(f"\n{ANSI_YELLOW}🟡 Stop richiesto: completo la chiamata corrente e poi termino.{ANSI_RESET}")


def to_int_or_none(value) -> Optional[int]:
	try:
		if value is None:
			return None
		return int(value)
	except (TypeError, ValueError):
		return None


def extract_user_message(messages: list[dict]) -> Optional[str]:
	"""
	Estrae il messaggio utente dall'array messages.
	Usa l'ultimo messaggio con role='user'.
	"""
	user_text = None
	for msg in messages:
		if isinstance(msg, dict) and msg.get("role") == "user":
			content = msg.get("content", "")
			if isinstance(content, str):
				user_text = content.strip()
	return user_text


def _normalize_args_to_single_int(args: dict) -> Optional[int]:
	"""
	Estrae un solo argomento numerico, coerente con parse_model_output_to_executor_commands.
	"""
	if not args:
		return None

	for key in ("cm", "degrees", "arg", "argument", "value"):
		if key in args:
			return to_int_or_none(args[key])

	# fallback: primo valore disponibile
	first_value = next(iter(args.values()), None)
	return to_int_or_none(first_value)


def extract_expected_commands(messages: list[dict]) -> list[tuple[str, Optional[int]]]:
	"""
	Estrae i tool_calls attesi dal dataset (messaggi assistant).
	Ritorna lista di tuple (command_name_canonico, argument).
	"""
	expected: list[tuple[str, Optional[int]]] = []

	for msg in messages:
		if not isinstance(msg, dict) or msg.get("role") != "assistant":
			continue

		tool_calls = msg.get("tool_calls", [])
		if not isinstance(tool_calls, list):
			continue

		for call in tool_calls:
			if not isinstance(call, dict):
				continue

			function_block = call.get("function", {})
			if not isinstance(function_block, dict):
				continue

			fn_name = str(function_block.get("name", "")).strip()
			if not fn_name:
				continue

			raw_args = function_block.get("arguments", {})
			if isinstance(raw_args, str):
				try:
					raw_args = json.loads(raw_args)
				except json.JSONDecodeError:
					raw_args = {}
			if not isinstance(raw_args, dict):
				raw_args = {}

			canonical_name = map_function_to_command(fn_name)
			arg_value = _normalize_args_to_single_int(raw_args)
			expected.append((canonical_name, arg_value))

	return expected


def format_commands(commands: list[tuple[str, Optional[int]]]) -> str:
	if not commands:
		return "[]"
	chunks = []
	for name, arg in commands:
		if arg is None:
			chunks.append(f"{name}()")
		else:
			chunks.append(f"{name}({arg})")
	return "[" + ", ".join(chunks) + "]"


def ensure_report_path(report_name: str) -> Path:
	"""
	Crea (se necessario) la cartella RisultatiTest e ritorna il path file report.
	Se report_name non ha estensione, usa .txt.
	"""
	report_dir = Path("RisultatiTest")
	report_dir.mkdir(parents=True, exist_ok=True)

	safe_name = Path(report_name).name.strip()
	if not safe_name:
		safe_name = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
	if "." not in safe_name:
		safe_name = safe_name + ".txt"

	return report_dir / safe_name


def make_entry_report(
	dataset_line_no: int,
	raw_line: str,
	parsed_input: str,
	expected_commands: list[tuple[str, Optional[int]]],
	received_commands: list[tuple[str, Optional[int]]],
	requested_at: str,
	elapsed_ms: int,
	error: Optional[str] = None,
) -> tuple[bool, str]:
	"""
	Crea la sezione testuale report per una singola entry.
	"""
	is_match = error is None and expected_commands == received_commands
	status_emoji = "✅" if is_match else "❌"
	status_text = "MATCH" if is_match else "MISMATCH"

	lines = [
		"=" * 90,
		f"{status_emoji} Riga dataset: {dataset_line_no} | Stato: {status_text}",
		f"🕒 Timestamp richiesta Ollama: {requested_at}",
		f"⏱️ Durata richiesta: {elapsed_ms} ms",
		f"📥 Input parsato: {parsed_input}",
		f"🧱 Input raw JSONL: {raw_line}",
		f"🎯 Istruzioni attese: {format_commands(expected_commands)}",
		f"🤖 Istruzioni ricevute: {format_commands(received_commands)}",
	]

	if error:
		lines.append(f"⚠️ Errore: {error}")

	return is_match, "\n".join(lines) + "\n"


def build_mock_functiongemma_output(commands: list[tuple[str, Optional[int]]]) -> str:
	"""
	Crea una risposta mock nel formato FunctionGemma a partire da comandi canonici.
	Serve per test offline end-to-end del parser/confronto/report.
	"""
	parts: list[str] = []

	for cmd_name, arg in commands:
		if arg is None:
			arg_text = ""
		elif cmd_name in ("rotate_cw", "rotate_ccw"):
			arg_text = f"degrees:{arg}"
		else:
			arg_text = f"cm:{arg}"

		parts.append(f"<start_function_call>call:{cmd_name}{{{arg_text}}}<end_function_call>")

	return "".join(parts)


def main() -> int:
	parser = argparse.ArgumentParser(
		description="Esegue test dataset -> FunctionGemma -> parser -> confronto expected"
	)
	parser.add_argument(
		"--dataset",
		type=str,
		required=True,
		help="Nome file dataset presente in cartella datasets (es: tello_dataset_FINAL.jsonl)",
	)
	parser.add_argument(
		"--start-line",
		type=int,
		default=1,
		help="Riga (1-based) da cui iniziare nel file dataset",
	)
	parser.add_argument(
		"--num-lines",
		type=int,
		default=0,
		help="Quante righe testare dalla start-line (0 = fino a fine file)",
	)
	parser.add_argument(
		"--report",
		type=str,
		required=True,
		help="Nome file report da salvare nella cartella RisultatiTest",
	)
	parser.add_argument(
		"--offline",
		action="store_true",
		help="Modalita offline: non chiama Ollama, usa una risposta simulata basata sui comandi attesi",
	)
	parser.add_argument(
		"--offline-delay-ms",
		type=int,
		default=20,
		help="Ritardo simulato per richiesta in modalita offline (default: 20 ms)",
	)

	args = parser.parse_args()

	dataset_path = Path("datasets") / args.dataset
	if not dataset_path.exists():
		print(f"{ANSI_RED}❌ Dataset non trovato: {dataset_path}{ANSI_RESET}")
		return 1

	if args.start_line < 1:
		print(f"{ANSI_RED}❌ --start-line deve essere >= 1{ANSI_RESET}")
		return 1

	if args.num_lines < 0:
		print(f"{ANSI_RED}❌ --num-lines deve essere >= 0{ANSI_RESET}")
		return 1

	if args.offline_delay_ms < 0:
		print(f"{ANSI_RED}❌ --offline-delay-ms deve essere >= 0{ANSI_RESET}")
		return 1

	report_path = ensure_report_path(args.report)

	signal.signal(signal.SIGINT, handle_sigint)

	print(f"{ANSI_BOLD}{ANSI_CYAN}🚀 Avvio Dataset Interpreter{ANSI_RESET}")
	print(f"Dataset: {dataset_path}")
	print(f"Start line: {args.start_line}")
	print(f"Num lines: {'ALL' if args.num_lines == 0 else args.num_lines}")
	print(f"Mode: {'OFFLINE' if args.offline else 'ONLINE'}")
	print(f"Report: {report_path}\n")

	processed = 0
	matched = 0
	mismatched = 0
	failed = 0
	report_sections: list[str] = []

	end_line_inclusive = None
	if args.num_lines > 0:
		end_line_inclusive = args.start_line + args.num_lines - 1

	try:
		with dataset_path.open("r", encoding="utf-8") as f:
			for physical_line_no, raw_line in enumerate(f, start=1):
				if physical_line_no < args.start_line:
					continue
				if end_line_inclusive is not None and physical_line_no > end_line_inclusive:
					break

				if stop_requested:
					break

				raw_line_clean = raw_line.rstrip("\n")
				processed += 1

				if not raw_line_clean.strip():
					failed += 1
					_, section = make_entry_report(
						dataset_line_no=physical_line_no,
						raw_line=raw_line_clean,
						parsed_input="",
						expected_commands=[],
						received_commands=[],
						requested_at=datetime.now().isoformat(timespec="seconds"),
						elapsed_ms=0,
						error="Riga vuota",
					)
					report_sections.append(section)
					print(f"{ANSI_RED}❌ Riga {physical_line_no}: riga vuota{ANSI_RESET}")
					continue

				try:
					entry = json.loads(raw_line_clean)
				except json.JSONDecodeError as exc:
					failed += 1
					_, section = make_entry_report(
						dataset_line_no=physical_line_no,
						raw_line=raw_line_clean,
						parsed_input="",
						expected_commands=[],
						received_commands=[],
						requested_at=datetime.now().isoformat(timespec="seconds"),
						elapsed_ms=0,
						error=f"JSON decode error: {exc}",
					)
					report_sections.append(section)
					print(f"{ANSI_RED}❌ Riga {physical_line_no}: JSON non valido{ANSI_RESET}")
					continue

				messages = entry.get("messages", [])
				if not isinstance(messages, list):
					messages = []

				user_input = extract_user_message(messages) or ""
				expected_commands = extract_expected_commands(messages)

				requested_at_dt = datetime.now()
				requested_at = requested_at_dt.isoformat(timespec="seconds")
				t0 = time.perf_counter()
				if args.offline:
					time.sleep(args.offline_delay_ms / 1000)
					ok_llm = True
					llm_output = build_mock_functiongemma_output(expected_commands)
				else:
					ok_llm, llm_output = call_functiongemma_from_text(user_input)
				elapsed_ms = int((time.perf_counter() - t0) * 1000)

				if ok_llm:
					try:
						received_commands = parse_model_output_to_executor_commands(llm_output)
						error_text = None
					except Exception as exc:
						received_commands = []
						error_text = f"Parse output error: {exc}"
				else:
					received_commands = []
					error_text = f"Ollama error: {llm_output}"

				is_match, section = make_entry_report(
					dataset_line_no=physical_line_no,
					raw_line=raw_line_clean,
					parsed_input=user_input,
					expected_commands=expected_commands,
					received_commands=received_commands,
					requested_at=requested_at,
					elapsed_ms=elapsed_ms,
					error=error_text,
				)
				report_sections.append(section)

				if error_text:
					failed += 1
					print(
						f"{ANSI_RED}❌ Riga {physical_line_no}{ANSI_RESET} | "
						f"{ANSI_YELLOW}errore{ANSI_RESET} | "
						f"⏱️ {elapsed_ms} ms"
					)
				elif is_match:
					matched += 1
					print(
						f"{ANSI_GREEN}✅ Riga {physical_line_no}{ANSI_RESET} | "
						f"MATCH | ⏱️ {elapsed_ms} ms | "
						f"input='{user_input}'"
					)
				else:
					mismatched += 1
					print(
						f"{ANSI_RED}❌ Riga {physical_line_no}{ANSI_RESET} | "
						f"MISMATCH | ⏱️ {elapsed_ms} ms | "
						f"input='{user_input}'"
					)

				if stop_requested:
					print(f"{ANSI_YELLOW}🟡 Stop applicato: termino dopo questa entry.{ANSI_RESET}")
					break

	finally:
		total = processed
		summary = [
			"\n" + "#" * 90,
			"📊 REPORT FINALE",
			"".join(["=", "=" * 88]),
			"🧾 RIEPILOGO TERMINALE",
			f"📁 Dataset: {dataset_path}",
			f"🧾 Righe processate: {total}",
			f"✅ MATCH: {matched}",
			f"❌ MISMATCH: {mismatched}",
			f"⚠️ ERRORI: {failed}",
			f"🟡 STOP RICHIESTO: {'SI' if stop_requested else 'NO'}",
			f"🏁 ESITO: {'PASS ✅' if (mismatched == 0 and failed == 0 and total > 0) else 'FAIL ❌'}",
			"".join(["=", "=" * 88]),
			"🔚 FINE REPORT",
			"#" * 90 + "\n",
		]

		report_content = "\n".join(summary) + "\n" + "\n".join(report_sections)
		report_path.write_text(report_content, encoding="utf-8")

		print("\n" + f"{ANSI_BOLD}{ANSI_CYAN}📊 Report finale{ANSI_RESET}")
		print(f"Processate: {total}")
		print(f"{ANSI_GREEN}✅ Match: {matched}{ANSI_RESET}")
		print(f"{ANSI_RED}❌ Mismatch: {mismatched}{ANSI_RESET}")
		print(f"{ANSI_YELLOW}⚠️ Errori: {failed}{ANSI_RESET}")
		print(f"💾 Salvato in: {report_path}")

	if processed == 0:
		return 1
	if mismatched > 0 or failed > 0:
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
