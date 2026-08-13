"""
Utilities for normalizing chat history and rewriting follow-up queries.
"""

import os
import re

import config


class ContextProcessor:
    """
    Manage chat context compression and query rewriting for follow-up questions.

    This class handles:
        - Normalizing Persian text for consistent comparison
        - Converting chat history into structured text blocks
        - Summarizing older turns when the context window exceeds limits
        - Rewriting user queries that reference previous context
    """

    # Patterns for detecting topic switches
    TOPIC_SWITCH_RE = re.compile(
        r'\b(یه سوال دیگه|سوال دیگه|موضوع دیگه|یه چیز دیگه|بریم سراغ|راجع به|درباره‌ی|درباره|در مورد|چی داری|چی دارید|کجاست|آدرس|ساعت کاری|تلفن|حضوری|راستی|ضمناً|به جز این|غیر از این)\b'
    )

    # Patterns for plural references that may indicate a list of items
    TOPIC_PLURAL_RE = re.compile(
        r'\b(اینا|این‌ها|کدومش|کدومشون|همشون)\b|\b(?:قیمت|رنگ|موجودی|سایز|عکس|مشخصات|آدرس|تلفن|کد)(ش|شون)\b',
        re.IGNORECASE
    )

    # Pattern to detect technical product codes (e.g., ABC123)
    TECHNICAL_CODE_RE = re.compile(r'\b[A-Z]{1,4}\d+[A-Z0-9]*\b')

    # Pattern for acronyms (3-5 uppercase letters)
    ACRONYM_RE = re.compile(r'\b[A-Z]{3,5}\b', re.IGNORECASE)

    # Patterns for contextual references (pronouns, demonstratives, possessive suffixes)
    CONTEXT_INDICATORS_RE = re.compile(
        r'\b(این|اون|همین|همون|اینا|این‌ها|آن‌ها|اونا|کدوم|کدومش|کدومشون|بش|بهش|بهم|بهشون|باهش|باهاش|دیگه|قبلی|قبلیه|قبلی‌ها|بعدی|دومی|سومی|آخرین|آخرینش)\b|\b(قیمت|رنگ|سایز|عکس|آدرس|موجودی|تلفن|مشخصات)(ش|شون)\b',
        re.IGNORECASE
    )

    def __init__(self, llm_model, max_turns: int = 4):
        """
        Initialize the context processor with an LLM instance and turn limit.

        Args:
            llm_model: The LLM instance used for summarization and rewriting.
            max_turns: Maximum number of recent turns to keep before summarizing.
        """
        self.model = llm_model
        self.max_turns = max_turns
        self.summarize_template = self._load_template(config.SUMMARIZE_PROMPT_PATH)
        self.rewrite_template = self._load_template(config.REWRITE_PROMPT_PATH)

    def _load_template(self, path: str) -> str:
        """
        Load a prompt template from disk.

        Returns an empty string if the file is missing, and logs a warning.
        """
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        print(f"[CONTEXT WARNING] Configuration template path missing: {path}")
        return ""

    def _normalize_text(self, text: str) -> str:
        """
        Normalize Persian text variants for consistent comparison.

        Converts Arabic numerals to English, replaces common Arabic/Persian character
        variants, and collapses zero-width joiners to spaces.
        """
        if not text:
            return ""

        fa_numbers = "۱۲۳۴۵۶۷۸۹۰"
        ar_numbers = "١٢٣٤٥٦٧٨٩٠"
        en_numbers = "1234567890"

        translation_table = str.maketrans(fa_numbers + ar_numbers, en_numbers * 2)
        text = str(text).translate(translation_table)

        char_translation = str.maketrans({
            'ي': 'ی',
            'ك': 'ک',
            'ة': 'ه',
            'ئ': 'ی',
        })
        text = text.translate(char_translation)

        text = text.replace('\u200c', ' ')
        return text

    def _needs_enrichment(self, message: str) -> bool:
        """
        Detect whether a short message likely needs contextual enrichment.

        Returns True if the message is short (≤8 words) and contains contextual
        indicators like pronouns or demonstratives.
        """
        if len(message.split()) > 8:
            return False
        return bool(self.CONTEXT_INDICATORS_RE.search(message))

    def normalize_history(self, history) -> str:
        """
        Convert chat history into a stable text block for prompt construction.

        Supports both Gradio's list-of-tuples format and the OpenAI-style list-of-dicts
        format. Returns a formatted block with user and assistant messages.
        """
        if not history:
            return ""

        pairs = []
        pending_user = None

        for turn in history:
            try:
                # Handle tuple/list format: (user, assistant)
                if isinstance(turn, (list, tuple)):
                    if len(turn) >= 2:
                        user = self._normalize_text(str(turn[0] or "").strip())
                        assistant = self._normalize_text(str(turn[1] or "").strip())
                        if user or assistant:
                            pairs.append((user, assistant))
                    continue

                # Handle dict format: {"role": ..., "content": ...}
                if isinstance(turn, dict):
                    role = turn.get("role")
                    content = turn.get("content", "")

                    if isinstance(content, list):
                        content = "\n".join(
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict) and item.get("type") == "text"
                        )

                    content = self._normalize_text(str(content or "").strip())

                    if role == "user":
                        pending_user = content
                    elif role == "assistant":
                        if pending_user is not None:
                            pairs.append((pending_user, content))
                            pending_user = None
                        elif pairs and not pairs[-1][1]:
                            pairs[-1] = (pairs[-1][0], content)

            except Exception:
                continue

        if pending_user is not None:
            pairs.append((pending_user, ""))

        valid_pairs = [p for p in pairs if p and (p[0] or p[1])]
        if not valid_pairs:
            return ""

        text_block_lines = ["[شروع تاریخچه چت]\n"]
        for user, assistant in valid_pairs:
            if user:
                clean_user = user.replace('\n', ' ').replace('\r', '')
                text_block_lines.append(f"پیام کاربر: {clean_user}\n")
            if assistant:
                clean_assistant = assistant.replace('\n', ' ').replace('\r', '')
                text_block_lines.append(f"پاسخ چت‌بات: {clean_assistant}\n")
        text_block_lines.append("[پایان تاریخچه چت]")

        return "\n".join(text_block_lines)

    def _split_text_block_into_turns(self, history_text: str) -> list:
        """
        Parse a normalized history block back into user-assistant turn pairs.

        This is the inverse of `normalize_history`.
        """
        if not history_text:
            return []

        turns = []
        current_user = ""
        current_assistant = ""

        for line in history_text.splitlines():
            line_str = line.strip()
            if not line_str or line_str in ["[شروع تاریخچه چت]", "[پایان تاریخچه چت]", "[شروع تاریخچه چت‌]"]:
                continue

            if line_str.startswith("پیام کاربر:"):
                if current_user or current_assistant:
                    turns.append((current_user.strip(), current_assistant.strip()))
                    current_user, current_assistant = "", ""
                current_user = line_str.split("پیام کاربر:", 1)[1].strip()
            elif line_str.startswith("پاسخ چت‌بات:"):
                current_assistant = line_str.split("پاسخ چت‌بات:", 1)[1].strip()

        if current_user or current_assistant:
            turns.append((current_user.strip(), current_assistant.strip()))

        return [t for t in turns if t[0] or t[1]]

    def manage_context(self, history, current_summary: str = ""):
        """
        Keep the recent turns and summarize older ones when the context grows too large.

        Returns:
            A tuple of (remaining_turns, updated_summary).
        """
        normalized_text = self.normalize_history(history)

        if not normalized_text:
            return [], current_summary

        turns = self._split_text_block_into_turns(normalized_text)

        if len(turns) > self.max_turns:
            keep = max(1, self.max_turns)
            turns_to_summarize = turns[:-keep]
            remaining_turns = turns[-keep:]

            summary_input_lines = ["[شروع تاریخچه چت]\n"]
            for u, a in turns_to_summarize:
                summary_input_lines.append(f"پیام کاربر: {u}\nپاسخ چت‌بات: {a}\n")
            summary_input_lines.append("[پایان تاریخچه چت]")
            summary_input_text = "\n".join(summary_input_lines)

            updated_summary = self.summarize_history(summary_input_text, current_summary)
            return remaining_turns, updated_summary

        return turns, current_summary

    def summarize_history(self, history_text: str, current_summary: str = "") -> str:
        """
        Summarize older chat turns into a compact memory block for later prompts.
        """
        if not history_text or history_text.strip() == "[شروع تاریخچه چت]\n\n[پایان تاریخچه چت]":
            return current_summary

        if not self.summarize_template:
            return current_summary

        summary_block = (
            f"خلاصه قبلی:\n{current_summary}\n\n"
            if current_summary else ""
        )

        prompt = self.summarize_template.format(
            summary_block=summary_block,
            history_text=history_text
        )

        try:
            resp = self.model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=220,
                repeat_penalty=1.15,
                frequency_penalty=0.3,
            )

            choice = resp["choices"][0]
            if "message" in choice:
                summary = choice["message"]["content"].strip()
            else:
                summary = choice["text"].strip()
            return summary if summary else current_summary

        except Exception as exc:
            print(f"[SUMMARY ERROR] {exc}")
            return current_summary

    def rewrite_query(self, message: str, history, current_summary: str = "") -> str:
        """
        Rewrite a user query with context when the turn appears to be a follow-up.

        The method first checks for topic switches or technical codes that should
        bypass enrichment. If the query seems to need context, it delegates to an
        LLM decision engine to inject relevant keywords.
        """
        normalized_text = self.normalize_history(history)
        if not normalized_text and not current_summary:
            return message

        message = self._normalize_text(message)
        text_lower = message.strip().lower()

        if self._is_topic_switch(text_lower):
            print("[TOPIC SWITCH] Programmatic signal detected — skipping enrichment.")
            return message

        if self._contains_technical_code(message) or bool(self.ACRONYM_RE.search(message)):
            print("[TOPIC SWITCH] New technical code or acronym found in message — skipping enrichment.")
            return message

        if not self._needs_enrichment(text_lower):
            print("[CONTEXT BYPASS] Query appears standalone — skipping LLM rewrite.")
            return message

        return self._llm_enrichment_decision(message, text_lower, normalized_text, current_summary)

    def _is_topic_switch(self, text_lower: str) -> bool:
        """Check whether the user is clearly switching to a different topic."""
        return bool(self.TOPIC_SWITCH_RE.search(text_lower))

    def _contains_technical_code(self, text: str) -> bool:
        """Detect technical product codes that should not be enriched with context."""
        return bool(self.TECHNICAL_CODE_RE.search(text))

    def _llm_enrichment_decision(
        self,
        original_message: str,
        text_lower: str,
        normalized_text: str,
        current_summary: str,
    ) -> str:
        """
        Ask the model to decide whether to enrich the query with recent context.

        The model outputs either a list of keywords (FOLLOWUP) or a signal to switch
        (SWITCH) or nothing. The method then injects missing keywords if needed.
        """
        turns = self._split_text_block_into_turns(normalized_text)

        recent_turns = turns[-3:]
        history_text_lines = ["[شروع تاریخچه چت]\n"]
        for u, a in recent_turns:
            if u:
                history_text_lines.append(f"پیام کاربر: {u}\n")
            if a:
                history_text_lines.append(f"پاسخ چت‌بات: {a}\n")
        history_text_lines.append("[پایان تاریخچه چت]")
        history_text = "\n".join(history_text_lines)

        last_reply = self._normalize_text(turns[-1][1]) if turns else ""

        # Handle plural references by extracting product codes from the last reply
        if self.TOPIC_PLURAL_RE.search(text_lower) and last_reply:
            raw_codes = re.findall(r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*', last_reply, re.IGNORECASE)
            codes = []
            for code in raw_codes:
                cleaned = re.sub(r'[^A-Za-z0-9-]', '', code)
                if cleaned and len(cleaned) >= 3 and any(c.isalpha() for c in cleaned) and any(c.isdigit() for c in cleaned):
                    codes.append(cleaned)
            codes = list(dict.fromkeys(codes))
            if codes:
                joined = ", ".join(codes)
                print(f"[PRONOUN OVERRIDE] Matched contextual reference. Injecting SKU: {joined}")
                return f"{joined} {original_message}"

        summary_block = f"خلاصه داستان تا الان: {current_summary}" if current_summary else ""
        prompt = self.rewrite_template.format(
            history_text=history_text,
            summary_block=summary_block,
            original_message=original_message
        )

        try:
            resp = self.model.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict decision engine. "
                            "Output ONLY one of the following formats:\n"
                            "FOLLOWUP: keyword1, keyword2\n"
                            "SWITCH: NOTHING"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=32,
            )

            choice = resp["choices"][0]
            llm_output = choice["message"]["content"].strip() if "message" in choice else choice["text"].strip()

        except Exception as exc:
            print(f"[CONTEXT ERROR] LLM enrichment decision failed: {exc}")
            return original_message

        print(f"[REWRITE DECISION] {llm_output}")

        upper = llm_output.upper()

        if "NOTHING" in upper:
            return original_message

        if "SWITCH:" in upper:
            raw = llm_output.split(":", 1)[1].strip()
            raw_cleaned = raw.replace("،", ",")
            keywords = [k.strip() for k in raw_cleaned.split(",") if k.strip()]

            missing = []
            for k in keywords:
                k_clean = k.lower().strip()
                if k_clean in ["nothing", "هیچ", "سوییچ", "switch"]:
                    continue
                if k_clean and k_clean not in text_lower:
                    missing.append(k.strip())

            if missing:
                return f'{" , ".join(missing)} {original_message}'
            return original_message

        if "FOLLOWUP:" in upper:
            raw = llm_output.split(":", 1)[1].strip()
            if raw:
                raw_cleaned = raw.replace("،", ",")
                keywords = [k.strip() for k in raw_cleaned.split(",") if k.strip()]

                missing = []
                for k in keywords:
                    k_clean = k.lower().strip()
                    if k_clean in ["مدل", "محصول", "دستگاه", "تومان", "قیمت", "nothing"]:
                        continue
                    if k_clean and k_clean not in text_lower:
                        missing.append(k.strip())

                if missing:
                    return f'{" , ".join(missing)} {original_message}'

        return original_message