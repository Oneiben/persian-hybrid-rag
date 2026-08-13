"""
Input guardrails for the chatbot request pipeline.

This module provides lightweight moderation logic that runs before retrieval and
generation. It classifies greetings, thanks, farewells, profanity, and off-topic
requests to short‑circuit irrelevant or unsuitable prompts.
"""

import random
import re


class Guardrail:
    """
    Deterministic moderation decisions for incoming chat requests.

    Uses pattern matching and keyword heuristics to identify conversational intents
    that should skip the normal RAG flow. This keeps downstream retrieval and
    generation focused on substantive product and support questions.
    """

    def __init__(self):
        """Initialize reusable moderation patterns and canned responses."""
        # Greeting patterns
        self.greeting_patterns = [
            "سلام", "درود", "روز بخیر", "صبح بخیر", "عصر بخیر", "شب بخیر",
            "خسته نباشید", "چطوری", "خوبید", "احوال شما", "سلام علیکم", "سلامم",
            "hi", "hello", "hey"
        ]

        # Thank‑you patterns
        self.thanks_patterns = [
            r"ممنون", r"مرسی", r"دست\s*شما\s*درد\s*نکنه", r"سپاس", r"تشکر"
        ]

        # Farewell patterns
        self.goodbye_patterns = [
            r"خداحافظ", r"فعلا", r"فعلاً", r"خدا\s*نگهدار", r"بای"
        ]

        # Profanity / abusive language
        self.profanity_list = [
            "احمق", "کلاهبردار", "دزد", "بیشعور", "عوضی", "آشغال", "روانی", "اسکل", "پلشت"
        ]

        # Domain‑specific keywords (product catalog)
        # These are kept as they define the scope of the assistant.
        self.domain_keywords = [
            "قیمت", "خرید", "ارسال", "گارانتی", "پشتیبانی",
            "موجودی", "سایت", "ارسال", "پست", "تیپاکس", "خریداری", "سفارش", "تخفیف", "دارید"
        ]

        # Canned response variants
        self.responses = {
            "greetings": [
                "سلام\nبه پشتیبانی فروشگاه خوش آمدید.\nچطور می‌تونم در زمینه محصولات و خدمات به شما کمک کنم؟",
                "درود بر شما\nدستیار هوشمند پشتیبانی در خدمت شماست.\nچه کمکی از دست من برمی‌آید؟",
                "سلام و درود، وقتتون بخیر\nامروز قصد دارید کدام یک از محصولات ما را بررسی کنید؟",
                "سلام، خوشحالم که با ما در ارتباطید\nچطور می‌تونم راهنمایی‌تون کنم؟",
                "درود\nبه بخش پشتیبانی محصولات خوش آمدید.\nدر خدمت شما هستم."
            ],
            "profanity": [
                "لحن شما مناسب نیست.\nلطفاً سوال خود را محترمانه مطرح کنید تا بتونم راهنمایی‌تون کنم.",
                "مشتری گرامی، لطفاً برای دریافت پاسخ مناسب، از ادبیات محترمانه استفاده کنید.",
                "پاسخگویی به سوالات شما افتخار ماست، اما تنها به پیام‌های محترمانه پاسخ داده می‌شود.",
                "خواهشمندم از کلمات مناسب‌تری استفاده کنید تا روند پشتیبانی شما سریع‌تر انجام شود.",
                "ادبیات شما برای یک گفتگوی تجاری مناسب نیست.\nلطفاً سوال خود را بازنویسی کنید."
            ],
            "off_topic": [
                "من دستیار پشتیبانی فروشگاه هستم و فقط می‌تونم در زمینه محصولات و خدمات موجود به شما کمک کنم.\nلطفا سوالی در این زمینه بپرسید.",
                "دایره اطلاعات من محدود به محصولات و خدمات ارائه‌شده است.\nلطفاً در این باره سوال کنید.",
                "متاسفانه من نمی‌توانم به سوالات خارج از حوزه محصولات و خدمات پاسخ دهم.\nموضوع دیگری مد نظرتان هست؟",
                "به عنوان دستیار هوشمند پشتیبانی، وظیفه من راهنمایی شما در خرید و پشتیبانی محصولات است.\nلطفاً سوال مرتبط بپرسید.",
                "پاسخ به این سوال در تخصص من نیست.\nمن فقط درباره محصولات و خدمات فروشگاه اطلاعات دارم."
            ],
            "thanks": [
                "خواهش می‌کنم، وظیفه من است.\nکار دیگه‌ای هست که بتونم براتون انجام بدم؟",
                "سپاس از شما.\nاگر سوال دیگری درباره محصولات دارید، در خدمت هستم.",
                "خواهش می‌کنم، خوشحالم که توانستم کمکتان کنم.\nپیشاپیش از انتخاب مجموعه ما متشکریم.",
                "بزرگوارید\nدر صورت نیاز به هرگونه راهنمایی بیشتر، من همین‌جا هستم.",
                "ممنون از حسن توجه شما.\nروز خوبی داشته باشید."
            ],
            "goodbye": [
                "خداحافظ شما\nروز یا شب خوبی داشته باشید.\nموفق باشید.",
                "به امید دیدار مجدد.\nوقتتون بخیر و خدانگهدار.",
                "ممنون از هم‌کلامی با ما.\nخدانگهدار شما.",
                "بدرود\nهر زمان نیاز به راهنمایی داشتید، روی کمک من حساب کنید.",
                "سلامت باشید و خدانگهدارتان."
            ]
        }

    def check_input(self, text: str, history: list = None) -> str | None:
        """
        Classify a user message and return a guardrail response when needed.

        Args:
            text: Raw user input to evaluate before retrieval or generation.
            history: Prior chat turns, used to avoid over‑triggering on contextual
                follow‑up messages.

        Returns:
            A string response to emit directly to the user, or ``None`` when the
            message should continue through the normal pipeline.
        """
        if history is None:
            history = []

        text_clean = text.strip().lower()

        # Remove leading/trailing punctuation for safer matching
        text_no_punc = re.sub(r'^[!?.،؛\s]+|[!?.،؛\s]+$', '', text_clean)

        # Check profanity
        for word in self.profanity_list:
            if word in text_clean:
                return random.choice(self.responses["profanity"])

        # Check greetings
        if text_no_punc in self.greeting_patterns:
            return random.choice(self.responses["greetings"])

        # Check thanks
        for pattern in self.thanks_patterns:
            if re.search(pattern, text_clean):
                return random.choice(self.responses["thanks"])

        # Check farewells
        for pattern in self.goodbye_patterns:
            if re.search(pattern, text_clean):
                return random.choice(self.responses["goodbye"])

        # If there is a conversation history, don't treat short messages as off‑topic
        if history and len(history) > 0:
            return None

        # Very short messages with no history
        if len(text_clean) < 3:
            return random.choice(self.responses["off_topic"])

        # Check if the message contains any domain‑specific keywords
        matches = sum(1 for keyword in self.domain_keywords if keyword in text_clean)
        if matches == 0:
            return random.choice(self.responses["off_topic"])

        # Otherwise, let the message pass
        return None