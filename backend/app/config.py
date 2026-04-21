from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://bist:bist@localhost:5432/bistdb"
    RSS_SOURCES: str = "trthaber:https://www.trthaber.com/sondakika_articles.rss,aa:https://www.aa.com.tr/tr/rss/default?cat=ekonomi,kap:https://www.kap.org.tr/tr/bildirim-sorgu"
    NEWS_TTL_DAYS: int = 3
    INGEST_INTERVAL_MINUTES: int = 10
    CLEANUP_INTERVAL_MINUTES: int = 60
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    TELEGRAM_CONFIDENCE_THRESHOLD: float = 70.0
    SIGNAL_LOOKBACK_MINUTES: int = 60
    STATELESS_MODE: bool = True
    HISTORY_DB_PATH: str = "/tmp/bist_signal_history.sqlite"

    model_config = SettingsConfigDict(env_file=".env")

    @property
    def telegram_bot_token(self) -> str:
        return self.TELEGRAM_BOT_TOKEN.strip()

    @property
    def telegram_chat_id(self) -> str:
        return self.TELEGRAM_CHAT_ID.strip()

    @property
    def is_telegram_configured(self) -> bool:
        token = self.telegram_bot_token
        chat_id = self.telegram_chat_id
        if not token or not chat_id:
            return False

        unresolved_prefixes = ("${", "{{")
        if token.startswith(unresolved_prefixes) or chat_id.startswith(unresolved_prefixes):
            return False

        return True

    def get_rss_sources(self) -> list[tuple[str, str]]:
        sources = []
        for part in self.RSS_SOURCES.split(","):
            part = part.strip()
            if ":" in part:
                name, _, url = part.partition(":")
                sources.append((name.strip(), url.strip()))
        return sources


settings = Settings()
