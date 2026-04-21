"""
Telegram Bildirim Servisi.

ML sinyallerini ve önemli portföy olaylarını Telegram'a iletir.

Mesaj türleri:
    • 🟢 AL sinyali (confidence > eşik)
    • 🔴 SAT / Çıkış sinyali
    • ⚡ Devre Kesici (günlük kayıp limiti)
    • 📊 Günlük portföy özeti
    • ❌ Sistem hatası

Konfigürasyon (.env):
    TELEGRAM_BOT_TOKEN=xxxx
    TELEGRAM_CHAT_ID=xxxx
    TELEGRAM_CONFIDENCE_THRESHOLD=60.0  # %60 üzeri sinyalleri gönder
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramNotifier:
    """
    Asenkron Telegram mesaj gönderici.

    Tüm metodlar async'tir; FastAPI lifespan veya
    background task içinden çağrılabilir.
    """

    def __init__(self) -> None:
        self._configured = settings.is_telegram_configured
        if not self._configured:
            logger.info("[Telegram] Token/ChatID eksik — bildirimler devre dışı.")

    async def _send(self, text: str, parse_mode: str = "HTML") -> bool:
        """Telegram'a mesaj gönderir. Hata varsa False döner."""
        if not self._configured:
            return False
        url = TELEGRAM_API.format(token=settings.telegram_bot_token)
        payload = {
            "chat_id":    settings.telegram_chat_id,
            "text":       text,
            "parse_mode": parse_mode,
        }
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                return True
        except Exception as exc:
            logger.warning("[Telegram] Gönderim hatası: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Sinyal mesajları
    # ------------------------------------------------------------------
    async def send_buy_signal(
        self,
        symbol:     str,
        price:      float,
        lot:        int,
        sl:         float,
        tp:         float,
        confidence: float,
    ) -> None:
        """AL sinyali bildirimi."""
        msg = (
            f"🟢 <b>AL SİNYALİ — {symbol}</b>\n"
            f"──────────────────────\n"
            f"💰 Fiyat       : <b>{price:,.2f} TL</b>\n"
            f"📦 Lot         : {lot}\n"
            f"🛑 Stop-Loss   : {sl:,.2f} TL\n"
            f"🎯 Take-Profit : {tp:,.2f} TL\n"
            f"🤖 Güven Skoru : %{confidence:.1f}\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)

    async def send_exit_signal(
        self,
        symbol: str,
        price:  float,
        pnl:    float,
        reason: str,
    ) -> None:
        """Çıkış / kapatma bildirimi."""
        icon = "✅" if pnl > 0 else "❌"
        reason_tr = {
            "STOP_LOSS":   "Stop-Loss",
            "TAKE_PROFIT": "Kâr Al",
            "SIGNAL":      "Sinyal",
        }.get(reason, reason)

        msg = (
            f"{icon} <b>ÇIKIŞ — {symbol}</b>\n"
            f"──────────────────────\n"
            f"💰 Fiyat  : <b>{price:,.2f} TL</b>\n"
            f"📈 PnL    : <b>{pnl:+,.2f} TL</b>\n"
            f"📌 Neden  : {reason_tr}\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)

    async def send_circuit_breaker(self, daily_pnl: float) -> None:
        """Devre kesici uyarısı."""
        msg = (
            f"⚡ <b>DEVRE KESİCİ AÇILDI</b>\n"
            f"──────────────────────\n"
            f"📉 Günlük Kayıp : <b>{daily_pnl:,.2f} TL</b>\n"
            f"ℹ️ Bugün yeni işlem girilmeyecek.\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)

    async def send_daily_summary(self, portfolio: dict) -> None:
        """Günlük portföy özeti."""
        ret_icon = "📈" if portfolio["total_return_pct"] >= 0 else "📉"
        msg = (
            f"{ret_icon} <b>GÜNLÜK PORTFÖY ÖZETİ</b>\n"
            f"──────────────────────\n"
            f"💼 Portföy  : <b>{portfolio['portfolio_value']:,.2f} TL</b>\n"
            f"💵 Nakit    : {portfolio['cash']:,.2f} TL\n"
            f"📊 Toplam P&L: <b>{portfolio['total_pnl']:+,.2f} TL</b> "
            f"(%{portfolio['total_return_pct']:+.2f})\n"
            f"📅 Günlük   : {portfolio['daily_pnl']:+,.2f} TL\n"
            f"🎯 Win Rate : %{portfolio['win_rate']:.1f} ({portfolio['total_trades']} işlem)\n"
            f"📌 Açık Pos : {portfolio['open_positions']}\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)

    async def send_error(self, error_msg: str) -> None:
        """Sistem hatası bildirimi."""
        msg = (
            f"🚨 <b>SİSTEM HATASI</b>\n"
            f"──────────────────────\n"
            f"<code>{error_msg[:500]}</code>\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)

    async def send_system_start(self) -> None:
        """Sistem başlatma mesajı."""
        msg = (
            f"🚀 <b>BIST ML BOT BAŞLADI</b>\n"
            f"──────────────────────\n"
            f"✅ Sistem çalışıyor\n"
            f"📊 Hedef Evren: BIST 100\n"
            f"⏰ Tarama: 15 dakikada bir\n"
            f"🕐 {_now()}"
        )
        await self._send(msg)


def _now() -> str:
    return datetime.now(tz=timezone.utc).strftime("%d.%m.%Y %H:%M UTC")


# Singleton
notifier = TelegramNotifier()
