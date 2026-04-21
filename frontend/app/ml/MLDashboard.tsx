"use client";

import { useState, useEffect, useCallback } from "react";

const ML_API = process.env.NEXT_PUBLIC_ML_API_URL ?? "http://localhost:8001";

// ─── Types ────────────────────────────────────────────────────────────────────
interface Portfolio {
  initial_capital: number;
  cash: number;
  portfolio_value: number;
  total_pnl: number;
  total_return_pct: number;
  open_positions: number;
  total_trades: number;
  win_rate: number;
  circuit_open: boolean;
  daily_pnl: number;
  positions: Position[];
}

interface Position {
  symbol: string;
  lot: number;
  entry_price: number;
  current_price?: number;
  unrealized_pnl?: number;
}

interface Signal {
  symbol: string;
  signal: number;
  signal_str: string;
  confidence: number;
  probabilities: { buy: number; neutral: number; sell: number };
  price: number;
  timestamp: string;
}

interface Trade {
  symbol: string;
  action: string;
  lot: number;
  price: number;
  pnl?: number;
  timestamp: string;
  reason?: string;
}

interface ModelInfo {
  registered_symbols: string[];
  loaded_models: string[];
  registry_summary: Record<string, unknown>;
}

interface Health {
  status: string;
  checks: {
    orchestrator_running: boolean;
    loaded_models: number;
    open_positions: number;
    circuit_breaker: boolean;
    telegram_configured: boolean;
  };
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function fmt(n: number, dec = 2) {
  return n.toLocaleString("tr-TR", { minimumFractionDigits: dec, maximumFractionDigits: dec });
}
function fmtPct(n: number) {
  return (n >= 0 ? "+" : "") + fmt(n) + "%";
}
function fmtMoney(n: number) {
  return "₺" + fmt(n);
}

const SIG_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  AL:   { bg: "rgba(0,200,100,0.12)",  text: "#00c864", border: "rgba(0,200,100,0.35)" },
  SAT:  { bg: "rgba(255,70,70,0.12)",  text: "#ff4646", border: "rgba(255,70,70,0.35)"  },
  NÖTR: { bg: "rgba(120,120,180,0.12)", text: "#9898cc", border: "rgba(120,120,180,0.3)" },
};

// ─── Sub-components ───────────────────────────────────────────────────────────
function StatCard({ label, value, sub, accent }: {
  label: string; value: string; sub?: string; accent?: string;
}) {
  return (
    <div style={{
      background: "rgba(255,255,255,0.04)",
      border: "1px solid rgba(255,255,255,0.1)",
      borderRadius: 12,
      padding: "16px 20px",
      flex: "1 1 160px",
      minWidth: 140,
    }}>
      <div style={{ fontSize: 11, color: "rgba(255,255,255,0.45)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 6 }}>
        {label}
      </div>
      <div style={{ fontSize: 22, fontWeight: 700, color: accent ?? "#fff" }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", marginTop: 3 }}>{sub}</div>}
    </div>
  );
}

function SignalBadge({ sig }: { sig: "AL" | "SAT" | "NÖTR" | string }) {
  const s = SIG_COLORS[sig] ?? SIG_COLORS["NÖTR"];
  return (
    <span style={{
      background: s.bg, color: s.text, border: `1px solid ${s.border}`,
      borderRadius: 20, padding: "3px 12px", fontSize: 12, fontWeight: 700, letterSpacing: "0.04em",
    }}>
      {sig === "AL" ? "▲ AL" : sig === "SAT" ? "▼ SAT" : "● NÖTR"}
    </span>
  );
}

function ConfBar({ pct }: { pct: number }) {
  const color = pct >= 70 ? "#00c864" : pct >= 50 ? "#f0b429" : "#9898cc";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ flex: 1, height: 6, background: "rgba(255,255,255,0.08)", borderRadius: 3, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 3, transition: "width 0.5s" }} />
      </div>
      <span style={{ fontSize: 12, color, fontWeight: 600, minWidth: 36 }}>{pct.toFixed(0)}%</span>
    </div>
  );
}

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function MLDashboard() {
  const [portfolio, setPortfolio] = useState<Portfolio | null>(null);
  const [signals, setSignals] = useState<Signal[]>([]);
  const [trades, setTrades] = useState<Trade[]>([]);
  const [models, setModels] = useState<ModelInfo | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"signals" | "portfolio" | "trades" | "models">("signals");
  const [retraining, setRetraining] = useState<Record<string, boolean>>({});
  const [lastRefresh, setLastRefresh] = useState<Date | null>(null);

  const fetchAll = useCallback(async () => {
    try {
      const [portRes, tradesRes, modelsRes, healthRes] = await Promise.all([
        fetch(`${ML_API}/ml/portfolio`),
        fetch(`${ML_API}/ml/trades?n=30`),
        fetch(`${ML_API}/ml/models`),
        fetch(`${ML_API}/ml/health`),
      ]);

      if (portRes.ok) setPortfolio(await portRes.json());
      if (tradesRes.ok) { const d = await tradesRes.json(); setTrades(d.trades ?? []); }
      if (modelsRes.ok) setModels(await modelsRes.json());
      if (healthRes.ok) setHealth(await healthRes.json());
      setError(null);
      setLastRefresh(new Date());
    } catch (e) {
      setError("ML API'ye bağlanılamadı. Sunucu çalışıyor mu? (localhost:8001)");
    } finally {
      setLoading(false);
    }
  }, []);

  // Signals — her sembol için ayrı istek
  const fetchSignals = useCallback(async (symbols: string[]) => {
    const results = await Promise.allSettled(
      symbols.map(s => fetch(`${ML_API}/ml/signal/${s}`).then(r => r.ok ? r.json() : null))
    );
    const sigs = results
      .filter((r): r is PromiseFulfilledResult<Signal> => r.status === "fulfilled" && r.value !== null)
      .map(r => r.value);
    setSignals(sigs);
  }, []);

  useEffect(() => {
    fetchAll();
  }, [fetchAll]);

  useEffect(() => {
    if (models?.loaded_models?.length) {
      fetchSignals(models.loaded_models);
    }
  }, [models, fetchSignals]);

  // Her 60 saniyede otomatik yenile
  useEffect(() => {
    const id = setInterval(() => { fetchAll(); }, 60_000);
    return () => clearInterval(id);
  }, [fetchAll]);

  const retrain = async (symbol: string) => {
    setRetraining(p => ({ ...p, [symbol]: true }));
    try {
      await fetch(`${ML_API}/ml/retrain/${symbol}`, { method: "POST" });
    } finally {
      setTimeout(() => setRetraining(p => ({ ...p, [symbol]: false })), 3000);
    }
  };

  // ── Render ──
  if (loading) return (
    <div style={{ display: "flex", justifyContent: "center", alignItems: "center", height: "60vh", background: "#0d0d1a", color: "#666" }}>
      <div style={{ textAlign: "center" }}>
        <div style={{ fontSize: 48, marginBottom: 16, animation: "spin 1s linear infinite" }}>⚙️</div>
        <div>ML sistemi yükleniyor...</div>
      </div>
    </div>
  );

  return (
    <div style={{ background: "#0d0d1a", minHeight: "calc(100vh - 56px)", padding: "28px 24px", color: "#e8e8f0" }}>
      <div style={{ maxWidth: 1200, margin: "0 auto" }}>

        {/* Header */}
        <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", marginBottom: 28, flexWrap: "wrap", gap: 12 }}>
          <div>
            <h1 style={{ fontSize: 28, fontWeight: 800, background: "linear-gradient(90deg, #00c864, #00a8ff)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent", marginBottom: 4 }}>
              ML Trading Dashboard
            </h1>
            <p style={{ color: "rgba(255,255,255,0.4)", fontSize: 13 }}>
              LSTM-XGBoost Hibrit Sinyal Sistemi &nbsp;·&nbsp;
              {lastRefresh ? `Son güncelleme: ${lastRefresh.toLocaleTimeString("tr-TR")}` : "—"}
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {health && (
              <span style={{
                background: health.status === "ok" ? "rgba(0,200,100,0.12)" : "rgba(255,80,80,0.12)",
                border: `1px solid ${health.status === "ok" ? "rgba(0,200,100,0.3)" : "rgba(255,80,80,0.3)"}`,
                color: health.status === "ok" ? "#00c864" : "#ff5050",
                borderRadius: 20, padding: "5px 14px", fontSize: 12, fontWeight: 600,
              }}>
                {health.status === "ok" ? "● Sistem Normal" : "⚠ Sistem Sorunlu"}
              </span>
            )}
            <button onClick={fetchAll} style={{
              background: "rgba(0,168,255,0.15)", border: "1px solid rgba(0,168,255,0.3)",
              color: "#00a8ff", borderRadius: 8, padding: "6px 16px", fontSize: 13, cursor: "pointer", fontWeight: 600,
            }}>
              ↻ Yenile
            </button>
          </div>
        </div>

        {error && (
          <div style={{
            background: "rgba(255,60,60,0.1)", border: "1px solid rgba(255,60,60,0.3)",
            borderRadius: 10, padding: "14px 18px", marginBottom: 20, color: "#ff7070",
          }}>
            ⚠ {error}
          </div>
        )}

        {/* Health Chips */}
        {health && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginBottom: 24 }}>
            {[
              { label: "Yüklü Model", value: `${health.checks.loaded_models}`, ok: health.checks.loaded_models > 0 },
              { label: "Açık Pozisyon", value: `${health.checks.open_positions}`, ok: true },
              { label: "Devre Kesici", value: health.checks.circuit_breaker ? "AÇIK" : "Kapalı", ok: !health.checks.circuit_breaker },
              { label: "Orkestratkör", value: health.checks.orchestrator_running ? "Çalışıyor" : "Durdu", ok: health.checks.orchestrator_running },
              { label: "Telegram", value: health.checks.telegram_configured ? "Aktif" : "Devre Dışı", ok: health.checks.telegram_configured },
            ].map(c => (
              <div key={c.label} style={{
                background: c.ok ? "rgba(0,200,100,0.07)" : "rgba(255,140,0,0.07)",
                border: `1px solid ${c.ok ? "rgba(0,200,100,0.2)" : "rgba(255,140,0,0.2)"}`,
                borderRadius: 8, padding: "6px 14px", fontSize: 12,
              }}>
                <span style={{ color: "rgba(255,255,255,0.4)" }}>{c.label}: </span>
                <span style={{ color: c.ok ? "#00c864" : "#ffa030", fontWeight: 600 }}>{c.value}</span>
              </div>
            ))}
          </div>
        )}

        {/* Portfolio Stats Row */}
        {portfolio && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginBottom: 28 }}>
            <StatCard label="Toplam Değer" value={fmtMoney(portfolio.portfolio_value)}
              sub={`Başlangıç: ${fmtMoney(portfolio.initial_capital)}`} />
            <StatCard label="Toplam Kâr/Zarar" value={fmtMoney(portfolio.total_pnl)}
              sub={fmtPct(portfolio.total_return_pct)}
              accent={portfolio.total_pnl >= 0 ? "#00c864" : "#ff5050"} />
            <StatCard label="Günlük P/L" value={fmtMoney(portfolio.daily_pnl)}
              accent={portfolio.daily_pnl >= 0 ? "#00c864" : "#ff5050"} />
            <StatCard label="Nakit" value={fmtMoney(portfolio.cash)} />
            <StatCard label="İşlem Sayısı" value={`${portfolio.total_trades}`}
              sub={`Kazanma: %${portfolio.win_rate > 0 ? fmt(portfolio.win_rate * 100, 1) : "—"}`} />
            <StatCard label="Açık Pozisyon" value={`${portfolio.open_positions}`} />
          </div>
        )}

        {/* Tabs */}
        <div style={{ display: "flex", gap: 4, marginBottom: 20, borderBottom: "1px solid rgba(255,255,255,0.08)", paddingBottom: 0 }}>
          {(["signals", "portfolio", "trades", "models"] as const).map(tab => {
            const labels: Record<typeof tab, string> = {
              signals: "🎯 Sinyaller",
              portfolio: "💼 Pozisyonlar",
              trades: "📋 İşlemler",
              models: "🧠 Modeller",
            };
            return (
              <button key={tab} onClick={() => setActiveTab(tab)} style={{
                background: "none", border: "none", cursor: "pointer",
                color: activeTab === tab ? "#00a8ff" : "rgba(255,255,255,0.4)",
                fontWeight: activeTab === tab ? 700 : 400,
                fontSize: 14, padding: "10px 18px",
                borderBottom: activeTab === tab ? "2px solid #00a8ff" : "2px solid transparent",
                transition: "all 0.15s",
              }}>
                {labels[tab]}
              </button>
            );
          })}
        </div>

        {/* ─── Tab: Signals ─────────────────────────────────── */}
        {activeTab === "signals" && (
          <div>
            {signals.length === 0 ? (
              <div style={{ textAlign: "center", padding: 60, color: "rgba(255,255,255,0.3)" }}>
                <div style={{ fontSize: 40, marginBottom: 12 }}>🔍</div>
                <div>Sinyal bekleniyor... (BIST seans saatleri: 10:00–18:00)</div>
              </div>
            ) : (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))", gap: 12 }}>
                {signals.sort((a, b) => b.confidence - a.confidence).map(sig => (
                  <div key={sig.symbol} style={{
                    background: "rgba(255,255,255,0.03)",
                    border: "1px solid rgba(255,255,255,0.08)",
                    borderRadius: 12, padding: "16px 18px",
                    borderLeft: `3px solid ${SIG_COLORS[sig.signal_str]?.text ?? "#666"}`,
                  }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                      <span style={{ fontWeight: 700, fontSize: 16 }}>{sig.symbol}</span>
                      <SignalBadge sig={sig.signal_str} />
                    </div>
                    <div style={{ fontSize: 13, color: "rgba(255,255,255,0.5)", marginBottom: 4 }}>
                      Fiyat: <strong style={{ color: "#fff" }}>₺{fmt(sig.price)}</strong>
                    </div>
                    <div style={{ marginBottom: 8 }}>
                      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", marginBottom: 4 }}>Güven Skoru</div>
                      <ConfBar pct={sig.confidence} />
                    </div>
                    <div style={{ display: "flex", gap: 8, fontSize: 11, color: "rgba(255,255,255,0.35)" }}>
                      <span>AL: {sig.probabilities.buy.toFixed(1)}%</span>
                      <span>NÖTR: {sig.probabilities.neutral.toFixed(1)}%</span>
                      <span>SAT: {sig.probabilities.sell.toFixed(1)}%</span>
                    </div>
                    <div style={{ fontSize: 11, color: "rgba(255,255,255,0.25)", marginTop: 6 }}>
                      {new Date(sig.timestamp).toLocaleTimeString("tr-TR")}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ─── Tab: Portfolio / Positions ───────────────────── */}
        {activeTab === "portfolio" && (
          <div>
            {(!portfolio || portfolio.positions.length === 0) ? (
              <div style={{ textAlign: "center", padding: 60, color: "rgba(255,255,255,0.3)" }}>
                <div style={{ fontSize: 40, marginBottom: 12 }}>💼</div>
                <div>Açık pozisyon yok.</div>
              </div>
            ) : (
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
                  <thead>
                    <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.1)" }}>
                      {["Sembol", "Lot", "Giriş Fiyatı", "Güncel Fiyat", "Gerçekleşmemiş K/Z"].map(h => (
                        <th key={h} style={{ padding: "10px 14px", textAlign: "left", color: "rgba(255,255,255,0.4)", fontWeight: 600, fontSize: 11, textTransform: "uppercase", letterSpacing: "0.05em" }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {portfolio.positions.map((pos, i) => {
                      const pnl = pos.unrealized_pnl ?? 0;
                      return (
                        <tr key={i} style={{ borderBottom: "1px solid rgba(255,255,255,0.05)" }}>
                          <td style={{ padding: "12px 14px", fontWeight: 700 }}>{pos.symbol}</td>
                          <td style={{ padding: "12px 14px" }}>{pos.lot}</td>
                          <td style={{ padding: "12px 14px" }}>₺{fmt(pos.entry_price)}</td>
                          <td style={{ padding: "12px 14px" }}>{pos.current_price ? `₺${fmt(pos.current_price)}` : "—"}</td>
                          <td style={{ padding: "12px 14px", color: pnl >= 0 ? "#00c864" : "#ff5050", fontWeight: 600 }}>
                            {pnl !== 0 ? `${pnl >= 0 ? "+" : ""}₺${fmt(pnl)}` : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* ─── Tab: Trades ──────────────────────────────────── */}
        {activeTab === "trades" && (
          <div>
            {trades.length === 0 ? (
              <div style={{ textAlign: "center", padding: 60, color: "rgba(255,255,255,0.3)" }}>
                <div style={{ fontSize: 40, marginBottom: 12 }}>📋</div>
                <div>Henüz işlem yok.</div>
              </div>
            ) : (
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
                  <thead>
                    <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.1)" }}>
                      {["Zaman", "Sembol", "İşlem", "Lot", "Fiyat", "K/Z", "Sebep"].map(h => (
                        <th key={h} style={{ padding: "10px 14px", textAlign: "left", color: "rgba(255,255,255,0.4)", fontWeight: 600, fontSize: 11, textTransform: "uppercase", letterSpacing: "0.05em" }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {trades.map((t, i) => {
                      const pnl = t.pnl ?? 0;
                      const isBuy = t.action === "BUY";
                      return (
                        <tr key={i} style={{ borderBottom: "1px solid rgba(255,255,255,0.05)" }}>
                          <td style={{ padding: "11px 14px", color: "rgba(255,255,255,0.4)", whiteSpace: "nowrap" }}>
                            {new Date(t.timestamp).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}
                          </td>
                          <td style={{ padding: "11px 14px", fontWeight: 700 }}>{t.symbol}</td>
                          <td style={{ padding: "11px 14px" }}>
                            <span style={{
                              background: isBuy ? "rgba(0,200,100,0.12)" : "rgba(255,70,70,0.12)",
                              color: isBuy ? "#00c864" : "#ff5050",
                              border: `1px solid ${isBuy ? "rgba(0,200,100,0.3)" : "rgba(255,70,70,0.3)"}`,
                              borderRadius: 6, padding: "2px 8px", fontSize: 11, fontWeight: 700,
                            }}>
                              {t.action}
                            </span>
                          </td>
                          <td style={{ padding: "11px 14px" }}>{t.lot}</td>
                          <td style={{ padding: "11px 14px" }}>₺{fmt(t.price)}</td>
                          <td style={{ padding: "11px 14px", color: pnl > 0 ? "#00c864" : pnl < 0 ? "#ff5050" : "rgba(255,255,255,0.4)", fontWeight: 600 }}>
                            {pnl !== 0 ? `${pnl >= 0 ? "+" : ""}₺${fmt(pnl)}` : "—"}
                          </td>
                          <td style={{ padding: "11px 14px", fontSize: 12, color: "rgba(255,255,255,0.35)" }}>{t.reason ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* ─── Tab: Models ──────────────────────────────────── */}
        {activeTab === "models" && (
          <div>
            {!models ? (
              <div style={{ textAlign: "center", padding: 60, color: "rgba(255,255,255,0.3)" }}>
                <div style={{ fontSize: 40, marginBottom: 12 }}>🧠</div>
                <div>Model bilgisi yüklenemedi.</div>
              </div>
            ) : (
              <div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginBottom: 20 }}>
                  <div style={{ background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 10, padding: "12px 18px" }}>
                    <span style={{ color: "rgba(255,255,255,0.4)", fontSize: 12 }}>Kayıtlı Sembol: </span>
                    <strong>{models.registered_symbols.length}</strong>
                  </div>
                  <div style={{ background: "rgba(255,255,255,0.04)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 10, padding: "12px 18px" }}>
                    <span style={{ color: "rgba(255,255,255,0.4)", fontSize: 12 }}>Belleğe Yüklü: </span>
                    <strong style={{ color: "#00a8ff" }}>{models.loaded_models.length}</strong>
                  </div>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))", gap: 10 }}>
                  {models.loaded_models.map(sym => {
                    const isLoaded = models.loaded_models.includes(sym);
                    const isRetraining = retraining[sym];
                    return (
                      <div key={sym} style={{
                        background: "rgba(255,255,255,0.03)",
                        border: `1px solid ${isLoaded ? "rgba(0,200,100,0.2)" : "rgba(255,255,255,0.06)"}`,
                        borderRadius: 10, padding: "14px 16px",
                        display: "flex", flexDirection: "column", gap: 8,
                      }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <span style={{ fontWeight: 700, fontSize: 15 }}>{sym}</span>
                          <span style={{
                            fontSize: 10, fontWeight: 600, borderRadius: 20, padding: "2px 8px",
                            background: isLoaded ? "rgba(0,200,100,0.12)" : "rgba(255,255,255,0.06)",
                            color: isLoaded ? "#00c864" : "rgba(255,255,255,0.35)",
                            border: `1px solid ${isLoaded ? "rgba(0,200,100,0.25)" : "rgba(255,255,255,0.1)"}`,
                          }}>
                            {isLoaded ? "● AKTİF" : "○ YÜKLENMEDİ"}
                          </span>
                        </div>
                        <button
                          disabled={isRetraining}
                          onClick={() => retrain(sym)}
                          style={{
                            background: isRetraining ? "rgba(255,255,255,0.05)" : "rgba(0,168,255,0.12)",
                            border: `1px solid ${isRetraining ? "rgba(255,255,255,0.1)" : "rgba(0,168,255,0.25)"}`,
                            color: isRetraining ? "rgba(255,255,255,0.3)" : "#00a8ff",
                            borderRadius: 6, padding: "5px 10px",
                            fontSize: 11, fontWeight: 600, cursor: isRetraining ? "not-allowed" : "pointer",
                            transition: "all 0.15s",
                          }}
                        >
                          {isRetraining ? "⚙️ Eğitiliyor..." : "↺ Yeniden Eğit"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Footer */}
        <div style={{ marginTop: 40, paddingTop: 20, borderTop: "1px solid rgba(255,255,255,0.06)", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <span style={{ color: "rgba(255,255,255,0.2)", fontSize: 12 }}>
            BIST ML Trading Bot — Paper Trading Modu · Sinyal otomatik olarak her 15 dk güncellenir
          </span>
          <span style={{ color: "rgba(255,255,255,0.15)", fontSize: 11 }}>
            Bu sistem yatırım tavsiyesi değildir.
          </span>
        </div>
      </div>
    </div>
  );
}
