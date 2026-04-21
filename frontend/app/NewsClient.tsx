"use client";

import { useRouter } from "next/navigation";
import { useState, useCallback, useEffect } from "react";
import type { NewsImpact } from "./page";

interface NewsItem {
  id: string;
  source: string;
  title: string;
  url: string;
  published_at: string;
  summary: string | null;
  sentiment_label: string;
  sentiment_score: number;
}

interface NewsListResponse {
  total: number;
  offset: number;
  limit: number;
  items: NewsItem[];
}

interface Props {
  data: NewsListResponse;
  sources: string[];
  searchParams: Record<string, string>;
  impactsMap: Record<string, NewsImpact[]>;
}

const sentimentColors: Record<string, { bg: string; text: string }> = {
  positive: { bg: "#d4edda", text: "#155724" },
  negative: { bg: "#f8d7da", text: "#721c24" },
  neutral: { bg: "#e2e3e5", text: "#383d41" },
};

const directionColors: Record<string, { bg: string; text: string; icon: string }> = {
  up: { bg: "#d4edda", text: "#155724", icon: "↑" },
  down: { bg: "#f8d7da", text: "#721c24", icon: "↓" },
  neutral: { bg: "#e2e3e5", text: "#383d41", icon: "→" },
};

function formatDate(iso: string): string {
  return new Date(iso).toLocaleString("tr-TR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatPrice(price: number | null): string {
  if (price === null) return "—";
  return price.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatVolume(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (value >= 1_000_000_000) return `${(value / 1_000_000_000).toFixed(2)}B`;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}K`;
  return value.toFixed(0);
}

function parseSummary(summary: string): { text: string; imageUrl: string | null } {
  const imageMatch = summary.match(/<img[^>]+src=["']([^"']+)["'][^>]*>/i);
  const imageUrl = imageMatch?.[1] ?? null;
  const text = summary
    .replace(/<img[^>]*>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return { text, imageUrl };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function estimateConfidence(impact: NewsImpact, sentimentScore: number, publishedAt: string): number {
  const ageHours = Math.max(0, (Date.now() - new Date(publishedAt).getTime()) / (1000 * 60 * 60));
  const sentimentStrength = clamp(Math.abs(sentimentScore) * 450, 0, 35);
  const priceBonus = impact.current_price !== null ? 12 : 0;
  const directionBonus = impact.direction === "neutral" ? 0 : 8;
  const freshnessPenalty = clamp(ageHours * 1.2, 0, 20);
  return clamp(Math.round(38 + sentimentStrength + priceBonus + directionBonus - freshnessPenalty), 5, 95);
}

function estimateHorizon(impact: NewsImpact, publishedAt: string): string {
  const ageHours = Math.max(0, (Date.now() - new Date(publishedAt).getTime()) / (1000 * 60 * 60));
  if (impact.expected_move_pct >= 1.2 && ageHours <= 6) return "Gün içi (15dk-4s)";
  if (impact.expected_move_pct >= 0.5) return "Günlük";
  if (ageHours > 24) return "Kısa (etki zayıf)";
  return "Scalp/Kısa vade";
}

function calculateTrailingStop(impact: NewsImpact, publishedAt: string): number | null {
  if (impact.current_price === null || impact.direction === "neutral") return null;
  const ageHours = Math.max(0, (Date.now() - new Date(publishedAt).getTime()) / (1000 * 60 * 60));
  const decay = clamp(ageHours / 24, 0, 0.75);
  const baseStopPct = impact.current_price && impact.stop_price
    ? Math.abs((impact.current_price - impact.stop_price) / impact.current_price) * 100
    : Math.max(0.35, impact.expected_move_pct * 0.25);
  const tightenedPct = Math.max(0.2, baseStopPct * (1 - decay));

  if (impact.direction === "up") {
    return impact.current_price * (1 - tightenedPct / 100);
  }
  return impact.current_price * (1 + tightenedPct / 100);
}

function calculateExpectedPrice(impact: NewsImpact): number | null {
  if (impact.current_price === null || impact.expected_move_pct <= 0) return null;
  if (impact.direction === "up") {
    return impact.current_price * (1 + impact.expected_move_pct / 100);
  }
  if (impact.direction === "down") {
    return impact.current_price * (1 - impact.expected_move_pct / 100);
  }
  return null;
}

function ImpactCard({ impact, sentimentScore, publishedAt }: { impact: NewsImpact; sentimentScore: number; publishedAt: string }) {
  const dir = directionColors[impact.direction] ?? directionColors.neutral;
  const expectedPrice = calculateExpectedPrice(impact);
  const confidence = estimateConfidence(impact, sentimentScore, publishedAt);
  const horizon = estimateHorizon(impact, publishedAt);
  const trailingStop = calculateTrailingStop(impact, publishedAt);
  const protectionPct = Math.max(0, impact.expected_move_pct - impact.take_profit_pct);
  return (
    <div
      style={{
        border: "1px solid #e0e0e0",
        borderRadius: 8,
        padding: "10px 14px",
        minWidth: 200,
        background: "#fafafa",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
        <span style={{ fontWeight: 700, fontSize: 15, color: "#1a1a2e" }}>{impact.symbol}</span>
        <span
          style={{
            padding: "2px 8px",
            borderRadius: 12,
            fontSize: 12,
            fontWeight: 600,
            background: dir.bg,
            color: dir.text,
          }}
        >
          {dir.icon} {impact.direction === "up" ? "Yükseliş" : impact.direction === "down" ? "Düşüş" : "Nötr"}
        </span>
      </div>
      <div style={{ fontSize: 12, color: "#666", marginBottom: 2 }}>
        Tema: <strong style={{ color: "#333" }}>{impact.theme}</strong>
      </div>
      {impact.current_price !== null && (
        <div style={{ fontSize: 12, color: "#666", marginBottom: 2 }}>
          Fiyat: <strong style={{ color: "#333" }}>₺{formatPrice(impact.current_price)}</strong>
        </div>
      )}
      <div style={{ fontSize: 12, color: "#666", marginBottom: 2 }}>
        Beklenen Hk: <strong style={{ color: "#1565c0" }}>%{impact.expected_move_pct.toFixed(2)}</strong>
        <span style={{ marginLeft: 4, color: "#999" }}>(±%{impact.error_margin_pct})</span>
      </div>
      <div style={{ fontSize: 12, color: "#666", marginBottom: 2 }}>
        Guven Skoru: <strong style={{ color: "#2e7d32" }}>%{confidence}</strong>
      </div>
      <div style={{ fontSize: 12, color: "#666", marginBottom: 2 }}>
        Vade Tahmini: <strong style={{ color: "#333" }}>{horizon}</strong>
      </div>
      {expectedPrice !== null && (
        <div style={{ fontSize: 12, color: "#0d47a1", marginBottom: 2 }}>
          Beklenen Fiyat: <strong>₺{formatPrice(expectedPrice)}</strong>
        </div>
      )}
      {impact.take_profit_price !== null && (
        <div style={{ fontSize: 12, color: "#155724", marginBottom: 2 }}>
          ✅ Hedef: <strong>₺{formatPrice(impact.take_profit_price)}</strong>
          <span style={{ marginLeft: 4, color: "#999" }}>(+%{impact.take_profit_pct.toFixed(2)})</span>
        </div>
      )}
      {impact.stop_price !== null && (
        <div style={{ fontSize: 12, color: "#721c24", marginBottom: 2 }}>
          🛑 Stop: <strong>₺{formatPrice(impact.stop_price)}</strong>
        </div>
      )}
      {trailingStop !== null && (
        <div style={{ fontSize: 12, color: "#6a1b9a", marginBottom: 2 }}>
          Trailing Stop: <strong>₺{formatPrice(trailingStop)}</strong>
        </div>
      )}
      <div style={{ fontSize: 11, color: "#777", marginBottom: 2 }}>
        Hata Payi (Proxy): ±%{protectionPct.toFixed(2)}
      </div>
      <div style={{ fontSize: 11, color: "#555", marginBottom: 2 }}>
        Hacim: <strong>{formatVolume(impact.latest_volume ?? null)}</strong>
        <span style={{ marginLeft: 4, color: "#888" }}>
          (30g Ort: {formatVolume(impact.avg_volume_30d ?? null)}
          {impact.volume_ratio !== null && impact.volume_ratio !== undefined
            ? `, x${impact.volume_ratio.toFixed(2)}`
            : ""}
          )
        </span>
      </div>
      <div style={{ fontSize: 11, color: "#555", marginBottom: 2 }}>
        Backtest: {impact.backtest_win_rate !== null && impact.backtest_win_rate !== undefined
          ? <strong>%{impact.backtest_win_rate.toFixed(1)}</strong>
          : <strong>—</strong>}
        <span style={{ marginLeft: 4, color: "#888" }}>
          {impact.backtest_sample_size !== null && impact.backtest_sample_size !== undefined
            ? `(n=${impact.backtest_sample_size}`
            : ""}
          {impact.backtest_avg_error_pct !== null && impact.backtest_avg_error_pct !== undefined
            ? `, ort hata %${impact.backtest_avg_error_pct.toFixed(2)})`
            : impact.backtest_sample_size !== null && impact.backtest_sample_size !== undefined
            ? ")"
            : ""}
        </span>
      </div>
      {impact.atr14_pct !== null && impact.atr14_pct !== undefined && (
        <div style={{ fontSize: 11, color: "#555" }}>
          ATR(14): <strong>%{impact.atr14_pct.toFixed(2)}</strong>
        </div>
      )}
      {impact.current_price === null && (
        <div style={{ fontSize: 11, color: "#aaa", fontStyle: "italic" }}>Fiyat alınamadı</div>
      )}
    </div>
  );
}

export default function NewsClient({ data, sources, searchParams, impactsMap }: Props) {
  const router = useRouter();
  const [loading, setLoading] = useState(false);

  // Reset loading state when the server component delivers fresh data
  useEffect(() => {
    setLoading(false);
  }, [data, searchParams]);

  const navigate = useCallback(
    (updates: Record<string, string>) => {
      setLoading(true);
      const params = new URLSearchParams({ ...searchParams, ...updates });
      // Remove empty params
      for (const [k, v] of Array.from(params.entries())) {
        if (!v) params.delete(k);
      }
      router.push(`/?${params.toString()}`);
      // loading resets naturally when the server component re-renders
    },
    [router, searchParams]
  );

  const now = new Date();
  const last24h = new Date(now.getTime() - 24 * 60 * 60 * 1000).toISOString();
  const last3d = new Date(now.getTime() - 3 * 24 * 60 * 60 * 1000).toISOString();

  const currentOffset = parseInt(searchParams.offset ?? "0", 10);
  const currentLimit = parseInt(searchParams.limit ?? "50", 10);
  const totalPages = Math.ceil(data.total / currentLimit);
  const currentPage = Math.floor(currentOffset / currentLimit) + 1;

  return (
    <div style={{ maxWidth: 900, margin: "0 auto", padding: "24px 16px" }}>
      {/* Header */}
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 28, fontWeight: 700, color: "#1a1a2e", marginBottom: 4 }}>
          📈 BIST Borsa Haberleri
        </h1>
        <p style={{ color: "#666", fontSize: 14 }}>
          Borsa İstanbul haber akışı — {data.total} haber
        </p>
      </div>

      {/* Filters */}
      <div
        style={{
          background: "#fff",
          borderRadius: 10,
          padding: "16px 20px",
          marginBottom: 20,
          boxShadow: "0 1px 4px rgba(0,0,0,0.08)",
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          alignItems: "center",
        }}
      >
        {/* Source filter */}
        <select
          value={searchParams.source ?? ""}
          onChange={(e) => navigate({ source: e.target.value, offset: "0" })}
          style={{
            padding: "8px 12px",
            borderRadius: 6,
            border: "1px solid #ddd",
            fontSize: 14,
            cursor: "pointer",
          }}
        >
          <option value="">Tüm Kaynaklar</option>
          {sources.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        {/* Sentiment filter */}
        <select
          value={searchParams.sentiment ?? ""}
          onChange={(e) => navigate({ sentiment: e.target.value, offset: "0" })}
          style={{
            padding: "8px 12px",
            borderRadius: 6,
            border: "1px solid #ddd",
            fontSize: 14,
            cursor: "pointer",
          }}
        >
          <option value="">Tüm Duygu</option>
          <option value="positive">Pozitif</option>
          <option value="negative">Negatif</option>
          <option value="neutral">Nötr</option>
        </select>

        {/* Date range buttons */}
        <div style={{ display: "flex", gap: 8 }}>
          {[
            { label: "Son 24 Saat", from: last24h },
            { label: "Son 3 Gün", from: last3d },
            { label: "Tümü", from: "" },
          ].map(({ label, from }) => {
            const isActive = (searchParams.from ?? "") === from;
            return (
              <button
                key={label}
                onClick={() => navigate({ from, offset: "0" })}
                style={{
                  padding: "8px 14px",
                  borderRadius: 6,
                  border: isActive ? "2px solid #0070f3" : "1px solid #ddd",
                  background: isActive ? "#0070f3" : "#fff",
                  color: isActive ? "#fff" : "#333",
                  fontSize: 13,
                  cursor: "pointer",
                  fontWeight: isActive ? 600 : 400,
                  transition: "all 0.15s",
                }}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {/* News Cards */}
      {loading ? (
        <div style={{ textAlign: "center", padding: 40, color: "#666" }}>Yükleniyor...</div>
      ) : data.items.length === 0 ? (
        <div
          style={{
            textAlign: "center",
            padding: 40,
            background: "#fff",
            borderRadius: 10,
            color: "#666",
          }}
        >
          Haber bulunamadı.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {data.items.map((item) => {
            const sentiment = sentimentColors[item.sentiment_label] ?? sentimentColors.neutral;
            const impacts = impactsMap[item.id] ?? [];
            const parsedSummary = item.summary ? parseSummary(item.summary) : null;
            return (
              <div
                key={item.id}
                style={{
                  background: "#fff",
                  borderRadius: 10,
                  padding: "16px 20px",
                  boxShadow: "0 1px 4px rgba(0,0,0,0.07)",
                  borderLeft: `4px solid ${
                    item.sentiment_label === "positive"
                      ? "#28a745"
                      : item.sentiment_label === "negative"
                      ? "#dc3545"
                      : "#adb5bd"
                  }`,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "flex-start",
                    flexWrap: "wrap",
                    gap: 8,
                    marginBottom: 8,
                  }}
                >
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={{
                      fontSize: 16,
                      fontWeight: 600,
                      color: "#1a1a2e",
                      flex: 1,
                      minWidth: 200,
                    }}
                  >
                    {item.title}
                  </a>
                  <span
                    style={{
                      padding: "3px 10px",
                      borderRadius: 20,
                      fontSize: 12,
                      fontWeight: 600,
                      background: sentiment.bg,
                      color: sentiment.text,
                      whiteSpace: "nowrap",
                    }}
                  >
                    {item.sentiment_label === "positive"
                      ? "✅ Pozitif"
                      : item.sentiment_label === "negative"
                      ? "🔴 Negatif"
                      : "⚪ Nötr"}
                  </span>
                </div>
                {parsedSummary?.imageUrl && (
                  <img
                    src={parsedSummary.imageUrl}
                    alt={item.title}
                    loading="lazy"
                    style={{ width: "100%", maxHeight: 220, objectFit: "cover", borderRadius: 8, marginBottom: 8 }}
                  />
                )}
                {parsedSummary?.text && (
                  <p
                    style={{
                      fontSize: 14,
                      color: "#555",
                      marginBottom: 8,
                      display: "-webkit-box",
                      WebkitLineClamp: 2,
                      WebkitBoxOrient: "vertical",
                      overflow: "hidden",
                    }}
                  >
                    {parsedSummary.text}
                  </p>
                )}
                <div style={{ display: "flex", gap: 16, fontSize: 12, color: "#888" }}>
                  <span>
                    🗞️ <strong>{item.source}</strong>
                  </span>
                  <span>🕒 {formatDate(item.published_at)}</span>
                  <span>📊 Skor: {item.sentiment_score.toFixed(3)}</span>
                </div>

                {/* Impacts / Signals */}
                {impacts.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <div
                      style={{
                        fontSize: 12,
                        fontWeight: 600,
                        color: "#555",
                        marginBottom: 8,
                        textTransform: "uppercase",
                        letterSpacing: "0.05em",
                      }}
                    >
                      📌 İlgili Hisseler / Sinyaller
                    </div>
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: 10,
                      }}
                    >
                      {impacts.map((impact) => (
                        <ImpactCard
                          key={impact.id}
                          impact={impact}
                          sentimentScore={item.sentiment_score}
                          publishedAt={item.published_at}
                        />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Pagination */}
      {data.total > currentLimit && (
        <div
          style={{
            display: "flex",
            justifyContent: "center",
            alignItems: "center",
            gap: 12,
            marginTop: 24,
          }}
        >
          <button
            disabled={currentPage <= 1}
            onClick={() =>
              navigate({ offset: String(Math.max(0, currentOffset - currentLimit)) })
            }
            style={{
              padding: "8px 18px",
              borderRadius: 6,
              border: "1px solid #ddd",
              background: currentPage <= 1 ? "#f5f5f5" : "#fff",
              cursor: currentPage <= 1 ? "not-allowed" : "pointer",
              color: currentPage <= 1 ? "#aaa" : "#333",
            }}
          >
            ← Önceki
          </button>
          <span style={{ fontSize: 14, color: "#666" }}>
            Sayfa {currentPage} / {totalPages}
          </span>
          <button
            disabled={currentPage >= totalPages}
            onClick={() => navigate({ offset: String(currentOffset + currentLimit) })}
            style={{
              padding: "8px 18px",
              borderRadius: 6,
              border: "1px solid #ddd",
              background: currentPage >= totalPages ? "#f5f5f5" : "#fff",
              cursor: currentPage >= totalPages ? "not-allowed" : "pointer",
              color: currentPage >= totalPages ? "#aaa" : "#333",
            }}
          >
            Sonraki →
          </button>
        </div>
      )}
    </div>
  );
}
