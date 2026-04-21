import { Suspense } from "react";
import MLDashboard from "./MLDashboard";

export const metadata = {
  title: "ML Sinyaller — BIST Bot",
  description: "LSTM-XGBoost hibrit model sinyalleri, portföy durumu ve işlem geçmişi",
};

export default function MLPage() {
  return (
    <Suspense fallback={
      <div style={{ display: "flex", justifyContent: "center", alignItems: "center", height: "60vh", color: "#666" }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 40, marginBottom: 12 }}>⚙️</div>
          <div>Yükleniyor...</div>
        </div>
      </div>
    }>
      <MLDashboard />
    </Suspense>
  );
}
