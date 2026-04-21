"""
ml — Makine Öğrenmesi Çekirdeği Paketi.

Mimari: LSTM (sıralı özellik çıkarıcı) → XGBoost (final sınıflandırıcı)

Akış:
    FeaturePipeline çıktısı (n_samples, n_pca)
        → LSTMEncoder   : Sıralı pattern → 16 boyutlu latent vektör
        → HybridEnsemble: [latent | ham özellikler] → XGBoost → {-1, 0, +1}

Eğitim:
    from app.ml.trainer import WalkForwardTrainer
    trainer = WalkForwardTrainer()
    results = await trainer.run("THYAO")

Çıkarım:
    from app.ml.ensemble import HybridEnsemble
    model = HybridEnsemble.load("models/hybrid_v1/")
    signal = model.predict_signal(X_latest)  # → +1, 0, -1
"""
from .lstm_model import LSTMEncoder
from .xgboost_model import XGBoostClassifier
from .ensemble import HybridEnsemble

__all__ = ["LSTMEncoder", "XGBoostClassifier", "HybridEnsemble"]
