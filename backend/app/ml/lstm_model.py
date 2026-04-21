"""
LSTM Sıralı Özellik Çıkarıcı (Encoder).

Rol:
    Ham özellik matrisini pencere (lookback) bazlı sekanslara böler
    ve her sekans için 16 boyutlu latent (gizli) bir temsil üretir.
    Bu latent temsil, XGBoost sınıflandırıcısına giriş olarak verilir.

Mimari:
    Input(lookback, n_features)
    → LSTM(128, return_sequences=True) + Dropout(0.2)
    → LSTM(64,  return_sequences=False) + Dropout(0.2)
    → Dense(32, relu)
    → Dense(LATENT_DIM=16)   ← XGBoost'a beslenen çıktı

Eğitim:
    LSTM, auxiliary bir sınıflandırma başlığıyla eğitilir.
    Eğitim bittikten sonra Dense(3) başlığı kesilir;
    sadece 16 boyutlu encoder çıktısı kullanılır.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# TensorFlow lazy import
_TF_AVAILABLE = False
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # TF verbose log kapat
    import tensorflow as tf                    # type: ignore
    from tensorflow import keras               # type: ignore
    _TF_AVAILABLE = True
    logger.info("[LSTMEncoder] TensorFlow %s yüklendi.", tf.__version__)
except ImportError:
    logger.warning(
        "[LSTMEncoder] TensorFlow bulunamadı. "
        "pip install tensorflow"
    )

LATENT_DIM = 16
DEFAULT_LOOKBACK = 40  # 40 bar × 15 dk = 10 saat geçmiş bağlam


def create_sequences(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    lookback: int = DEFAULT_LOOKBACK,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    2D özellik matrisini 3D sıralı sekans tensörüne dönüştürür.

    Args:
        X        : (n_samples, n_features)
        y        : (n_samples,)  ← etiket; None ise sadece X döner.
        lookback : Kaç bar geriye bakılacak.

    Returns:
        X_seq : (n_samples - lookback, lookback, n_features)
        y_seq : (n_samples - lookback,)  veya None
    """
    n = len(X)
    if n <= lookback:
        raise ValueError(
            f"Veri boyutu ({n}) lookback'ten ({lookback}) büyük olmalı."
        )

    X_seq = np.array([X[i:i + lookback] for i in range(n - lookback)])

    if y is not None:
        y_seq = y[lookback:]
        return X_seq, y_seq

    return X_seq, None


class LSTMEncoder:
    """
    LSTM tabanlı sıralı özellik çıkarıcı.

    Kullanım (Eğitim):
        encoder = LSTMEncoder(lookback=40, n_features=22)
        history = encoder.fit(X_train_seq, y_train, epochs=50)
        encoder.save("models/lstm_v1/")

    Kullanım (Çıkarım):
        encoder = LSTMEncoder.load("models/lstm_v1/")
        latent = encoder.encode(X_new_seq)   # (n, 16)
    """

    def __init__(
        self,
        lookback: int = DEFAULT_LOOKBACK,
        n_features: int = 22,
        latent_dim: int = LATENT_DIM,
        dropout_rate: float = 0.2,
    ) -> None:
        self.lookback     = lookback
        self.n_features   = n_features
        self.latent_dim   = latent_dim
        self.dropout_rate = dropout_rate

        self._encoder_model: Optional[object] = None  # keras encoder çıkışı
        self._full_model:    Optional[object] = None  # eğitim modeli
        self._is_fitted:     bool = False

    # ------------------------------------------------------------------
    # Model inşası
    # ------------------------------------------------------------------
    def _build(self, n_classes: int = 3) -> None:
        """
        İki aşamalı Keras modeli oluşturur:
            1. full_model  : LSTM + Dense(3 sınıf) — eğitim için
            2. encoder     : full_model'in latent katmanına kadar olan kısım — çıkarım için
        """
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow gerekli: pip install tensorflow")

        inp = keras.Input(shape=(self.lookback, self.n_features), name="seq_input")

        x = keras.layers.LSTM(128, return_sequences=True, name="lstm_1")(inp)
        x = keras.layers.Dropout(self.dropout_rate, name="drop_1")(x)

        x = keras.layers.LSTM(64, return_sequences=False, name="lstm_2")(x)
        x = keras.layers.Dropout(self.dropout_rate, name="drop_2")(x)

        x = keras.layers.Dense(32, activation="relu", name="dense_32")(x)

        latent = keras.layers.Dense(
            self.latent_dim, activation="linear", name="latent"
        )(x)

        # Eğitim başlığı (softmax → 3 sınıf)
        out = keras.layers.Dense(n_classes, activation="softmax", name="output")(latent)

        self._full_model = keras.Model(inputs=inp, outputs=out, name="lstm_full")
        self._full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        # Encoder: giriş → latent (klasifikasyon başlığı kesilmiş)
        self._encoder_model = keras.Model(
            inputs=inp, outputs=latent, name="lstm_encoder"
        )

        logger.info(
            "[LSTMEncoder] Model oluşturuldu: "
            "Input(%d, %d) → LSTM(128→64) → Dense(32) → Latent(%d) → Softmax(3)",
            self.lookback, self.n_features, self.latent_dim,
        )

    # ------------------------------------------------------------------
    # Eğitim
    # ------------------------------------------------------------------
    def fit(
        self,
        X_seq: np.ndarray,
        y: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        validation_split: float = 0.15,
        class_weight: Optional[dict] = None,
        verbose: int = 0,
    ) -> object:
        """
        LSTM modelini eğitir.

        Args:
            X_seq            : (n, lookback, n_features) — create_sequences() çıktısı
            y                : (n,) — {0, 1, 2} sınıf etiketleri (−1→0, 0→1, +1→2)
            epochs           : Eğitim döngüsü sayısı.
            batch_size       : Mini-batch boyutu.
            validation_split : Doğrulama veri oranı.
            class_weight     : Dengesiz sınıflar için ağırlık sözlüğü.
            verbose          : Keras ilerleme çubuğu (0=sessiz, 1=bar).

        Returns:
            Keras History nesnesi.
        """
        if self._full_model is None:
            self._build(n_classes=3)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=0,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=0,
            ),
        ]

        history = self._full_model.fit(
            X_seq, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=verbose,
        )
        self._is_fitted = True
        val_acc = max(history.history.get("val_accuracy", [0]))
        logger.info(
            "[LSTMEncoder] Eğitim tamamlandı — En iyi val_acc: %.4f", val_acc
        )
        return history

    # ------------------------------------------------------------------
    # Çıkarım
    # ------------------------------------------------------------------
    def encode(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Sekans tensöründen latent vektörler üretir.

        Args:
            X_seq : (n, lookback, n_features)

        Returns:
            latent : (n, LATENT_DIM=16)
        """
        if not self._is_fitted or self._encoder_model is None:
            raise RuntimeError("Model henüz eğitilmedi. fit() önce çağrılmalı.")
        return self._encoder_model.predict(X_seq, verbose=0)

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        """Tam model tahmin olasılıkları — test için."""
        if self._full_model is None:
            raise RuntimeError("Model henüz eğitilmedi.")
        return self._full_model.predict(X_seq, verbose=0)

    # ------------------------------------------------------------------
    # Kaydet / Yükle
    # ------------------------------------------------------------------
    def save(self, directory: str) -> None:
        """
        Hem tam modeli hem encoder'ı kaydeder.
        directory/
            full_model.keras
            encoder_model.keras
            config.json
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        self._full_model.save(path / "full_model.keras")
        self._encoder_model.save(path / "encoder_model.keras")

        import json
        config = {
            "lookback": self.lookback,
            "n_features": self.n_features,
            "latent_dim": self.latent_dim,
            "dropout_rate": self.dropout_rate,
        }
        (path / "lstm_config.json").write_text(json.dumps(config, indent=2))
        logger.info("[LSTMEncoder] Kaydedildi: %s", path)

    @classmethod
    def load(cls, directory: str) -> "LSTMEncoder":
        """Kaydedilmiş modeli yükler."""
        if not _TF_AVAILABLE:
            raise ImportError("TensorFlow gerekli.")
        path = Path(directory)

        import json
        config = json.loads((path / "lstm_config.json").read_text())

        obj = cls(**config)
        obj._full_model    = keras.models.load_model(path / "full_model.keras")
        obj._encoder_model = keras.models.load_model(path / "encoder_model.keras")
        obj._is_fitted     = True
        logger.info("[LSTMEncoder] Yüklendi: %s", path)
        return obj


# ------------------------------------------------------------------
# Etiket dönüşüm yardımcıları
# ------------------------------------------------------------------
def labels_to_classes(y: np.ndarray) -> np.ndarray:
    """Triple-Barrier {-1, 0, +1} → {0, 1, 2} (Keras sparse_categorical için)."""
    return (y + 1).astype(int)


def classes_to_labels(y_cls: np.ndarray) -> np.ndarray:
    """{0, 1, 2} → {-1, 0, +1}"""
    return (y_cls - 1).astype(float)


def compute_class_weights(y_cls: np.ndarray) -> dict:
    """Sınıf dengesizliği için ağırlık sözlüğü hesaplar."""
    from sklearn.utils.class_weight import compute_class_weight  # type: ignore
    classes = np.unique(y_cls)
    weights = compute_class_weight("balanced", classes=classes, y=y_cls)
    return dict(zip(classes.tolist(), weights.tolist()))
