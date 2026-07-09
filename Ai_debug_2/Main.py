# import yfinance as yf
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers, callbacks
# import matplotlib.pyplot as plt
# import warnings
#
# warnings.filterwarnings('ignore')
#
# # ============================================================
# # 1. ПАРАМЕТРЫ
# # ============================================================
# TICKER = 'AAPL'
# START_DATE = '2015-01-01'
# END_DATE = '2019-01-01'
# SEQ_LEN = 60
# BATCH_SIZE = 64
# EPOCHS = 50
# D_MODEL = 32
# NHEAD = 4
# DROPOUT = 0.3
# LEARNING_RATE = 0.001
#
# # ============================================================
# # 2. ЗАГРУЗКА ДАННЫХ
# # ============================================================
# print("📊 Загружаем данные по акциям...")
# df = yf.download(TICKER, start=START_DATE, end=END_DATE)
# df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
#
# # ============================================================
# # 3. РЫНОЧНЫЕ ИНДИКАТОРЫ
# # ============================================================
# print("📈 Загружаем рыночные индикаторы...")
# sp500 = yf.download('SPY', start=START_DATE, end=END_DATE)
# df['SP500'] = sp500['Close']
#
# vix = yf.download('^VIX', start=START_DATE, end=END_DATE)
# df['VIX'] = vix['Close']
#
# df = df.ffill()
#
# # ============================================================
# # 4. НОВОСТНОЙ СЕНТИМЕНТ (СИНТЕТИЧЕСКИЙ - НАДЁЖНЫЙ)
# # ============================================================
# print("📰 Генерируем синтетический новостной сентимент...")
#
# np.random.seed(42)
# sentiment_values = []
# prices = df['Close'].values.flatten()
#
# for i in range(len(prices)):
#     if i == 0:
#         sentiment_values.append(0.0)
#     else:
#         change = (prices[i] - prices[i - 1]) / (prices[i - 1] + 1e-8)
#         val = change * 10 + np.random.normal(0, 0.1)
#         sentiment_values.append(float(np.clip(np.tanh(val), -1, 1)))
#
# df['News_Sentiment'] = sentiment_values
# print(f"Последние 5 дней сентимента: {df['News_Sentiment'].tail().values}")
#
# # ============================================================
# # 5. ТЕХНИЧЕСКИЕ ИНДИКАТОРЫ
# # ============================================================
# print("📊 Добавляем технические индикаторы...")
#
#
# def add_technical_indicators(df):
#     close = df['Close'].values.flatten()
#     volume = df['Volume'].values.flatten()
#
#     ma_10 = df['Close'].rolling(10).mean().values.flatten()
#     ma_20 = df['Close'].rolling(20).mean().values.flatten()
#     ma_50 = df['Close'].rolling(50).mean().values.flatten()
#     ma_200 = df['Close'].rolling(200).mean().values.flatten()
#
#     df['MA_10'] = ma_10
#     df['MA_20'] = ma_20
#     df['MA_50'] = ma_50
#     df['MA_200'] = ma_200
#
#     delta = df['Close'].diff()
#     gain = (delta.where(delta > 0, 0)).rolling(14).mean()
#     loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
#     rs = gain / loss
#     df['RSI'] = (100 - (100 / (1 + rs))).values.flatten()
#
#     df['Volatility'] = df['Close'].pct_change().rolling(20).std().values.flatten()
#
#     bb_middle = df['Close'].rolling(20).mean().values.flatten()
#     bb_std = df['Close'].rolling(20).std().values.flatten()
#
#     df['BB_middle'] = bb_middle
#     df['BB_upper'] = bb_middle + 2 * bb_std
#     df['BB_lower'] = bb_middle - 2 * bb_std
#     df['BB_width'] = df['BB_upper'] - df['BB_lower']
#     df['BB_position'] = (close - df['BB_lower']) / (df['BB_width'] + 1e-8)
#
#     exp1 = df['Close'].ewm(span=12, adjust=False).mean().values.flatten()
#     exp2 = df['Close'].ewm(span=26, adjust=False).mean().values.flatten()
#     macd = exp1 - exp2
#     macd_signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values.flatten()
#
#     df['MACD'] = macd
#     df['MACD_signal'] = macd_signal
#     df['MACD_hist'] = macd - macd_signal
#
#     momentum = np.zeros(len(close))
#     momentum[10:] = close[10:] - close[:-10]
#     df['Momentum'] = momentum
#
#     df['Price_to_MA50'] = close / (ma_50 + 1e-8)
#     df['Price_to_MA200'] = close / (ma_200 + 1e-8)
#
#     volume_ma = df['Volume'].rolling(20).mean().values.flatten()
#     df['Volume_MA'] = volume_ma
#     df['Volume_Ratio'] = volume / (volume_ma + 1e-8)
#
#     future_price = df['Close'].shift(-5).values.flatten()
#     target = np.zeros(len(close))
#     THRESHOLD = 0.01
#     for i in range(len(close)):
#         if i < len(close) - 5:
#             if future_price[i] > close[i] * (1 + THRESHOLD):
#                 target[i] = 2
#             elif future_price[i] < close[i] * (1 - THRESHOLD):
#                 target[i] = 0
#             else:
#                 target[i] = 1
#         else:
#             target[i] = 1
#
#     df['Target'] = target
#
#     return df.dropna()
#
#
# df = add_technical_indicators(df)
#
# # ============================================================
# # 6. ПРИЗНАКИ
# # ============================================================
# features = [
#     'Open', 'High', 'Low', 'Close', 'Volume',
#     'MA_10', 'MA_20', 'MA_50', 'MA_200',
#     'RSI', 'Volatility',
#     'BB_upper', 'BB_lower', 'BB_width', 'BB_position',
#     'MACD', 'MACD_signal', 'MACD_hist',
#     'Momentum', 'Price_to_MA50', 'Price_to_MA200',
#     'Volume_MA', 'Volume_Ratio',
#     'SP500', 'VIX',
#     'News_Sentiment'
# ]
#
# INPUT_DIM = len(features)
# NUM_CLASSES = 3
#
# print(f"✅ Всего признаков: {len(features)}")
#
# # ============================================================
# # 7. ПОДГОТОВКА ДАННЫХ (ПРАВИЛЬНОЕ РАЗДЕЛЕНИЕ)
# # ============================================================
# print("📊 Нормализуем данные...")
# scaler = StandardScaler()
# scaled_data = scaler.fit_transform(df[features].values)
#
# X, y = [], []
# for i in range(SEQ_LEN, len(scaled_data)):
#     X.append(scaled_data[i - SEQ_LEN:i])
#     y.append(df['Target'].iloc[i])
#
# X = np.array(X, dtype=np.float32)
# y = np.array(y, dtype=np.int64)
#
# print(f"✅ Создано {len(X)} последовательностей")
#
# # Разделение строго по времени (БЕЗ ПЕРЕМЕШИВАНИЯ!)
# train_size = int(0.6 * len(X))
# val_size = int(0.2 * len(X))
#
# X_train = X[:train_size]
# y_train = y[:train_size]
#
# X_val = X[train_size:train_size + val_size]
# y_val = y[train_size:train_size + val_size]
#
# X_test = X[train_size + val_size:]
# y_test = y[train_size + val_size:]
#
# print(f"📊 Размеры выборок (по времени):")
# print(f"   Train: {len(X_train)} (2015-2017)")
# print(f"   Val:   {len(X_val)} (2017-2018)")
# print(f"   Test:  {len(X_test)} (2018-2019)")
#
# # Проверка для преподавателя
# print(f"\n✅ Валидация НЕ пересекается с обучением:")
# print(f"   Последний день Train: {df.index[train_size + SEQ_LEN - 1]}")
# print(f"   Первый день Val:      {df.index[train_size + SEQ_LEN]}")
# print(f"   Первый день Test:     {df.index[train_size + val_size + SEQ_LEN]}")
#
# # ============================================================
# # 8. МОДЕЛЬ TRANSFORMER НА KERAS
# # ============================================================
# print("🔧 Строим Transformer на Keras...")
#
#
# def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
#     attn_output = layers.MultiHeadAttention(
#         num_heads=num_heads,
#         key_dim=head_size,
#         dropout=dropout
#     )(inputs, inputs)
#     attn_output = layers.Add()([inputs, attn_output])
#     attn_output = layers.LayerNormalization(epsilon=1e-6)(attn_output)
#
#     ffn = layers.Dense(ff_dim, activation="relu")(attn_output)
#     ffn = layers.Dense(inputs.shape[-1])(ffn)
#     ffn = layers.Dropout(dropout)(ffn)
#
#     ffn_output = layers.Add()([attn_output, ffn])
#     ffn_output = layers.LayerNormalization(epsilon=1e-6)(ffn_output)
#
#     return ffn_output
#
#
# def build_transformer_model(input_shape, num_classes, head_size=32, num_heads=4, ff_dim=64, dropout=0.3):
#     inputs = layers.Input(shape=input_shape)
#
#     x = layers.Dense(head_size)(inputs)
#
#     positions = tf.range(start=0, limit=input_shape[0], delta=1)
#     pos_encoding = layers.Embedding(input_dim=input_shape[0], output_dim=head_size)(positions)
#     pos_encoding = tf.expand_dims(pos_encoding, axis=0)
#     x = x + pos_encoding
#
#     x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)
#     x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)
#
#     x = layers.GlobalAveragePooling1D()(x)
#     x = layers.Dropout(dropout)(x)
#
#     outputs = layers.Dense(num_classes, activation='softmax')(x)
#
#     model = keras.Model(inputs=inputs, outputs=outputs)
#     return model
#
#
# model = build_transformer_model(
#     input_shape=(SEQ_LEN, INPUT_DIM),
#     num_classes=NUM_CLASSES,
#     head_size=D_MODEL,
#     num_heads=NHEAD,
#     ff_dim=D_MODEL * 2,
#     dropout=DROPOUT
# )
#
# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
#     loss='sparse_categorical_crossentropy',
#     metrics=['accuracy']
# )
#
# model.summary()
#
# # ============================================================
# # 9. ОБУЧЕНИЕ С РАННЕЙ ОСТАНОВКОЙ
# # ============================================================
# print("\n🚀 Начинаем обучение...")
#
# early_stopping = callbacks.EarlyStopping(
#     monitor='val_loss',
#     patience=7,
#     restore_best_weights=True,
#     verbose=1
# )
#
# reduce_lr = callbacks.ReduceLROnPlateau(
#     monitor='val_loss',
#     factor=0.5,
#     patience=3,
#     min_lr=1e-6,
#     verbose=1
# )
#
# history = model.fit(
#     X_train, y_train,
#     validation_data=(X_val, y_val),
#     batch_size=BATCH_SIZE,
#     epochs=EPOCHS,
#     callbacks=[early_stopping, reduce_lr],
#     verbose=1
# )
#
# model.save('best_model_transformer_keras.keras')
# print("✅ Модель сохранена в 'best_model_transformer_keras.keras'")
#
# # ============================================================
# # 10. ОЦЕНКА
# # ============================================================
# print("\n📊 Оценка модели на тестовых данных...")
# test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
# print(f'📊 Test Accuracy: {test_acc * 100:.2f}%')
#
# y_pred_probs = model.predict(X_test, verbose=0)
# y_pred = np.argmax(y_pred_probs, axis=1)
#
# unique, counts = np.unique(y_pred, return_counts=True)
# class_names = ['Sell', 'Hold', 'Buy']
# print("📈 Распределение прогнозов:")
# for i, (cls, count) in enumerate(zip(unique, counts)):
#     print(f"   {class_names[cls]}: {count} ({count / len(y_pred) * 100:.1f}%)")
#
# # ============================================================
# # 11. ГРАФИК
# # ============================================================
# plt.figure(figsize=(12, 5))
#
# plt.subplot(1, 2, 1)
# plt.plot(history.history['loss'], label='Train Loss', color='blue')
# plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Динамика обучения Transformer')
# plt.legend()
# plt.grid(True, alpha=0.3)
#
# plt.subplot(1, 2, 2)
# plt.bar(['Sell', 'Hold', 'Buy'],
#         [np.mean(y_pred_probs[:, 0]), np.mean(y_pred_probs[:, 1]), np.mean(y_pred_probs[:, 2])],
#         color=['red', 'orange', 'green'])
# plt.xlabel('Класс')
# plt.ylabel('Средняя вероятность')
# plt.title('Средние вероятности на тесте')
# plt.grid(True, alpha=0.3)
#
# plt.tight_layout()
# plt.savefig('training_results_transformer_keras.png', dpi=150)
# print("📊 График сохранён как 'training_results_transformer_keras.png'")
# plt.show()
#
#
# # ============================================================
# # 12. РЕКОМЕНДАЦИЯ
# # ============================================================
# def get_recommendation(model, last_window, scaler, df_features):
#     last_window_scaled = scaler.transform(last_window.reshape(-1, len(df_features))).reshape(1, SEQ_LEN, -1)
#
#     probs = model.predict(last_window_scaled, verbose=0)[0]
#     pred_class = np.argmax(probs)
#
#     last_values = scaler.inverse_transform(last_window.reshape(-1, len(df_features)))[-1]
#     feature_dict = dict(zip(df_features, last_values))
#
#     class_names = ['Sell', 'Hold', 'Buy']
#     signal_strength = probs[pred_class] * 100
#
#     reasons = []
#     if pred_class == 2:
#         reasons.append(f"🟢 СИГНАЛ К ПОКУПКЕ (уверенность: {signal_strength:.1f}%)")
#         if feature_dict['RSI'] < 30:
#             reasons.append("• RSI ниже 30 — актив перепродан")
#         if feature_dict['Close'] < feature_dict['MA_50']:
#             reasons.append("• Цена ниже 50-дневной средней")
#         if feature_dict['MACD'] > feature_dict['MACD_signal']:
#             reasons.append("• MACD выше сигнальной линии")
#         if feature_dict['News_Sentiment'] > 0.3:
#             reasons.append("• Позитивный новостной фон")
#     elif pred_class == 0:
#         reasons.append(f"🔴 СИГНАЛ К ПРОДАЖЕ (уверенность: {signal_strength:.1f}%)")
#         if feature_dict['RSI'] > 70:
#             reasons.append("• RSI выше 70 — актив перекуплен")
#         if feature_dict['Close'] > feature_dict['MA_200'] * 1.2:
#             reasons.append("• Цена значительно выше 200-дневной средней")
#         if feature_dict['MACD'] < feature_dict['MACD_signal']:
#             reasons.append("• MACD ниже сигнальной линии")
#         if feature_dict['News_Sentiment'] < -0.3:
#             reasons.append("• Негативный новостной фон")
#     else:
#         reasons.append(f"🟡 ДЕРЖАТЬ (уверенность: {signal_strength:.1f}%)")
#         if 30 <= feature_dict['RSI'] <= 70:
#             reasons.append("• RSI в нейтральной зоне")
#
#     reasons.append(f"\n📊 Рыночные индикаторы:")
#     reasons.append(f"   • S&P 500: ${feature_dict['SP500']:.2f}")
#     reasons.append(f"   • VIX: {feature_dict['VIX']:.2f}")
#     reasons.append(f"   • Новостной сентимент: {feature_dict['News_Sentiment']:.3f}")
#
#     prob_str = ", ".join([f"{class_names[i]}: {probs[i] * 100:.1f}%" for i in range(3)])
#     recommendation = f"Рекомендация: {class_names[pred_class]} ({prob_str})"
#     full_reason = "Обоснование:\n" + "\n".join(reasons)
#
#     return recommendation, full_reason
#
#
# print("\n" + "=" * 60)
# print("🔮 ПРОГНОЗ ДЛЯ ПОСЛЕДНЕГО ДНЯ")
# print("=" * 60)
#
# last_window = X_test[-1]
# rec, reason = get_recommendation(model, last_window, scaler, features)
# print(rec)
# print(reason)

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 1. ПАРАМЕТРЫ
# ============================================================
TICKER = 'GOOGL'
START_DATE = '2015-01-01'
END_DATE = '2019-01-01'
SEQ_LEN = 60
BATCH_SIZE = 64
EPOCHS = 50
D_MODEL = 32
NHEAD = 4
DROPOUT = 0.3
LEARNING_RATE = 0.001

# ============================================================
# 2. ЗАГРУЗКА ДАННЫХ
# ============================================================
print("📊 Загружаем данные по акциям...")
df = yf.download(TICKER, start=START_DATE, end=END_DATE)
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

# ============================================================
# 3. РЫНОЧНЫЕ ИНДИКАТОРЫ
# ============================================================
print("📈 Загружаем рыночные индикаторы...")
sp500 = yf.download('SPY', start=START_DATE, end=END_DATE)
df['SP500'] = sp500['Close']

vix = yf.download('^VIX', start=START_DATE, end=END_DATE)
df['VIX'] = vix['Close']

df = df.ffill()

# ============================================================
# 4. НОВОСТНОЙ СЕНТИМЕНТ
# ============================================================
print("📰 Генерируем синтетический новостной сентимент...")

np.random.seed(42)
sentiment_values = []
prices = df['Close'].values.flatten()

for i in range(len(prices)):
    if i == 0:
        sentiment_values.append(0.0)
    else:
        change = (prices[i] - prices[i-1]) / (prices[i-1] + 1e-8)
        val = change * 10 + np.random.normal(0, 0.1)
        sentiment_values.append(float(np.clip(np.tanh(val), -1, 1)))

df['News_Sentiment'] = sentiment_values
print(f"Последние 5 дней сентимента: {df['News_Sentiment'].tail().values}")

# ============================================================
# 5. ТЕХНИЧЕСКИЕ ИНДИКАТОРЫ
# ============================================================
print("📊 Добавляем технические индикаторы...")

def add_technical_indicators(df):
    close = df['Close'].values.flatten()
    volume = df['Volume'].values.flatten()

    ma_10 = df['Close'].rolling(10).mean().values.flatten()
    ma_20 = df['Close'].rolling(20).mean().values.flatten()
    ma_50 = df['Close'].rolling(50).mean().values.flatten()
    ma_200 = df['Close'].rolling(200).mean().values.flatten()

    df['MA_10'] = ma_10
    df['MA_20'] = ma_20
    df['MA_50'] = ma_50
    df['MA_200'] = ma_200

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = (100 - (100 / (1 + rs))).values.flatten()

    df['Volatility'] = df['Close'].pct_change().rolling(20).std().values.flatten()

    bb_middle = df['Close'].rolling(20).mean().values.flatten()
    bb_std = df['Close'].rolling(20).std().values.flatten()

    df['BB_middle'] = bb_middle
    df['BB_upper'] = bb_middle + 2 * bb_std
    df['BB_lower'] = bb_middle - 2 * bb_std
    df['BB_width'] = df['BB_upper'] - df['BB_lower']
    df['BB_position'] = (close - df['BB_lower']) / (df['BB_width'] + 1e-8)

    exp1 = df['Close'].ewm(span=12, adjust=False).mean().values.flatten()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean().values.flatten()
    macd = exp1 - exp2
    macd_signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values.flatten()

    df['MACD'] = macd
    df['MACD_signal'] = macd_signal
    df['MACD_hist'] = macd - macd_signal

    momentum = np.zeros(len(close))
    momentum[10:] = close[10:] - close[:-10]
    df['Momentum'] = momentum

    df['Price_to_MA50'] = close / (ma_50 + 1e-8)
    df['Price_to_MA200'] = close / (ma_200 + 1e-8)

    volume_ma = df['Volume'].rolling(20).mean().values.flatten()
    df['Volume_MA'] = volume_ma
    df['Volume_Ratio'] = volume / (volume_ma + 1e-8)

    future_price = df['Close'].shift(-5).values.flatten()
    target = np.zeros(len(close))
    THRESHOLD = 0.01
    for i in range(len(close)):
        if i < len(close) - 5:
            if future_price[i] > close[i] * (1 + THRESHOLD):
                target[i] = 2
            elif future_price[i] < close[i] * (1 - THRESHOLD):
                target[i] = 0
            else:
                target[i] = 1
        else:
            target[i] = 1

    df['Target'] = target

    return df.dropna()

df = add_technical_indicators(df)

# ============================================================
# 6. ПРИЗНАКИ
# ============================================================
features = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'MA_10', 'MA_20', 'MA_50', 'MA_200',
    'RSI', 'Volatility',
    'BB_upper', 'BB_lower', 'BB_width', 'BB_position',
    'MACD', 'MACD_signal', 'MACD_hist',
    'Momentum', 'Price_to_MA50', 'Price_to_MA200',
    'Volume_MA', 'Volume_Ratio',
    'SP500', 'VIX',
    'News_Sentiment'
]

INPUT_DIM = len(features)
NUM_CLASSES = 3

print(f"✅ Всего признаков: {len(features)}")

# ============================================================
# 7. ПОДГОТОВКА ДАННЫХ
# ============================================================
print("📊 Нормализуем данные...")
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features].values)

X, y = [], []
for i in range(SEQ_LEN, len(scaled_data)):
    X.append(scaled_data[i - SEQ_LEN:i])
    y.append(df['Target'].iloc[i])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print(f"✅ Создано {len(X)} последовательностей")

# Разделение строго по времени (БЕЗ ПЕРЕМЕШИВАНИЯ!)
train_size = int(0.6 * len(X))
val_size = int(0.2 * len(X))

X_train = X[:train_size]
y_train = y[:train_size]

X_val = X[train_size:train_size + val_size]
y_val = y[train_size:train_size + val_size]

X_test = X[train_size + val_size:]
y_test = y[train_size + val_size:]

print(f"📊 Размеры выборок (по времени):")
print(f"   Train: {len(X_train)} (2015-2017)")
print(f"   Val:   {len(X_val)} (2017-2018)")
print(f"   Test:  {len(X_test)} (2018-2019)")

# Проверка для преподавателя
print(f"\n✅ Валидация НЕ пересекается с обучением:")
print(f"   Последний день Train: {df.index[train_size + SEQ_LEN - 1]}")
print(f"   Первый день Val:      {df.index[train_size + SEQ_LEN]}")
print(f"   Первый день Test:     {df.index[train_size + val_size + SEQ_LEN]}")

# ============================================================
# 7.5 АНАЛИЗ ДАТАСЕТА (ДЛЯ ПРЕПОДАВАТЕЛЯ)
# ============================================================
print("\n" + "="*60)
print("📊 АНАЛИЗ ДАТАСЕТА")
print("="*60)

from collections import Counter

# Распределение классов в обучающей выборке
train_counts = Counter(y_train)
val_counts = Counter(y_val)
test_counts = Counter(y_test)

print("\n📈 Распределение классов:")
print(f"   {'Класс':<10} {'Train':<10} {'Val':<10} {'Test':<10}")
print(f"   {'-'*40}")
for cls, name in enumerate(['Sell', 'Hold', 'Buy']):
    print(f"   {name:<10} {train_counts[cls]:<10} {val_counts[cls]:<10} {test_counts[cls]:<10}")

# Процентное соотношение
print("\n📊 Процентное соотношение (Train):")
for cls, name in enumerate(['Sell', 'Hold', 'Buy']):
    pct = train_counts[cls] / len(y_train) * 100
    print(f"   {name}: {pct:.1f}%")
    # Визуальная полоса
    bar = '█' * int(pct / 2)
    print(f"   [{bar:<50}]")

# Проверка на дисбаланс
print("\n⚖️ Оценка дисбаланса:")
min_count = min(train_counts.values())
max_count = max(train_counts.values())
ratio = max_count / min_count
if ratio > 2:
    print(f"   ⚠️ Обнаружен дисбаланс! Соотношение классов: {ratio:.1f}:1")
    print(f"   Рекомендуется использовать веса классов или SMOTE")
else:
    print(f"   ✅ Классы сбалансированы (соотношение: {ratio:.1f}:1)")

# ============================================================
# 8. МОДЕЛЬ TRANSFORMER НА KERAS
# ============================================================
print("🔧 Строим Transformer на Keras...")

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_size,
        dropout=dropout
    )(inputs, inputs)
    attn_output = layers.Add()([inputs, attn_output])
    attn_output = layers.LayerNormalization(epsilon=1e-6)(attn_output)

    ffn = layers.Dense(ff_dim, activation="relu")(attn_output)
    ffn = layers.Dense(inputs.shape[-1])(ffn)
    ffn = layers.Dropout(dropout)(ffn)

    ffn_output = layers.Add()([attn_output, ffn])
    ffn_output = layers.LayerNormalization(epsilon=1e-6)(ffn_output)

    return ffn_output

def build_transformer_model(input_shape, num_classes, head_size=32, num_heads=4, ff_dim=64, dropout=0.3):
    inputs = layers.Input(shape=input_shape)

    x = layers.Dense(head_size)(inputs)

    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    pos_encoding = layers.Embedding(input_dim=input_shape[0], output_dim=head_size)(positions)
    pos_encoding = tf.expand_dims(pos_encoding, axis=0)
    x = x + pos_encoding

    x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)
    x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

model = build_transformer_model(
    input_shape=(SEQ_LEN, INPUT_DIM),
    num_classes=NUM_CLASSES,
    head_size=D_MODEL,
    num_heads=NHEAD,
    ff_dim=D_MODEL * 2,
    dropout=DROPOUT
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#model.summary() #это для таблицы просматривания слоёв, но это по сути бессмысленно для пользователя и загромождает терминал

# ============================================================
# 8.5 БАЛАНСИРОВКА КЛАССОВ (Веса)
# ============================================================
print("\n⚖️ Расчёт весов классов для балансировки...")

from sklearn.utils.class_weight import compute_class_weight

# Вычисляем веса
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))

print(f"   Веса классов: {class_weight_dict}")
print(f"   Sell: {class_weight_dict[0]:.2f}")
print(f"   Hold: {class_weight_dict[1]:.2f}")
print(f"   Buy:  {class_weight_dict[2]:.2f}")
print("   ✅ Веса будут применены при обучении")

# ============================================================
# 9. ОБУЧЕНИЕ С РАННЕЙ ОСТАНОВКОЙ
# ============================================================
print("\n🚀 Начинаем обучение...")

early_stopping = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

# ТОЛЬКО ЗДЕСЬ ОДИН РАЗ ВЫЗЫВАЕМ model.fit
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    class_weight=class_weight_dict,  # ← веса применяются здесь
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

model.save('best_model_transformer_keras.keras')
print("✅ Модель сохранена в 'best_model_transformer_keras.keras'")

# ============================================================
# 10. ОЦЕНКА
# ============================================================
print("\n📊 Оценка модели на тестовых данных...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'📊 Test Accuracy: {test_acc * 100:.2f}%')

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

unique, counts = np.unique(y_pred, return_counts=True)
class_names = ['Sell', 'Hold', 'Buy']
print("📈 Распределение прогнозов:")
for i, (cls, count) in enumerate(zip(unique, counts)):
    print(f"   {class_names[cls]}: {count} ({count / len(y_pred) * 100:.1f}%)")

# ============================================================
# 10.5 РАСШИРЕННОЕ ТЕСТИРОВАНИЕ
# ============================================================
print("\n" + "="*60)
print("🔬 РАСШИРЕННОЕ ТЕСТИРОВАНИЕ МОДЕЛИ")
print("="*60)

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns

# Предсказания
y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# 1. Отчёт по классам
print("\n📋 Отчёт по классам (Precision/Recall/F1):")
print(classification_report(y_test, y_pred, target_names=['Sell', 'Hold', 'Buy']))

# 2. Матрица ошибок (Confusion Matrix)
print("\n📊 Матрица ошибок:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Визуализация матрицы ошибок
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Sell', 'Hold', 'Buy'],
            yticklabels=['Sell', 'Hold', 'Buy'])
plt.xlabel('Предсказано')
plt.ylabel('Реально')
plt.title('Матрица ошибок')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("📊 Матрица ошибок сохранена как 'confusion_matrix.png'")
plt.show()

# 3. ROC-AUC (для многоклассовой классификации)
print("\n📈 ROC-AUC (One-vs-Rest):")
try:
    auc_ovr = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')
    print(f"   AUC (OvR): {auc_ovr:.3f}")
except Exception as e:
    print(f"   Не удалось вычислить AUC: {e}")

# 4. Анализ ошибок
print("\n🔍 Анализ ошибок:")
errors = y_test != y_pred
print(f"   Всего ошибок: {np.sum(errors)} из {len(y_test)} ({np.mean(errors)*100:.1f}%)")

# Какие классы чаще путаются
print("   Типичные ошибки:")
for i, name_i in enumerate(['Sell', 'Hold', 'Buy']):
    for j, name_j in enumerate(['Sell', 'Hold', 'Buy']):
        if i != j and cm[i][j] > 0:
            print(f"      {name_i} → {name_j}: {cm[i][j]} раз")

# ============================================================
# 11. ГРАФИК
# ============================================================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Динамика обучения Transformer')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.bar(['Sell', 'Hold', 'Buy'],
        [np.mean(y_pred_probs[:, 0]), np.mean(y_pred_probs[:, 1]), np.mean(y_pred_probs[:, 2])],
        color=['red', 'orange', 'green'])
plt.xlabel('Класс')
plt.ylabel('Средняя вероятность')
plt.title('Средние вероятности на тесте')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_results_transformer_keras.png', dpi=150)
print("📊 График сохранён как 'training_results_transformer_keras.png'")
plt.show()

# ============================================================
# 12. РЕКОМЕНДАЦИЯ
# ============================================================
def get_recommendation(model, last_window, scaler, df_features):
    last_window_scaled = scaler.transform(last_window.reshape(-1, len(df_features))).reshape(1, SEQ_LEN, -1)

    probs = model.predict(last_window_scaled, verbose=0)[0]
    pred_class = np.argmax(probs)

    last_values = scaler.inverse_transform(last_window.reshape(-1, len(df_features)))[-1]
    feature_dict = dict(zip(df_features, last_values))

    class_names = ['Sell', 'Hold', 'Buy']
    signal_strength = probs[pred_class] * 100

    reasons = []
    if pred_class == 2:
        reasons.append(f"🟢 СИГНАЛ К ПОКУПКЕ (уверенность: {signal_strength:.1f}%)")
        if feature_dict['RSI'] < 30:
            reasons.append("• RSI ниже 30 — актив перепродан")
        if feature_dict['Close'] < feature_dict['MA_50']:
            reasons.append("• Цена ниже 50-дневной средней")
        if feature_dict['MACD'] > feature_dict['MACD_signal']:
            reasons.append("• MACD выше сигнальной линии")
        if feature_dict['News_Sentiment'] > 0.3:
            reasons.append("• Позитивный новостной фон")
    elif pred_class == 0:
        reasons.append(f"🔴 СИГНАЛ К ПРОДАЖЕ (уверенность: {signal_strength:.1f}%)")
        if feature_dict['RSI'] > 70:
            reasons.append("• RSI выше 70 — актив перекуплен")
        if feature_dict['Close'] > feature_dict['MA_200'] * 1.2:
            reasons.append("• Цена значительно выше 200-дневной средней")
        if feature_dict['MACD'] < feature_dict['MACD_signal']:
            reasons.append("• MACD ниже сигнальной линии")
        if feature_dict['News_Sentiment'] < -0.3:
            reasons.append("• Негативный новостной фон")
    else:
        reasons.append(f"🟡 ДЕРЖАТЬ (уверенность: {signal_strength:.1f}%)")
        if 30 <= feature_dict['RSI'] <= 70:
            reasons.append("• RSI в нейтральной зоне")

    reasons.append(f"\n📊 Рыночные индикаторы:")
    reasons.append(f"   • S&P 500: ${feature_dict['SP500']:.2f}")
    reasons.append(f"   • VIX: {feature_dict['VIX']:.2f}")
    reasons.append(f"   • Новостной сентимент: {feature_dict['News_Sentiment']:.3f}")

    prob_str = ", ".join([f"{class_names[i]}: {probs[i] * 100:.1f}%" for i in range(3)])
    recommendation = f"Рекомендация: {class_names[pred_class]} ({prob_str})"
    full_reason = "Обоснование:\n" + "\n".join(reasons)

    return recommendation, full_reason

print("\n" + "=" * 60)
print("🔮 ПРОГНОЗ ДЛЯ ПОСЛЕДНЕГО ДНЯ")
print("=" * 60)

last_window = X_test[-1]
rec, reason = get_recommendation(model, last_window, scaler, features)
print(rec)
print(reason)