# import yfinance as yf
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset
# import matplotlib.pyplot as plt
#
# # Параметры
# TICKER = 'NVDA'
# START_DATE = '2015-01-01'
# END_DATE = '2024-01-01'
# SEQ_LEN = 30
# BATCH_SIZE = 64
# EPOCHS = 50
#
# # Загружаем данные
# df = yf.download(TICKER, start=START_DATE, end=END_DATE)
# df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
#
# def add_technical_indicators(df):
#     df['MA_10'] = df['Close'].rolling(10).mean()
#     df['MA_50'] = df['Close'].rolling(50).mean()
#     delta = df['Close'].diff()
#     gain = (delta.where(delta > 0, 0)).rolling(14).mean()
#     loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
#     rs = gain / loss
#     df['RSI'] = 100 - (100 / (1 + rs))
#     df['Volatility'] = df['Close'].pct_change().rolling(20).std()
#     future_price = df['Close'].shift(-5)
#     df['Target'] = np.select(
#         [future_price > df['Close'] * 1.02,
#          future_price < df['Close'] * 0.98],
#         [2, 0],
#         default=1
#     )
#     return df.dropna()
#
# df = add_technical_indicators(df)
#
# # Нормализуем признаки
# features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_10', 'MA_50', 'RSI', 'Volatility']
# scaler = StandardScaler()
# scaled_data = scaler.fit_transform(df[features].values)
#
# # Создаём последовательности
# X, y = [], []
# for i in range(SEQ_LEN, len(scaled_data)):
#     X.append(scaled_data[i-SEQ_LEN:i])
#     y.append(df['Target'].iloc[i])
#
# X = np.array(X, dtype=np.float32)
# y = np.array(y, dtype=np.int64)
#
# # Разбиваем на train/test
# split = int(0.8 * len(X))
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]
#
# # Преобразуем в тензоры PyTorch
# X_train_t = torch.tensor(X_train)
# y_train_t = torch.tensor(y_train)
# X_test_t = torch.tensor(X_test)
# y_test_t = torch.tensor(y_test)
#
# train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
# test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE, shuffle=False)
#
# # ← ИЗМЕНЕНО: Добавлены константы
# INPUT_DIM = len(features)
# NUM_CLASSES = 3
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=1000):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe.unsqueeze(0))
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1), :]
#
# class TransformerModel(nn.Module):
#     def __init__(self, input_dim, d_model, nhead, num_layers, num_classes, max_len=1000):
#         super().__init__()
#         self.input_proj = nn.Linear(input_dim, d_model)
#         self.pos_encoder = PositionalEncoding(d_model, max_len)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.fc = nn.Linear(d_model, num_classes)
#
#     def forward(self, x):
#         x = self.input_proj(x)
#         x = self.pos_encoder(x)
#         x = self.transformer(x)
#         x = x[:, -1, :]
#         return self.fc(x)
#
# def train_model(model, train_loader, criterion, optimizer, epochs):
#     model.train()
#     for epoch in range(epochs):
#         total_loss = 0
#         for X_batch, y_batch in train_loader:
#             optimizer.zero_grad()
#             outputs = model(X_batch)
#             loss = criterion(outputs, y_batch)
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()
#         if (epoch+1) % 10 == 0:
#             print(f'Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}')
#
# # ← ИЗМЕНЕНО: Добавлена функция evaluate
# def evaluate(model, test_loader):
#     model.eval()
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for X_batch, y_batch in test_loader:
#             outputs = model(X_batch)
#             _, predicted = torch.max(outputs, 1)
#             total += y_batch.size(0)
#             correct += (predicted == y_batch).sum().item()
#     accuracy = 100 * correct / total
#     print(f'Test Accuracy: {accuracy:.2f}%')
#     return accuracy
#
# # ← ИЗМЕНЕНО: УДАЛЕН НЕПРАВИЛЬНЫЙ ВЫЗОВ train_model
# # Было: train_model(model, train_loader, criterion, optimizer, EPOCHS)  ← model не существует!
#
# # Параметры трансформера
# D_MODEL = 64
# NHEAD = 4
# NUM_LAYERS_TRANS = 2
#
# model_trans = TransformerModel(INPUT_DIM, D_MODEL, NHEAD, NUM_LAYERS_TRANS, NUM_CLASSES)
#
# # ← ИЗМЕНЕНО: Добавлены criterion и optimizer
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model_trans.parameters(), lr=0.001)
#
# # Обучение
# train_model(model_trans, train_loader, criterion, optimizer, EPOCHS)
#
# # Оценка
# evaluate(model_trans, test_loader)
#
# def get_recommendation(model, last_window, scaler, df_features):
#     model.eval()
#     with torch.no_grad():
#         input_tensor = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0)
#         output = model(input_tensor)
#         probs = torch.softmax(output, dim=1).numpy()[0]
#         pred_class = np.argmax(probs)
#
#     last_values = scaler.inverse_transform(last_window[-1].reshape(1, -1))[0]
#     current_price = last_values[3]
#     ma_10 = last_values[5]
#     ma_50 = last_values[6]
#     rsi = last_values[7]
#
#     reasons = []
#     if pred_class == 2:
#         reasons.append("Модель прогнозирует рост цены в ближайшие дни.")
#         if current_price < ma_10:
#             reasons.append("Цена ниже краткосрочной средней — возможен отскок.")
#         if rsi < 30:
#             reasons.append("RSI ниже 30 — актив перепродан.")
#     elif pred_class == 0:
#         reasons.append("Модель прогнозирует снижение цены.")
#         if current_price > ma_50:
#             reasons.append("Цена выше долгосрочной средней — возможна коррекция.")
#         if rsi > 70:
#             reasons.append("RSI выше 70 — актив перекуплен.")
#     else:
#         reasons.append("Модель не видит явного сигнала, рекомендует держать.")
#         if 30 <= rsi <= 70:
#             reasons.append("RSI в нейтральной зоне.")
#
#     class_names = ['Sell', 'Hold', 'Buy']
#     prob_str = ", ".join([f"{class_names[i]}: {probs[i] * 100:.1f}%" for i in range(3)])
#     recommendation = f"Рекомендация: **{class_names[pred_class]}** (вероятности: {prob_str})"
#     full_reason = "Обоснование: " + " ".join(reasons)
#
#     return recommendation, full_reason
#
# # Пример использования
# last_window = X_test[-1]
# rec, reason = get_recommendation(model_trans, last_window, scaler, features)  # ← ИЗМЕНЕНО: model → model_trans
# print(rec)
# print(reason)
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. ПАРАМЕТРЫ
# ============================================================
TICKER = 'AAPL'
START_DATE = '2015-01-01'
END_DATE = '2024-01-01'
SEQ_LEN = 60
BATCH_SIZE = 64
EPOCHS = 50
D_MODEL = 64
NHEAD = 4
NUM_LAYERS_TRANS = 2
DROPOUT = 0.2
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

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
# 4. НОВОСТНОЙ СЕНТИМЕНТ (РЕАЛЬНЫЕ НОВОСТИ) - С ТОКЕНОМ
# ============================================================
print("📰 Загружаем реальные новости и анализируем сентимент...")

# Устанавливаем библиотеки если их нет
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import feedparser
    import torch
except ImportError:
    print("⚠️ Устанавливаем необходимые библиотеки...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'transformers', 'feedparser'])
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import feedparser
    import torch

# ✅ Добавляем токен для Hugging Face (можно получить бесплатно на hf.co/settings/tokens)
# Если нет токена, просто закомментируй эти строки - будет работать, но медленнее
HF_TOKEN = ""  # Вставь свой токен между кавычек, например: "hf_xxxxxxxxxxxxx"

if HF_TOKEN:
    from huggingface_hub import login
    login(token=HF_TOKEN)
    print("✅ Токен Hugging Face установлен")

# Загружаем FinBERT
print("📚 Загружаем FinBERT для анализа новостей (может занять 1-2 минуты)...")
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model_bert = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

# ============================================================
# 5. ТЕХНИЧЕСКИЕ ИНДИКАТОРЫ (ОКОНЧАТЕЛЬНОЕ ИСПРАВЛЕНИЕ)
# ============================================================
print("📊 Добавляем технические индикаторы...")


def add_technical_indicators(df):
    # Берём значения для работы
    close = df['Close'].values.flatten()
    volume = df['Volume'].values.flatten()

    # Скользящие средние
    ma_10 = df['Close'].rolling(10).mean().values.flatten()
    ma_20 = df['Close'].rolling(20).mean().values.flatten()
    ma_50 = df['Close'].rolling(50).mean().values.flatten()
    ma_200 = df['Close'].rolling(200).mean().values.flatten()

    df['MA_10'] = ma_10
    df['MA_20'] = ma_20
    df['MA_50'] = ma_50
    df['MA_200'] = ma_200

    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = (100 - (100 / (1 + rs))).values.flatten()

    # Волатильность
    df['Volatility'] = df['Close'].pct_change().rolling(20).std().values.flatten()

    # Bollinger Bands
    bb_middle = df['Close'].rolling(20).mean().values.flatten()
    bb_std = df['Close'].rolling(20).std().values.flatten()

    df['BB_middle'] = bb_middle
    df['BB_upper'] = bb_middle + 2 * bb_std
    df['BB_lower'] = bb_middle - 2 * bb_std
    df['BB_width'] = df['BB_upper'] - df['BB_lower']
    df['BB_position'] = (close - df['BB_lower']) / (df['BB_width'])

    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean().values.flatten()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean().values.flatten()
    macd = exp1 - exp2
    macd_signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values.flatten()

    df['MACD'] = macd
    df['MACD_signal'] = macd_signal
    df['MACD_hist'] = macd - macd_signal

    # Momentum
    momentum = np.zeros(len(close))
    momentum[10:] = close[10:] - close[:-10]
    df['Momentum'] = momentum

    # Отношения
    df['Price_to_MA50'] = close / (ma_50 + 1e-8)
    df['Price_to_MA200'] = close / (ma_200 + 1e-8)

    # Объём
    volume_ma = df['Volume'].rolling(20).mean().values.flatten()
    df['Volume_MA'] = volume_ma
    df['Volume_Ratio'] = volume / (volume_ma + 1e-8)

    # Целевая переменная
    future_price = df['Close'].shift(-5).values.flatten()
    target = np.zeros(len(close))
    for i in range(len(close)):
        if i < len(close) - 5:
            if future_price[i] > close[i] * 1.02:
                target[i] = 2
            elif future_price[i] < close[i] * 0.98:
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

# ============================================================
# ВАЖНО: Добавь ЭТИ строки здесь!
# ============================================================
INPUT_DIM = len(features)  # ← ЭТО БЫЛО ПРОПУЩЕНО!
NUM_CLASSES = 3

# ============================================================
# 7. ПОДГОТОВКА ДАННЫХ
# ============================================================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features].values)

X, y = [], []
for i in range(SEQ_LEN, len(scaled_data)):
    X.append(scaled_data[i - SEQ_LEN:i])
    y.append(df['Target'].iloc[i])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print(f"✅ Создано {len(X)} последовательностей")

# Разбивка на train/val/test
split1 = int(0.7 * len(X))
split2 = int(0.85 * len(X))
X_train, X_val, X_test = X[:split1], X[split1:split2], X[split2:]
y_train, y_val, y_test = y[:split1], y[split1:split2], y[split2:]

# Создаём тензоры
X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_val_t = torch.tensor(X_val)
y_val_t = torch.tensor(y_val)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

# DataLoader'ы
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE, shuffle=False)

INPUT_DIM = len(features)  # ← ОБЯЗАТЕЛЬНО!
NUM_CLASSES = 3

# ============================================================
# 8. МОДЕЛЬ
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, num_classes, max_len=1000, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        self.dropout1 = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout2 = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.dropout1(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        x = self.dropout2(x)
        return self.fc(x)

model = TransformerModel(INPUT_DIM, D_MODEL, NHEAD, NUM_LAYERS_TRANS, NUM_CLASSES, dropout=DROPOUT)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# ============================================================
# 9. ОБУЧЕНИЕ
# ============================================================
def train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, epochs, patience=7):
    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_epoch = epoch + 1
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'🛑 Early stopping at epoch {epoch + 1} (best was epoch {best_epoch})')
                break

    model.load_state_dict(torch.load('best_model.pth'))
    return model, train_losses, val_losses

print("\n🚀 Начинаем обучение...")
model, train_losses, val_losses = train_with_early_stopping(
    model, train_loader, val_loader, criterion, optimizer, EPOCHS, patience=7
)

# ============================================================
# 10. ОЦЕНКА
# ============================================================
def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    print(f'📊 Test Accuracy: {accuracy:.2f}%')

    unique, counts = np.unique(all_preds, return_counts=True)
    class_names = ['Sell', 'Hold', 'Buy']
    print("📈 Распределение прогнозов:")
    for i, (cls, count) in enumerate(zip(unique, counts)):
        print(f"   {class_names[cls]}: {count} ({count / len(all_preds) * 100:.1f}%)")

    return accuracy, np.array(all_probs)

test_acc, all_probs = evaluate(model, test_loader)

# ============================================================
# 11. ГРАФИК
# ============================================================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', color='blue')
plt.plot(val_losses, label='Val Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Динамика обучения')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.bar(['Sell', 'Hold', 'Buy'],
        [np.mean(all_probs[:, 0]), np.mean(all_probs[:, 1]), np.mean(all_probs[:, 2])],
        color=['red', 'orange', 'green'])
plt.xlabel('Класс')
plt.ylabel('Средняя вероятность')
plt.title('Средние вероятности на тесте')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150)
print("📊 График сохранён как 'training_results.png'")
plt.show()

# ============================================================
# 12. РЕКОМЕНДАЦИЯ
# ============================================================
def get_recommendation(model, last_window, scaler, df_features):
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0)
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1).numpy()[0]
        pred_class = np.argmax(probs)

    last_values = scaler.inverse_transform(last_window[-1].reshape(1, -1))[0]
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

print("\n" + "=" * 60)
print("✅ Готово!")