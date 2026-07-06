import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


news_texts = [
    "успешный запуск продукта",      # Компания 1
    "проблемы с руководством",       # Компания 2
    "рост прибыли по отчету",        # Компания 3
    "судебные разбирательства",      # Компания 4
    "новый выгодный контракт",       # Компания 5
    "падение спроса на рынке"        # Компания 6
]
tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(news_texts)#обучение
print(tokenizer.word_index)
sequences = tokenizer.texts_to_sequences(news_texts)#преобразуем текст в последовательности
padded_seqs = pad_sequences(sequences, maxlen=10)#выравниваем по длине 10
print(padded_seqs)