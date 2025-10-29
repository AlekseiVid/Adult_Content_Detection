import nltk
import sklearn
import pandas as pd
import numpy as np
import re
import punycode
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
# Инструменты векторизации текста
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
# Модели для классификации
from sklearn.linear_model import SGDClassifier

# Стоп слова
stop_words = stopwords.words('english') + stopwords.words('russian')

# Функция для нахождения уникальных значений признаков в каждом классе
def feature_eval(df, feature = None, label1 = None):
    if (df.empty)|(feature == None)|(label1 == None):
        return None
    len_df = len(df)
    un_label = df[label1].unique()
    print(f'Выборка имеет классов: {len(un_label)}')
    print('Распределение классов:')
    for i in df[label1].value_counts().index:
        print(f'Класс {i}: {df[label1].value_counts()[i]} ({100*df[label1].value_counts()[i]/len_df:.2f} %)' )
    for i in feature:
        print(f'Признак --{i}--:')
        num_inter = 0
        lab_all = df[i].unique()
        print(f'Количество уникальных значений: {len(lab_all)}  ({100*len(lab_all)/len_df:.2f} %)')
        for k in un_label:
            len_k = len(df.loc[df[label1] == k])
            uni_k = len(df.loc[df[label1] == k, i].unique())
            print(f'Уникальных значений в класе {k}: {uni_k} ({100*uni_k/len_k:.2f} %)')
            num_inter += uni_k
        print()
        print('Взаимное пресечение каждого класса:')
        if num_inter > len(lab_all):
            for n, l in enumerate(un_label[:-1]):
                for j in un_label[n+1:]:
                    uni_k1 = df.loc[df[label1] == l, i].unique()
                    uni_k2 = df.loc[df[label1] == j, i].unique()
                    list_mask = np.intersect1d(uni_k1, uni_k2)
                    print(f'Класс {l} пересекает {j} по: {len(list_mask)} значениям',
                        f'({100*len(df.loc[(df[label1] == l)&(df[i].isin(list_mask))])/len(df.loc[df[label1] == l]):.2f} %)',
                        f'({100*len(df.loc[(df[label1] == j)&(df[i].isin(list_mask))])/len(df.loc[df[label1] == j]):.2f} %)')
        else:
            print('Пересечение признака в классах нет')
        print()

# Функция для декодировки url в формате punycode
def decode_punycode(punycode_string):
    try:
        return clean_text(punycode.convert(punycode_string))
    except:
        return 'noinf'

#Тратсформер для очистки и преобразование данных в 'title'
class TransfTitle(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X['title'] = X['title'].str.lower()
        X.loc[df['title'].str.isdigit(),'title'] = 'digit'
        patern = [
                    r'[\W]',
                    r'\d',
                    r'(http\S+)|(www\S+)|([\w\d]+www\S+)|([\w\d]+http\S+)',
                    r"\b\w{1,2}\b"
                ]
        for i in patern:
            X['title'] = X['title'].str.replace(i, '  ', regex=True)
        X['title'] = X['title'].str.replace(r'\s+', ' ', regex=True)
        X['title'] = X['title'].str.strip()
        return X

#Тратсформер для очистки и преобразование данных в 'url'
class TransfUrl(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X['url'] = X['url'].str.lower()
        patern_url = r"(?:www\.)?([\w.-]+)(?:\.[a-z]{2,})$"
        X.loc[X['url'].str.contains(patern_url, regex=True), 'url'] = X['url'].str.findall(patern_url).str[0]
        patern_ip = r'\b[0-9]+[.]{1}[0-9]+$'
        X.loc[X['url'].str.contains(patern_ip,regex=True, na=False), 'url'] = 'noinf'
        patern_pun = 'xn--'
        X.loc[X['url'].str.contains(patern_pun,regex=False, na=False), 'url'] = X['url'].apply(decode_punycode)
        patern = [
                    r'[\W]',
                    r'\d',
                    r"\b\w{1}\b"
                ]
        for i in patern:
            X['url'] = X['url'].str.replace(i, '  ', regex=True)
        X['url'] = X['url'].str.replace(r'\s+', ' ', regex=True)
        X['url'] = X['url'].str.strip()
        X.loc[X['url'] == '', 'url'] = 'noinf'
        return X

# Загрузка Dataset
path_open = 'train.csv'
df = pd.read_csv(path_open)
# Приведем текстовые дынные к нижниму регистру
df['title'] = df['title'].str.lower()
df['url'] = df['url'].str.lower()
# Вывод информации о Dataset
print(df.head(20))
print(df.info())
'''Данные не содержат пропусков  '''
# Проверка на дубликаты
print(df[df[['url', 'title']].duplicated()])
'''Данные содержат 4805 дубликатов'''
# Удаление дубликатов
df = df.drop_duplicates(subset=df.columns[1:5].to_list())
# Анализ распределения классов и уникальных значений в них
feature_eval(df, feature = ['title', 'url'], label1 = 'label')
'''Соотношение классов не равномерное, нужно учитывать при разбиении
    и учесть в модели веса классов
'''
# Очистка данных перед обучением
t1 = TransfTitle()
t2 = TransfUrl()
t1.transform(df)
t2.transform(df)
# Проверка на начичие дубликатов после очистки данных
print(df[df[['url', 'title']].duplicated()])
df = df.drop_duplicates(subset=df.columns[1:5].to_list())
# Разбиение на обучающию и тестовую выборку
X_train, X_test = train_test_split(df,train_size=0.7,
                                    random_state=42,
                                    stratify=df[['label']].values)
# Для извлечения признаков из текстовых дынных используем CountVectorizer
vectorizer = CountVectorizer(stop_words = stop_words, lowercase = False,
                                binary=True, token_pattern=r'\b\w+\b')
# Применяем векторайзер для каждого столбца
column_trans = ColumnTransformer(
    [
    ('title', vectorizer, 'title'),
    ('url', vectorizer, 'url')
    ],
    remainder='drop', verbose_feature_names_out=False)
# Модель для обучения
model = SGDClassifier(random_state=42, loss= 'log',class_weight='balanced')
# Конвеер для обучения модели и классификации
final_pipe = Pipeline([
                        ('t2', t2),
                        ('t1', t1),
                        ('vect', column_trans),
                        ('model', model)])
# Обучение модели
final_pipe.fit(X_train, X_train['label'].values)
# Предсказание на данных обучения
y_train_test = final_pipe.predict(X_train)
# Предсказание на тестовых данных
y_pred = final_pipe.predict(X_test)
# Расчет метрики
print('f1_score обучающая выборка: ', f1_score(X_train['label'].values, y_train_test))
print('f1_score тестовая выборка: ', f1_score(y_pred, X_test['label'].values))




